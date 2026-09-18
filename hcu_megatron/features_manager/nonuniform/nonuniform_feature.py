# Copyright (c) 2026, Hygon Information Technology Co., Ltd.
"""Nonuniform parallel executor feature: arguments, validation, activation.

The validation block is ported from soft_v0.2 arguments.py
(``_validate_nonuniform_parallel_args``) with the porting-mandated deltas only:

* the CUDA-graph ban is enforced as soon as ``--nonuniform-parallel-layout``
  is set;
* the ncclCommShrink warmup gate is gone (RCCL 2.22 lacks ncclCommShrink).
"""

import os

from megatron.core.nonuniform_parallel import (
    apply_nonuniform_parallel_topology_to_args,
    load_nonuniform_parallel_layout,
)

from ..feature import AbstractFeature


class NonuniformParallelFeature(AbstractFeature):

    def __init__(self):
        super().__init__('nonuniform-parallel-layout')

    def register_args(self, parser):
        group = parser.add_argument_group('nonuniform parallel')
        group.add_argument(
            '--nonuniform-parallel-layout',
            dest='nonuniform_parallel_layout_path',
            type=str,
            default=None,
            help=(
                'Path to an explicit dense GPT nonuniform parallel 3D layout YAML. '
                'When provided, the layout becomes the source of TP/PP/DP world '
                'topology for the dense GPT path.'
            ),
        )
        group.add_argument(
            '--tp-layout',
            dest='tp_layout',
            type=str,
            default=None,
            help='Deprecated alias for --nonuniform-parallel-layout.',
        )
        group.add_argument(
            '--nonuniform-parallel-exchange-window-cap-mb',
            dest='nonuniform_parallel_exchange_window_cap_mb',
            type=int,
            default=512,
            help=(
                'Byte cap (MiB) for the gradient exchange schedule: reshard plans '
                'chunk to this logical size and same-dtype windows pack whole '
                'plans up to this budget. Pooled exchange memory stays bounded '
                'by ring-depth * cap * number of gradient dtypes.'
            ),
        )
        group.add_argument(
            '--nonuniform-parallel-exchange-ring-depth',
            dest='nonuniform_parallel_exchange_ring_depth',
            type=int,
            default=2,
            help=(
                'Ring depth K of the gradient exchange slot pool: a window '
                'reuses a slot only after the previous K-1 same-residue windows '
                'finished.'
            ),
        )

    def pre_validate_args(self, args):
        """Derive the layout-backed sizes and assert all executor constraints.

        This must run BEFORE the base ``validate_args``: the layout derives
        TP/PP/DP sizes and the global batch size that base validation then
        checks for consistency (soft ran the same derivation early inside
        ``validate_args``; the hcu feature hook order achieves it here).
        """
        # Base validate_args assigns args.rank later (arguments.py:154); the
        # layout derivation needs it now, so apply the same default first.
        # The env fallback itself can hold the parse-default -1 (the mpirun
        # branch of hcu parse_args writes args.rank back into RANK), so a
        # negative env value means "no launcher set RANK" and defaults to 0.
        # Policy (see AGENTS.md): torchrun launches must export
        # LAUNCH_BACKEND=torchrun so this fallback never sees a poisoned env.
        if args.rank < 0:
            env_rank = int(os.environ.get('RANK', '0'))
            args.rank = env_rank if env_rank >= 0 else 0

        assert (
            args.nonuniform_parallel_exchange_window_cap_mb >= 1
        ), '--nonuniform-parallel-exchange-window-cap-mb must be >= 1 MiB'
        assert (
            args.nonuniform_parallel_exchange_ring_depth >= 1
        ), '--nonuniform-parallel-exchange-ring-depth must be >= 1'
        if (
            args.nonuniform_parallel_layout_path is None
            and args.tp_layout is None
        ):
            args.nonuniform_parallel_layout = None
            return args

        # The framework does not call incompatible_check automatically; this
        # feature carries its constraints as explicit assertions below and is
        # registered in ADAPTOR_FEATURES so the arg validation always runs.
        self._validate_nonuniform_parallel_args(args)
        return args

    def _validate_nonuniform_parallel_args(self, args) -> None:
        """Validate dense GPT nonuniform parallel arguments and derive layout-backed sizes."""

        layout_path = args.nonuniform_parallel_layout_path
        if layout_path is None:
            layout_path = args.tp_layout
            if layout_path is not None:
                args.nonuniform_parallel_layout_path = layout_path

        args.nonuniform_parallel_layout = None
        args.nonuniform_parallel_layout_summary = None
        args.nonuniform_parallel_topology = None
        args.nonuniform_parallel_rank = None
        args.nonuniform_parallel_microbatch_plan = None
        args.is_nonuniform_parallel_layout = False
        args.nonuniform_parallel_stage_local_tp_sizes = None

        layout = load_nonuniform_parallel_layout(layout_path)
        assert all(
            rank < args.world_size for rank in layout.active_ranks
        ), (
            f'--nonuniform-parallel-layout contains rank {layout.max_rank}, '
            f'but WORLD_SIZE is {args.world_size}'
        )
        rank_layout = layout.stage_rank(args.rank)
        topology = layout.build_topology(
            untied_embeddings=args.untie_embeddings_and_output_weights
        )

        if args.pipeline_model_parallel_size != layout.pp_size:
            args.pipeline_model_parallel_size = layout.pp_size
        expected_global_batch_size = args.micro_batch_size * layout.total_num_microbatches
        if args.global_batch_size is None:
            args.global_batch_size = expected_global_batch_size
        assert args.global_batch_size == expected_global_batch_size, (
            '--nonuniform-parallel-layout requires global_batch_size == micro_batch_size * '
            'sum(replica.num_microbatches); '
            f'expected {expected_global_batch_size}, got {args.global_batch_size}'
        )
        assert (
            args.rampup_batch_size is None
        ), '--nonuniform-parallel-layout does not support rampup_batch_size'
        assert (
            args.step_batch_size_schedule is None
        ), '--nonuniform-parallel-layout does not support step_batch_size_schedule'
        assert (
            not args.decrease_batch_size_if_needed
        ), '--nonuniform-parallel-layout does not support decrease_batch_size_if_needed'
        args.overlap_grad_reduce = True
        assert (
            args.transformer_impl != 'transformer_engine'
        ), (
            '--nonuniform-parallel-layout currently supports dense GPT only with '
            'transformer_impl != transformer_engine'
        )
        # hcu-specific schedule/model-structure switches the executor was never
        # ported for: reject them here rather than silently running unsupported
        # paths (the MultiModule guard in the schedule wrapper only covers the
        # vanilla branch).
        assert (
            args.schedule_method == 'vanilla'
        ), '--nonuniform-parallel-layout requires --schedule-method vanilla'
        assert (
            not args.enable_vocab_parallel
        ), '--nonuniform-parallel-layout does not support --enable-vocab-parallel'
        assert (
            args.pipe_sp_splits == 1
        ), '--nonuniform-parallel-layout requires --pipe-sp-splits 1'
        assert not args.use_bridge, '--nonuniform-parallel-layout does not support --use-bridge'
        assert (
            not args.enable_hyper_connections
        ), '--nonuniform-parallel-layout does not support --enable-hyper-connections'
        assert (
            getattr(args, 'kitchen_config_file', None) is None
            and getattr(args, 'kitchen_recipe_number', None) is None
        ), '--nonuniform-parallel-layout does not support Kitchen quantization'
        # P2.5: sequence parallel is unlocked. The P2P layer reshardes
        # sequence-sharded boundary activations between adjacent stages (C5
        # boundary exchange), and the grad engine reduces activation-sharded
        # (partial-sum) parameters through the fused window aux region.
        assert (
            not args.tp_comm_overlap
        ), '--nonuniform-parallel-layout does not support tp_comm_overlap'
        assert (
            args.context_parallel_size == 1
        ), (
            '--nonuniform-parallel-layout requires context_parallel_size == 1 until '
            'layouts model a per-stage context-parallel degree (the boundary '
            'resharder itself already handles sequence-sliced boundaries)'
        )
        assert args.num_experts is None, '--nonuniform-parallel-layout does not support MoE'
        assert (
            not args.use_distributed_optimizer
        ), '--nonuniform-parallel-layout does not support distributed optimizer'
        assert (
            not args.use_torch_fsdp2
        ), '--nonuniform-parallel-layout does not support Torch FSDP2'
        assert (
            not args.use_megatron_fsdp
        ), '--nonuniform-parallel-layout does not support Megatron FSDP'
        assert (
            not args.overlap_param_gather
        ), '--nonuniform-parallel-layout does not support overlap_param_gather'
        assert (
            not args.overlap_param_gather_with_optimizer_step
        ), '--nonuniform-parallel-layout does not support overlap_param_gather_with_optimizer_step'
        # hcu defaults this to True (soft defaults False); the executor owns
        # its process groups and never consumes gloo duplicates, so normalize
        # instead of failing on the environment default.
        args.use_gloo_process_groups = False
        assert (
            not args.delay_wgrad_compute
        ), '--nonuniform-parallel-layout does not support delay_wgrad_compute'
        assert (
            os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS') == '1'
        ), '--nonuniform-parallel-layout overlap grad sync requires CUDA_DEVICE_MAX_CONNECTIONS=1'
        assert not (
            args.dataloader_type == 'cyclic' and args.data_sharding
        ), '--nonuniform-parallel-layout cyclic dataloader requires --no-data-sharding'
        # P2.5 (A1): the boundary-resharding P2P communicator overlaps every
        # exchange on per-microbatch streams, so overlapped pipeline
        # communication is the only path — force it on, never normalize off.
        args.overlap_p2p_comm = True
        args.align_param_gather = False
        # P4 lock-off (2026-09-15): aligned grad-reduce must stay OFF on the
        # executor path. With it on, training_nu wires config.grad_sync_func
        # and the non-interleaved schedule then defers enable_grad_sync() on
        # every non-first PP stage until after ALL backwards (the
        # "pipeline-bubble" dispatch branch). DDP per-param grad-ready counts
        # are only filled while is_last_microbatch is True, so the last
        # stage's counts stay empty forever and its golden baseline is never
        # recorded. Align off restores standard in-backward counting/dispatch
        # on all stages; numerics are unchanged, only dispatch timing.
        args.align_grad_reduce = False
        assert (
            args.load is None
        ), '--nonuniform-parallel-layout does not support load_checkpoint / resume'
        assert (
            args.save is None
        ), '--nonuniform-parallel-layout does not support checkpoint saving'
        assert (
            args.pretrained_checkpoint is None
        ), '--nonuniform-parallel-layout does not support pretrained checkpoints'
        assert (
            args.pipeline_model_parallel_layout is None
        ), '--nonuniform-parallel-layout cannot be combined with --pipeline-model-parallel-layout'
        assert (
            not args.account_for_embedding_in_pipeline_split
        ), '--nonuniform-parallel-layout does not support account_for_embedding_in_pipeline_split'
        assert (
            not args.account_for_loss_in_pipeline_split
        ), '--nonuniform-parallel-layout does not support account_for_loss_in_pipeline_split'
        assert (
            args.num_layers_per_virtual_pipeline_stage is None
        ), '--nonuniform-parallel-layout does not support virtual pipeline parallelism'
        assert (
            args.num_virtual_stages_per_pipeline_rank is None
        ), '--nonuniform-parallel-layout does not support virtual pipeline parallelism'
        assert (
            args.untie_embeddings_and_output_weights
        ), '--nonuniform-parallel-layout currently requires --untie-embeddings-and-output-weights'
        # Base-path ban: the executor's bucket DAG is incompatible with CUDA
        # graph capture/replay.
        assert (
            args.cuda_graph_impl == 'none'
        ), '--nonuniform-parallel-layout does not support CUDA graph training'
        assert (
            not args.optimizer_cuda_graph
        ), '--nonuniform-parallel-layout does not support optimizer CUDA graphs'

        args.tensor_model_parallel_size = rank_layout.local_tp_size
        assert args.num_layers == layout.num_layers, (
            f'--nonuniform-parallel-layout layer ranges cover {layout.num_layers} decoder '
            f'layers, but --num-layers is {args.num_layers}'
        )
        apply_nonuniform_parallel_topology_to_args(args, topology, rank=args.rank)

