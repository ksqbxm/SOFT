# Copyright (c) 2026, Hygon Information Technology Co., Ltd.
"""Nonuniform parallel executor feature: arguments, validation, activation.

The whole validation block is ported from soft_v0.2 arguments.py
(``_validate_nonuniform_parallel_args`` +
``_validate_nonuniform_parallel_prototype_elastic_args``) without picking and
choosing, with the porting-mandated deltas only:

* the 17 planner arguments (``--recovery-*``) are gone — the deterministic
  stub engine replaces the planner, and its startup chain replay replaces the
  compiled-coverage bounds checks;
* the CUDA-graph ban is enforced as soon as ``--nonuniform-parallel-layout``
  is set (upstream only banned it on the elastic path);
* the elastic-path numeric constraints (pure BF16, no FP8/FP4/MXFP8
  grad-buffer reuse) are kept with their rationale: the executor's gradient
  exchange and recovery transfers are unverified under FP8;
* the ncclCommShrink warmup gate is gone: destroy-and-rebuild is the only
  elastic recovery path on DCU (RCCL 2.22 lacks ncclCommShrink).
"""

import os

from megatron.core.nonuniform_parallel import (
    apply_nonuniform_parallel_topology_to_args,
    build_uniform_nonuniform_parallel_layout, load_nonuniform_parallel_layout)
from megatron.core.nonuniform_parallel_recovery_policy import \
    load_nonuniform_parallel_prototype_elastic_config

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
            '--nonuniform-parallel-profile-timers',
            dest='nonuniform_parallel_profile_timers',
            action='store_true',
            default=False,
            help=(
                'Record the three recovery-calibration timers (stage service / '
                'family sync / reshard) as microsecond device events into a '
                'per-rank jsonl file. Off by default; the disabled path costs '
                'one attribute test per hook site and creates no device events.'
            ),
        )
        group.add_argument(
            '--nonuniform-parallel-profile-timers-output',
            dest='nonuniform_parallel_profile_timers_output',
            type=str,
            default=None,
            help=(
                'jsonl output path for --nonuniform-parallel-profile-timers; '
                'defaults to nu_profile_rank<RANK>.jsonl in the launch cwd.'
            ),
        )
        group.add_argument(
            '--nonuniform-parallel-profile-timers-warmup',
            dest='nonuniform_parallel_profile_timers_warmup',
            type=int,
            default=3,
            help=(
                'Number of leading training steps to exclude from timer '
                'recording (warmup).'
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
        group.add_argument(
            '--nonuniform-parallel-prototype-elastic-config',
            dest='nonuniform_parallel_prototype_elastic_config',
            type=str,
            default=None,
            help=(
                'YAML fault table for elastic destroy-and-rebuild recovery: '
                'faults[].iteration, faults[].kill_ranks, and the optional '
                'per-fault faults[].recovery_action (reconfigure|retire_replica) '
                'consumed by the stub engine. Under --recovery-engine=planner the '
                'table is read only for fault injection and coverage validation.'
            ),
        )
        group.add_argument(
            '--recovery-engine',
            dest='recovery_engine',
            type=str,
            default='stub',
            choices=('stub', 'planner'),
            help=(
                'Which recovery decision engine to install: "stub" (the default) '
                'serves the YAML-driven deterministic directives, "planner" runs '
                'the exact offline compile and serves its certified decision table.'
            ),
        )
        group.add_argument(
            '--recovery-physical-topology',
            dest='recovery_physical_topology',
            type=str,
            default=None,
            help=(
                'Physical topology (node/rack membership) for the planner: a YAML/JSON '
                'document, or the MEGATRON_RECOVERY_PHYSICAL_TOPOLOGY env var. Absent, '
                'the run is treated as a single node.'
            ),
        )
        group.add_argument(
            '--recovery-weibull-k',
            dest='recovery_weibull_k',
            type=float,
            default=1.0,
            help='Weibull shape k of the planner fault model (default 1.0 = exponential).',
        )
        group.add_argument(
            '--recovery-weibull-eta',
            dest='recovery_weibull_eta',
            type=float,
            default=3600.0,
            help='Weibull scale eta (seconds) of the planner fault model.',
        )
        group.add_argument(
            '--recovery-coverage-depth',
            dest='recovery_coverage_depth',
            type=int,
            default=2,
            help=(
                'Sequential fault events the planner enumerates (default 2: the '
                'consecutive-double-fault closure). Must reach the scheduled chain.'
            ),
        )
        group.add_argument(
            '--recovery-coverage-cardinality',
            dest='recovery_coverage_cardinality',
            type=int,
            default=1,
            help=(
                'Ranks per fault event the planner enumerates (default 1). Must cover '
                'the largest scheduled kill_ranks set.'
            ),
        )
        group.add_argument(
            '--recovery-representative-count',
            dest='recovery_representative_count',
            type=int,
            default=3,
            help='Distance-0 representative candidates materialized ahead of the search.',
        )
        group.add_argument(
            '--recovery-primitive-profile',
            dest='recovery_primitive_profile',
            type=str,
            default='real',
            choices=('real', 'none'),
            help=(
                '"real" measures the DCU primitives (GEMM, collectives, p2p) at startup; '
                '"none" uses the synthetic profile.'
            ),
        )
        group.add_argument(
            '--recovery-measurement-table',
            dest='recovery_measurement_table',
            type=str,
            default=None,
            help=(
                'Frozen measured-results artifact: either the calibration job output '
                '(fingerprint + measurements) or a bare measurement table. Its '
                'fingerprint must match this run, and a table that recorded a '
                'communication failure is refused.'
            ),
        )
        group.add_argument(
            '--recovery-fault-calibration',
            dest='recovery_fault_calibration',
            type=str,
            default=None,
            help=(
                'JSON overlay of measured recovery constants (communicator/restart/'
                'warmup and the bound-side recovery_time_lb — the measured minimum '
                'of the TRANSFER-FREE fixed parts; the bound adds the transfer '
                'term itself) for the planner.'
            ),
        )
        group.add_argument(
            '--recovery-precompile-store',
            dest='recovery_precompile_store',
            type=str,
            default=None,
            help=(
                'Decision-table cache path for the planner. An exact-input hit is served '
                'directly; any drift, corruption or old-format file recompiles and rewrites.'
            ),
        )
        group.add_argument(
            '--recovery-session-store',
            dest='recovery_session_store',
            type=str,
            default=None,
            help=(
                'Session directory for the planner compile: checkpoints the search so a '
                'killed compile resumes from its last committed step instead of restarting. '
                'Opt-in; without it the compile runs the identical in-memory path.'
            ),
        )
        group.add_argument(
            '--recovery-software-stack',
            dest='recovery_software_stack',
            type=str,
            default='unspecified',
            help='Software-stack label recorded in the calibration fingerprint.',
        )
        group.add_argument(
            '--recovery-calibration-job',
            dest='recovery_calibration_job',
            type=str,
            default=None,
            help=(
                'Measurement-job spec (one manifest item) for the calibration harness. '
                'The job installs the planner with a PINNED decision for that item, runs '
                'the window, writes its record and exits. Test-only: never a production path.'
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
        assert (
            args.nonuniform_parallel_profile_timers_warmup >= 0
        ), '--nonuniform-parallel-profile-timers-warmup must be >= 0'
        if (
            args.nonuniform_parallel_layout_path is None
            and args.tp_layout is None
            and args.nonuniform_parallel_prototype_elastic_config is None
        ):
            args.nonuniform_parallel_layout = None
            args.nonuniform_parallel_prototype_elastic = None
            return args

        # The framework does not call incompatible_check automatically; this
        # feature carries its constraints as explicit assertions below and is
        # registered in ADAPTOR_FEATURES so the arg validation always runs.
        self._validate_nonuniform_parallel_args(args)
        self._validate_nonuniform_parallel_prototype_elastic_args(args)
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

        if layout_path is None:
            layout = self._derive_uniform_layout_from_args(args)
        else:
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
        # stage's counts stay empty forever, its golden baseline is never
        # recorded, and recovery landing rejects every run with
        # "complete grad-ready count baseline of exactly one". Align off
        # restores standard in-backward counting/dispatch on all stages —
        # this is exactly how soft's recovery scripts run (they all pass
        # --no-align-grad-reduce); numerics are unchanged, only dispatch
        # timing. Do NOT re-enable without first re-solving the recovery
        # baseline contract (see
        # nonuniform_parallel_recovery_landing._validate_survivor_grad_ready_baseline).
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
        # Base-path ban (moved from the elastic-only gate): the executor's
        # bucket DAG and recovery rebuilds are incompatible with CUDA graph
        # capture/replay.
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

    def _derive_uniform_layout_from_args(self, args):
        assert (
            args.context_parallel_size == 1
        ), (
            '--nonuniform-parallel-prototype-elastic-config without '
            '--nonuniform-parallel-layout requires context_parallel_size == 1'
        )
        total_model_size = (
            args.tensor_model_parallel_size
            * args.pipeline_model_parallel_size
            * args.context_parallel_size
        )
        data_parallel_size = args.world_size // total_model_size
        assert (
            args.micro_batch_size is not None and args.micro_batch_size > 0
        ), '--nonuniform-parallel-prototype-elastic-config requires micro_batch_size > 0'
        assert (
            args.decoder_first_pipeline_num_layers is None
            and args.decoder_last_pipeline_num_layers is None
        ), (
            '--nonuniform-parallel-prototype-elastic-config without '
            '--nonuniform-parallel-layout does not support uneven pipeline layer splits; '
            'provide an explicit --nonuniform-parallel-layout'
        )
        if args.global_batch_size is None:
            num_microbatches_per_replica = 1
        else:
            batch_unit = args.micro_batch_size * data_parallel_size
            assert args.global_batch_size > 0 and args.global_batch_size % batch_unit == 0, (
                '--nonuniform-parallel-prototype-elastic-config without '
                '--nonuniform-parallel-layout requires global_batch_size to be divisible by '
                'micro_batch_size * data_parallel_size; '
                f'got global_batch_size={args.global_batch_size}, '
                f'micro_batch_size={args.micro_batch_size}, '
                f'data_parallel_size={data_parallel_size}'
            )
            num_microbatches_per_replica = args.global_batch_size // batch_unit

        order = (
            'tp-cp-ep-pp-dp' if args.use_tp_pp_dp_mapping else 'tp-cp-ep-dp-pp'
        )
        return build_uniform_nonuniform_parallel_layout(
            num_layers=args.num_layers,
            tensor_model_parallel_size=args.tensor_model_parallel_size,
            pipeline_model_parallel_size=args.pipeline_model_parallel_size,
            data_parallel_size=data_parallel_size,
            num_microbatches_per_replica=num_microbatches_per_replica,
            order=order,
        )

    def _validate_nonuniform_parallel_prototype_elastic_args(self, args) -> None:
        config_path = args.nonuniform_parallel_prototype_elastic_config
        args.nonuniform_parallel_prototype_elastic = None
        if config_path is None:
            return
        assert (
            args.nonuniform_parallel_layout is not None
        ), (
            '--nonuniform-parallel-prototype-elastic-config requires '
            '--nonuniform-parallel-layout'
        )
        config = load_nonuniform_parallel_prototype_elastic_config(
            config_path, source_layout=args.nonuniform_parallel_layout
        )
        assert args.dataloader_type != 'external', (
            '--nonuniform-parallel-prototype-elastic-config does not support '
            '--dataloader-type=external'
        )
        # Elastic numeric constraints, kept with rationale: the executor's
        # gradient exchange and recovery state transfers are unverified under
        # FP8/FP4; MXFP8 grad-buffer reuse aliases bucket memory the bucket
        # DAG owns.
        assert getattr(args, 'bf16', False) and not getattr(
            args, 'fp16', False
        ), '--nonuniform-parallel-prototype-elastic-config requires pure BF16 training'
        assert not getattr(
            args, 'fp8', None
        ), '--nonuniform-parallel-prototype-elastic-config does not support FP8'
        assert not getattr(
            args, 'fp4', None
        ), '--nonuniform-parallel-prototype-elastic-config does not support FP4'
        assert not getattr(
            args, 'fp8_param_gather', False
        ), '--nonuniform-parallel-prototype-elastic-config does not support FP8 param gather'
        assert not getattr(
            args, 'fp4_param_gather', False
        ), '--nonuniform-parallel-prototype-elastic-config does not support FP4 param gather'
        assert not getattr(
            args, 'reuse_grad_buf_for_mxfp8_param_ag', False
        ), '--nonuniform-parallel-prototype-elastic-config does not support MXFP8 grad-buffer reuse'
        args.nonuniform_parallel_prototype_elastic = config
        self._validate_recovery_planner_args(args, config)

    def _validate_recovery_planner_args(self, args, config) -> None:
        """Validate the planner's own configuration and its coverage of the schedule.

        Unlike the stub — whose directives are read straight off the fault
        table — the planner's strategy is an OUTPUT of the search, so the
        table here is only a fault-injection schedule and a coverage
        obligation. The obligation is checked now, before the compile: a chain
        that the configured depth/cardinality cannot reach would otherwise
        abort mid-flight with UNSEEN_RECOVERY_CONTEXT.
        """
        from .nonuniform_recovery_engine import (ENGINE_PLANNER,
                                                 validate_planner_coverage)

        calibration_job = getattr(args, "recovery_calibration_job", None)
        if calibration_job is not None:
            # A calibration job pins ONE transition through the planner's
            # forced-decision entry and prices its record against the
            # table-free analytical compile. The stub engine silently ignores
            # the pin (the measurement would price the WRONG transition), and
            # a frozen table or precompile store contaminates the analytical
            # baseline with measured data — or skips the compile that derives
            # it. Refuse the combination by name, before anything launches.
            assert getattr(args, "recovery_engine", "stub") == ENGINE_PLANNER, (
                '--recovery-calibration-job requires --recovery-engine=planner: '
                'the stub engine ignores the pinned decision and would measure '
                'the wrong transition'
            )
            assert getattr(args, "recovery_measurement_table", None) is None, (
                '--recovery-calibration-job cannot run with '
                '--recovery-measurement-table: the analytical baseline must be '
                'measured by the table-free compile'
            )
            assert getattr(args, "recovery_precompile_store", None) is None, (
                '--recovery-calibration-job cannot run with '
                '--recovery-precompile-store: a store hit carries no compile '
                'artifacts, so no analytical baseline exists to price against'
            )
        if getattr(args, "recovery_engine", "stub") != ENGINE_PLANNER:
            return
        assert int(getattr(args, "recovery_coverage_depth", 1)) >= 1, (
            '--recovery-coverage-depth must be >= 1'
        )
        assert int(getattr(args, "recovery_coverage_cardinality", 1)) >= 1, (
            '--recovery-coverage-cardinality must be >= 1'
        )
        assert int(getattr(args, "recovery_representative_count", 0)) >= 0, (
            '--recovery-representative-count must be >= 0'
        )
        assert float(getattr(args, "recovery_weibull_k", 1.0)) > 0.0, (
            '--recovery-weibull-k must be > 0'
        )
        assert float(getattr(args, "recovery_weibull_eta", 1.0)) > 0.0, (
            '--recovery-weibull-eta must be > 0'
        )
        topology_path = getattr(args, "recovery_physical_topology", None)
        if topology_path is not None:
            assert os.path.isfile(topology_path), (
                f'--recovery-physical-topology {topology_path!r} is not a readable file'
            )
        table_path = getattr(args, "recovery_measurement_table", None)
        if table_path is not None:
            assert os.path.isfile(table_path), (
                f'--recovery-measurement-table {table_path!r} is not a readable file'
            )
        calibration_path = getattr(args, "recovery_fault_calibration", None)
        if calibration_path is not None:
            assert os.path.isfile(calibration_path), (
                f'--recovery-fault-calibration {calibration_path!r} is not a readable file'
            )
        calibration_job = getattr(args, "recovery_calibration_job", None)
        if calibration_job is not None:
            assert os.path.isfile(calibration_job), (
                f'--recovery-calibration-job {calibration_job!r} is not a readable file'
            )
        validate_planner_coverage(args, config.faults)
