# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""
Nonuniform-parallel training path for DCU.

This module carries the executor-specific training functions ported from
soft_v0.2's ``megatron/training/training.py``: ``pretrain`` (with
``pg_collection``/``p2p_communicator``/``store`` threading and the elastic
fault-table startup), soft-signature ``setup_model_and_optimizer``, the
recovery-aware ``train_step``/``_train_step_impl`` (pending-transfer drain on
error paths), the elastic recovery orchestration in ``train``, and the
recovery helpers. It deliberately does NOT reuse the hcu ``train_step`` /
``setup_model_and_optimizer`` replacements (their signatures and semantics
diverge — the three documented collision points); base functions shared with
vanilla Megatron are imported from ``megatron.training.training``.

Destroy-and-rebuild is the only elastic recovery path (no ncclCommShrink);
the deterministic stub engine (``nonuniform_parallel_recovery_stub``) replaces
the upstream recovery planner.
"""

# ``_TRAIN_START_TIME`` must be captured before the (expensive) imports below so
# that it reflects the true start time of the process.
import time

_TRAIN_START_TIME = time.time()  # The earliest we can measure the start time.

# Standard library.
import copy
import dataclasses
import functools
import gc
import inspect
import json
import logging
import math
import os
import sys
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple, Optional

# Third-party.
import torch
import torch.distributed

# Configure logging before importing first-party modules so that the MCore log
# filter is installed before those modules emit any records at import time.
from megatron.training.log_handler import CustomHandler

logging.basicConfig(handlers=[CustomHandler()], level=logging.INFO)

# ``_LEGACY_TRAIN_START_TIME`` is captured here, before the heavy first-party
# imports below, to preserve the historical "time to initialize megatron"
# measurement (kept for backwards compatibility).
_LEGACY_TRAIN_START_TIME = time.time()  # NOTE(asolergi-nv): Legacy timestamp

from hcu_megatron.features_manager.nonuniform.nonuniform_calibration_job import WindowSampler
from hcu_megatron.features_manager.nonuniform.nonuniform_recovery_engine import decide_recovery

# First-party.
from megatron.core import mpu, nccl_allocator, tensor_parallel
from megatron.core.datasets.data_schedule import HybridCPDataLoaderWrapper
from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.distributed import finalize_model_grads
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import (
    FullyShardedDataParallel as megatron_FSDP,
)
from megatron.core.enums import ModelType
from megatron.core.fp8_utils import correct_amax_history_if_needed
from megatron.core.full_cuda_graph import FullCudaGraphWrapper
from megatron.core.inference.unified_memory import create_unified_mempool
from megatron.core.nonuniform_parallel import (
    _ACTIVE_PROCESS_GROUP_NAMESPACE,
    MembershipEpoch,
    NonuniformParallelRuntime,
    RecoveryStepRole,
    RecoveryStepState,
    ReplicaMicrobatchPlan,
    apply_nonuniform_parallel_topology_to_args,
    get_active_nonuniform_parallel_runtime,
    get_nonuniform_parallel_logical_rank,
    get_or_create_nonuniform_parallel_group,
    nonuniform_parallel_boundary_logical_shape,
    nonuniform_parallel_distributed_rank,
    reconfigure_nonuniform_parallel_process_groups,
    reinitialize_nonuniform_distributed_world,
    set_active_nonuniform_parallel_runtime,
)
from megatron.core.nonuniform_parallel_layout import (
    rebuild_target_replica_ids,
    stage_local_model_dims,
)
from megatron.core.nonuniform_parallel_migration import DONOR, INTRA_REPLICA, SELF
from megatron.core.nonuniform_parallel_recovery_landing import (
    land_recovered_model_optimizer,
    prepare_recovery_transfer,
)
from megatron.core.nonuniform_parallel_recovery_policy import (
    NonuniformParallelPrototypeFaultEvent,
    RecoveryAction,
    build_recovery_microbatch_plans,
)
from megatron.core.nonuniform_parallel_recovery_transfer import launch_async_segments
from megatron.core.num_microbatches_calculator import (
    get_current_global_batch_size,
    get_current_running_global_batch_size,
    get_num_microbatches,
    reconfigure_num_microbatches_calculator,
    update_num_microbatches,
)
from megatron.core.optimizer import get_megatron_optimizer, get_mup_config_overrides
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.optimizer_cuda_graph import OptimizerCudaGraphWrapper
from megatron.core.optimizer.qk_clip import clip_qk
from megatron.core.optimizer_param_scheduler import get_canonical_lr_for_logging
from megatron.core.parallel_state import (
    create_all_gather_groups,
    get_context_parallel_group,
    get_hybrid_data_context_parallel_groups,
    update_pg_timeout,
)
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.pipeline_parallel.utils import (
    is_pp_first_stage,
    is_pp_last_stage,
    is_vp_first_stage,
    is_vp_last_stage,
)
from megatron.core.process_groups_config import (
    MultiModuleProcessGroupCollection,
    ProcessGroupCollection,
)
from megatron.core.rerun_state_machine import RerunMode, RerunState, get_rerun_state_machine
from megatron.core.resharding.refit import swap_model_weights
from megatron.core.transformer.cuda_graphs import TECudaGraphHelper
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.moe import upcycling_utils
from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker
from megatron.core.transformer.moe.paged_stash import PagedStashRunner

try:
    from megatron.core.transformer.moe.router_trace import (
        get_moe_router_tracer,
        init_moe_router_tracer,
    )
except ImportError:  # dcu 0.18.2 lacks router tracing; MoE is validation-banned under nonuniform parallel
    get_moe_router_tracer = None
    init_moe_router_tracer = None
from megatron.core.transformer.pipeline_parallel_layer_layout import PipelineParallelLayerLayout
from megatron.core.utils import (
    StragglerDetector,
    check_param_hashes_across_dp_replicas,
    configure_nvtx_profiling,
    get_attr_wrapped_model,
    get_batch_on_this_cp_rank,
    get_batch_on_this_tp_rank,
    get_model_config,
    get_pg_rank,
    get_pg_size,
    unwrap_model,
)

# Local.
from megatron.training import ft_integration, one_logger_utils
from megatron.training.activation_logging import (
    disable_activation_logging,
    disable_tokens_per_expert_logging,
    enable_activation_logging,
    enable_tokens_per_expert_logging,
    save_activations,
    save_tokens_per_expert,
)
from megatron.training.async_utils import maybe_finalize_async_save
from megatron.training.checkpointing import (
    checkpoint_exists,
    load_checkpoint,
    save_checkpoint,
    save_grads,
)
from megatron.training.config import FaultInjectorConfig
from megatron.training.config.container import PretrainConfigContainer
from megatron.training.datasets.data_samplers import (
    build_nonuniform_pretraining_batch_sampler,
    build_pretraining_data_loader,
)
from megatron.training.dgrad_logging import disable_dgrad_logging, enable_dgrad_logging, save_dgrads
from megatron.training.global_vars import (
    get_args,
    get_energy_monitor,
    get_one_logger,
    get_tensorboard_writer,
    get_timers,
    get_wandb_writer,
)
from megatron.training.initialize import (
    initialize_megatron,
    set_jit_fusion_options,
    write_args_to_tensorboard,
)
from megatron.training.utils import (
    append_to_progress_log,
    calc_params_l2_norm,
    is_last_rank,
    logical_and_across_model_parallel_group,
    print_rank_0,
    print_rank_last,
    reduce_max_stat_across_model_parallel_group,
    to_empty_if_meta_device,
    update_use_dist_ckpt,
)

# Optional dependencies. Each is guarded so the module imports cleanly when the
# dependency is unavailable; the ``has_*``/``HAVE_*`` flags gate later usage.
try:
    from megatron.rl import rl_utils
    from megatron.rl.rl_profiling import initialize_rl_profiler, shutdown_rl_profiler

    has_rl_utils = True
except ImportError:
    has_rl_utils = False

try:
    from modelopt.torch.distill.plugins.megatron import get_tensor_shapes_adjust_fn_for_distillation

    has_nvidia_modelopt = True
except ImportError:
    has_nvidia_modelopt = False

try:
    from megatron.core.distributed import TorchFullyShardedDataParallel as torch_FSDP

    HAVE_FSDP2 = True
except ImportError:
    HAVE_FSDP2 = False

try:
    from torch_memory_saver import torch_memory_saver

    torch_memory_saver.hook_mode = "torch"
    HAVE_TORCH_MEMORY_SAVER = True
except ImportError:
    HAVE_TORCH_MEMORY_SAVER = False

# Module-level globals.
# Startup timestamps for tracking program initialization phases.
_STARTUP_TIMESTAMPS = {
    'program_start': None,  # Set by entry script before imports
    'main_entry': None,  # Set by entry script at start of __main__
    'pretrain_entry': None,  # Set at top of pretrain()
}

stimer = StragglerDetector()

# Per-iteration packed-sequence (THD) accumulator. The tensor holds TWO stats,
# both computed from the REAL ``cu_seqlens`` (i.e. unpadded sub-sequence lengths
# -- ``cu_seqlens_padded`` is intentionally ignored so that neither the
# per-chunk CP alignment padding nor any end-of-sequence padding is counted as
# useful work):
#   index 0 -> ``sum_i(L_i)``   (total real tokens; used for token-linear FLOPs:
#                               projections, MLP, MoE, MTP, logits)
#   index 1 -> ``sum_i(L_i**2)`` (used for core-attention FLOPs)
# Lives on GPU as fp64 so per-micro-batch updates run as fused kernels with
# no host sync; the only host sync happens once at ``consume`` time after a
# single 2-element all-reduce. ``_seqlen_stats_active`` flips to ``True`` the
# first time an update lands this iteration and is the gate that decides
# whether ``consume_*`` issues a collective at all -- unpacked BSHD runs
# never call ``update_*`` so the flag stays ``False`` and no collective fires.
_seqlen_stats_in_iteration: Optional[torch.Tensor] = None
_seqlen_stats_active: bool = False

# Only report memory for first 3 checkpoint saves.
num_checkpoints_memory_reported = 0
MAX_NUM_CHECKPOINTS_MEMORY_REPORTED = 3



# Base training functions shared with vanilla Megatron (byte-identical between
# the dcu submodule and soft_v0.2): import them rather than forking. These
# resolve to the hcu-patched variants when the adaptor is active, which is the
# intended behavior for vanilla paths.
from megatron.training.training import (
    _TRAIN_START_TIME,
    _run_gpu_sniff_test,
    build_rerun_data_iterator,
    build_train_valid_test_data_iterators,
    checkpoint_and_decide_exit,
    consume_seqlen_stats_in_iteration,
    get_megatron_ddp_config,
    get_megatron_optimizer_config,
    get_optimizer_param_scheduler,
    num_floating_point_operations,
    post_training_step_callbacks,
    preprocess_common_state_dict,
    save_checkpoint_and_time,
    set_startup_timestamps,
    should_disable_forward_pre_hook,
    training_log,
    update_train_iters,
    wrap_model_chunks_with_ddp,
)


def print_datetime(string, override_timestamp=None):
    """Note that this call will sync across all ranks. Use override_timestamp if provided;
    otherwise use current timestamp."""
    barrier_group, _ = _get_nonuniform_parallel_active_rank_group()
    if barrier_group is not None and torch.distributed.get_world_size(
        group=barrier_group
    ) == torch.distributed.get_world_size():
        # Pre-shrink the active group equals the whole world, so the default-group
        # barrier is semantically identical and avoids the latent first-communicator
        # creation hang seen on TP1-replica layouts (dcu_megatron-soft E2 gate,
        # 2026-09-11); post-shrink the active-group barrier is what keeps survivors
        # from hanging against retired ranks.
        barrier_group = None
    torch.distributed.barrier(group=barrier_group)
    if override_timestamp is None:
        time_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')
    else:
        time_str = datetime.fromtimestamp(override_timestamp).strftime('%Y-%m-%d %H:%M:%S.%f')
    print_rank_0(f'[{string}] datetime: {time_str} ')


def pretrain(
    cfg_container: PretrainConfigContainer,
    train_valid_test_dataset_provider,
    model_type,
    forward_step_func,
    model_provider=None,
    process_non_loss_data_func=None,
    get_embedding_ranks=None,
    get_position_embedding_ranks=None,
    non_loss_data_func=None,
    store=None,
    inprocess_call_wrapper: Any = None,
    p2p_communicator: Optional[P2PCommunicator] = None,
    pg_collection: Optional[ProcessGroupCollection | MultiModuleProcessGroupCollection] = None,
    skip_model_parallel_init=False,
):
    """Main training program.

    This function will run the followings in the order provided:
        1) initialize Megatron.
        2) setup model, optimizer and lr schedule using the model_provider.
        3) call train_val_test_data_provider to get train/val/test datasets.
        4) train the model using the forward_step_func.

    Args:
        train_valid_test_dataset_provider: a function that takes the size of
            train/valid/test dataset and returns `train, valid, test` datasets.
        model_provider: a function that returns a vanilla version of the
            model. By vanilla we mean a simple model on cpu with no fp16 or ddp.
        model_type: an enum that specifies the type of model being trained.
        forward_step_func: a function that takes a `data iterator` and `model`,
            and returns a `loss` scalar with a dictionary with key:values being
            the info we would like to monitor during training, for example
            `lm-loss: value`. We also require that this function add
            `batch generator` to the timers class.
        process_non_loss_data_func: a function to post process outputs of the
            network. It can be used for dumping output tensors (e.g images) to
            tensorboard. It takes `collected data`(list of tensors),
            `current iteration index` and `tensorboard writer` as arguments.
        extra_args_provider: a function that takes a parser and adds arguments
            to it. It is used for programs to add their own arguments.
        args_defaults: a dictionary from argument-name to argument-value. It
            to set already parse arguments.
        get_embedding_ranks: a function that takes a list of ranks for a pipeline
            group and returns those ranks that should have word embeddings.
            For most models, these are the first and last pipeline stages.
            If None, defaults to returning the first and last pipeline stages.
        get_position_embedding_ranks: a function that takes a list of ranks for
            a pipeline group and returns those ranks that should have position
            embeddings. For most models, this is only the first pipeline stage.
            If None, defaults to returning only the first pipeline stage.
        non_loss_data_func (callable): A custom function to call during evaluation.
            It can run e.g. benchmarks.
        store: an optional instance of torch.distributed.Store, to be used by
            torch.distributed.init_process_group
        inprocess_call_wrapper: an optional instance of inprocess.CallWrapper,
            it is automatically injected when in-process restart is in use
    """
    # Capture timestamp right at top of pretrain, before initialize_megatron
    global _STARTUP_TIMESTAMPS
    _STARTUP_TIMESTAMPS['pretrain_entry'] = time.time()

    if inprocess_call_wrapper is not None:
        iteration = inprocess_call_wrapper.iteration
        store = torch.distributed.PrefixStore(str(iteration), store)

    timestamp_after_inprocess_setup = time.time()

    # Early fault tolerance setup - must be done before initialize_megatron
    # to enable monitoring of the initialization process
    ft_integration.setup()
    timestamp_after_in_job_setup = time.time()

    # Initalize and get arguments, timers, and Tensorboard writer.
    # dcu 0.18.2's initialize_megatron lacks soft 0.19's
    # skip_model_parallel_init / skip_random_seed / per-group seed kwargs.
    # The executor path owns process groups and torch.distributed already
    # (initialize_nonuniform_distributed ran in the entry), so it inits with
    # skip_mpu_initialization=True and re-applies the plain global seed here;
    # the vanilla path uses the unchanged old signature.
    executor_initialization = skip_model_parallel_init and pg_collection is not None
    if executor_initialization:
        initialize_megatron(
            get_embedding_ranks=get_embedding_ranks,
            get_position_embedding_ranks=get_position_embedding_ranks,
            store=store,
            skip_mpu_initialization=True,
        )
        from megatron.training.initialize import _set_random_seed

        _set_random_seed(
            get_args().seed,
            get_args().data_parallel_random_init,
            get_args().te_rng_tracker,
            get_args().inference_rng_tracker,
        )
    else:
        initialize_megatron(
            get_embedding_ranks=get_embedding_ranks,
            get_position_embedding_ranks=get_position_embedding_ranks,
            store=store,
        )

    timestamp_after_initialize_megatron = time.time()

    args = get_args()
    timers = get_timers()

    if args.fine_grained_activation_offloading:
        from megatron.core.pipeline_parallel.utils import set_ideal_affinity_for_current_gpu

        set_ideal_affinity_for_current_gpu()

    if cfg_container.logger.log_progress:
        append_to_progress_log(args.save, "Starting job")

    # dcu 0.18.2 signature takes no tp_size (0.19 added it for warmup hinting).
    set_jit_fusion_options()

    timestamp_after_set_jit_fusion_options = time.time()

    # Adjust the startup time so it reflects the global minimum.
    # This will be closer to what scheduler will see (outside of
    # image ... launches).
    program_start = _STARTUP_TIMESTAMPS.get('program_start')
    main_entry = _STARTUP_TIMESTAMPS.get('main_entry')
    pretrain_entry = _STARTUP_TIMESTAMPS.get('pretrain_entry')

    # Initialize program_start_global with a fallback value in case set_startup_timestamps() wasn't called
    program_start_global = _TRAIN_START_TIME
    if _STARTUP_TIMESTAMPS['program_start'] is not None:
        program_start_global = torch.tensor(
            [_STARTUP_TIMESTAMPS['program_start']], dtype=torch.double, device='cuda'
        )
        torch.distributed.all_reduce(program_start_global, op=torch.distributed.ReduceOp.MIN)
        program_start_global = program_start_global.item()
    set_startup_timestamps(program_start=program_start_global)

    global _LEGACY_TRAIN_START_TIME
    start_time_tensor = torch.tensor([_LEGACY_TRAIN_START_TIME], dtype=torch.double, device='cuda')
    torch.distributed.all_reduce(start_time_tensor, op=torch.distributed.ReduceOp.MIN)
    _LEGACY_TRAIN_START_TIME = start_time_tensor.item()

    # Capture megatron init end time (matches original time.time() placement)
    megatron_init_end = time.time()

    app_metrics = {}
    app_metrics['app_start_time'] = round(program_start_global * 1000.0)
    app_metrics['app_model_init_start_time'] = round(program_start_global * 1000.0)

    # Print basic megatron init time (using global min start)
    # NOTE(asolergi-nv): This is not entirely accurate, but we keep it for backwards compatibility.
    print_rank_0(
        'time to initialize megatron (seconds): {:.3f}'.format(
            megatron_init_end - _LEGACY_TRAIN_START_TIME
        )
    )

    # Note, not entirely accurate as rank 0 might not be the first or last to hit these timestamps
    print_datetime(
        'after in-process setup and before initialize_megatron', timestamp_after_inprocess_setup
    )
    print_datetime(
        'after in-job setup and before initialize_megatron', timestamp_after_in_job_setup
    )

    if program_start is not None and main_entry is not None and pretrain_entry is not None:
        # Inject startup deltas into timers
        startup_timers = {
            'startup-program-entry-spread': program_start
            - program_start_global,  # Local program start timestamp vs the global earliest program start timestamp
            'startup-library-setup': main_entry - program_start,  # Local library imports
            'startup-program-setup': pretrain_entry
            - main_entry,  # Local __main__ entry to pretrain entry
            'startup-in-process-setup': timestamp_after_inprocess_setup
            - pretrain_entry,  # Local in-process setup
            'startup-in-job-setup': timestamp_after_in_job_setup
            - timestamp_after_inprocess_setup,  # Local in-job setup
            'startup-initialize-megatron': timestamp_after_initialize_megatron
            - timestamp_after_in_job_setup,  # Local initialize megatron
            'startup-set-jit-fusion-options': timestamp_after_set_jit_fusion_options
            - timestamp_after_initialize_megatron,  # Local set JIT fusion options
            'all-reduce-start-timestamps-tensor': megatron_init_end
            - timestamp_after_set_jit_fusion_options,  # 2x All-reduce, first collective call
            'startup-megatron-init-local': megatron_init_end
            - pretrain_entry,  # Local megatron init
            'startup-megatron-init-global': megatron_init_end
            - program_start_global,  # Local megatron init vs the global earliest program start timestamp
        }
        for name, delta in startup_timers.items():
            timers(name, log_level=0).set_elapsed(delta)
        timers.log(list(startup_timers.keys()), barrier=True)

        # Print rank 0's absolute timestamps
        startup_timestamps = {
            'before library-setup': program_start,
            'after library-setup': main_entry,
            'before megatron-init': pretrain_entry,
        }
        for name, ts in startup_timestamps.items():
            ts_str = datetime.fromtimestamp(ts).strftime('%Y-%m-%d %H:%M:%S.%f')
            print_rank_0(f'[{name}] datetime: {ts_str}')

    print_datetime('after megatron is initialized')
    app_metrics['app_model_init_finish_time'] = one_logger_utils.get_timestamp_in_ms()

    # Track E2E metrics on pretrain start
    one_logger_utils.on_pretrain_start()

    # Context used for persisting some state between checkpoint saves.
    if cfg_container.checkpoint.non_persistent_ckpt_type == 'local':
        try:
            from nvidia_resiliency_ext.checkpointing.local.ckpt_managers.local_manager import (
                LocalCheckpointManager,
            )
            from nvidia_resiliency_ext.checkpointing.local.replication.strategies import (
                CliqueReplicationStrategy,
            )
        except ModuleNotFoundError:
            raise RuntimeError(
                "The 'nvidia_resiliency_ext' module is required for local "
                "checkpointing but was not found. Please ensure it is installed."
            )

        if cfg_container.checkpoint.replication:
            repl_strategy = CliqueReplicationStrategy.from_replication_params(
                cfg_container.checkpoint.replication_jump,
                cfg_container.checkpoint.replication_factor,
            )
        else:
            repl_strategy = None

        checkpointing_context = {
            'local_checkpoint_manager': LocalCheckpointManager(
                cfg_container.checkpoint.non_persistent_local_ckpt_dir, repl_strategy=repl_strategy
            )
        }
    else:
        checkpointing_context = {}

    # Model, optimizer, and learning rate.
    timers('model-and-optimizer-setup', log_level=0).start(barrier=True)
    model, optimizer, opt_param_scheduler = setup_model_and_optimizer(
        model_type,
        model_provider_func=model_provider,
        checkpointing_context=checkpointing_context,
        cfg_container=cfg_container,
        # TODO (@maanug): temporary until initialize.py builds a pgcollection as bridge does.
        pg_collection=(
            pg_collection
            if pg_collection is not None
            else ProcessGroupCollection.use_mpu_process_groups()
        ),
    )

    timers('model-and-optimizer-setup').stop()
    print_datetime('after model, optimizer, and learning rate ' 'scheduler are built')
    model_cfg = get_model_config(model[0])

    # Build a separate inference model for RL if requested.
    inference_model = None
    if args.perform_rl_step:
        # RL inference doesn't support CP; when training uses CP>1, always build a
        # separate CP=1 inference model (CP ranks become extra DP replicas, dp*=cp).
        force_cp1_inference_model = args.context_parallel_size > 1
        if (
            args.rl_inference_tensor_model_parallel_size is not None
            or args.rl_inference_pipeline_model_parallel_size is not None
            or args.rl_inference_expert_model_parallel_size is not None
            or args.rl_inference_expert_tensor_model_parallel_size is not None
            or force_cp1_inference_model
        ):
            from megatron.core.inference.shards import build_inference_pg_collection

            print_rank_0(
                "Building separate RL inference model with custom parallelism: "
                f"TP={args.rl_inference_tensor_model_parallel_size}, "
                f"PP={args.rl_inference_pipeline_model_parallel_size}, "
                f"CP={1 if force_cp1_inference_model else None}, "
                f"EP={args.rl_inference_expert_model_parallel_size}, "
                f"ExptTP={args.rl_inference_expert_tensor_model_parallel_size}"
            )
            inference_pg_collection = build_inference_pg_collection(
                args.world_size,
                tp_size=args.rl_inference_tensor_model_parallel_size,
                pp_size=args.rl_inference_pipeline_model_parallel_size,
                cp_size=1 if force_cp1_inference_model else None,
                ep_size=args.rl_inference_expert_model_parallel_size,
                expt_tp_size=args.rl_inference_expert_tensor_model_parallel_size,
                use_tp_pp_dp_mapping=args.use_tp_pp_dp_mapping,
            )

            # Build an isolated inference config so training config remains unchanged
            inference_config = copy.deepcopy(model_cfg)
            if args.rl_inference_tensor_model_parallel_size is not None:
                inference_config.tensor_model_parallel_size = (
                    args.rl_inference_tensor_model_parallel_size
                )
            if args.rl_inference_pipeline_model_parallel_size is not None:
                inference_config.pipeline_model_parallel_size = (
                    args.rl_inference_pipeline_model_parallel_size
                )
            if force_cp1_inference_model:
                inference_config.context_parallel_size = 1
            if args.rl_inference_expert_model_parallel_size is not None:
                inference_config.expert_model_parallel_size = (
                    args.rl_inference_expert_model_parallel_size
                )
            if args.rl_inference_expert_tensor_model_parallel_size is not None:
                inference_config.expert_tensor_parallel_size = (
                    args.rl_inference_expert_tensor_model_parallel_size
                )

            # Optionally allocate the RL inference model weights from a unified virtual memory (UVM)
            # mempool so we can prefetch weights to CPU when idle while keeping CUDA-graph-safe pointers.
            # Alternatively, use torch_memory_saver to offload the weights to CPU when idle.
            uvm_mempool = None
            uvm_level = args.rl_inference_model_unified_memory_level
            if uvm_level and uvm_level > 0:
                uvm_mempool = create_unified_mempool()

            # Determine which context manager to use for model allocation
            # Use torch_memory_saver if offloading is requested but UVM is not enabled
            use_torch_saver_for_inference_model = (
                args.rl_offload_inference_model_weights_when_idle
                and uvm_level == 0
                and HAVE_TORCH_MEMORY_SAVER
            )
            if use_torch_saver_for_inference_model:
                # Use torch_memory_saver for offloading - allocate within a tagged region
                model_alloc_ctx = torch_memory_saver.region(
                    tag="rl_inference_model", enable_cpu_backup=True
                )
            elif uvm_mempool is not None:
                model_alloc_ctx = torch.cuda.use_mem_pool(uvm_mempool)
            else:
                model_alloc_ctx = nullcontext()

            with model_alloc_ctx:
                inference_model = get_model(
                    model_provider,
                    model_type,
                    wrap_with_ddp=False,
                    pg_collection=inference_pg_collection,
                    config=inference_config,
                )
            inference_model[0].eval()

        # Validate: offloading flag requires a separate inference model
        if args.rl_offload_inference_model_weights_when_idle and inference_model is None:
            raise ValueError(
                "--rl-offload-inference-model-weights-when-idle requires a separate inference model. "
                "This flag is only useful when doing refit since the weights are shared with the training model."
            )

    # Data stuff.
    app_metrics['app_build_dataiters_start_time'] = one_logger_utils.get_timestamp_in_ms()
    timers('train/valid/test-data-iterators-setup', log_level=0).start(barrier=True)
    if args.virtual_pipeline_model_parallel_size is not None:
        train_data_iterator = []
        valid_data_iterator = []
        test_data_iterator = []
        for vp_stage in range(len(model)):
            dataset_provider_parameters = inspect.signature(
                train_valid_test_dataset_provider
            ).parameters
            assert (
                "vp_stage" in dataset_provider_parameters
            ), "vp_stage must be a kwarg in train_valid_test_dataset_provider when using virtual pipeline parallelism"
            vp_stage_train_valid_test_dataset_provider = functools.partial(
                train_valid_test_dataset_provider, vp_stage=vp_stage
            )
            if getattr(train_valid_test_dataset_provider, 'is_distributed', False):
                vp_stage_train_valid_test_dataset_provider.is_distributed = True
            iterators = build_train_valid_test_data_iterators(
                vp_stage_train_valid_test_dataset_provider
            )
            train_data_iterator.append(iterators[0])
            valid_data_iterator.append(iterators[1])
            test_data_iterator.append(iterators[2])
    else:
        train_data_iterator, valid_data_iterator, test_data_iterator = (
            build_train_valid_test_data_iterators(train_valid_test_dataset_provider)
        )
    timers('train/valid/test-data-iterators-setup').stop()
    print_datetime('after dataloaders are built')
    app_metrics['app_build_dataiters_finish_time'] = one_logger_utils.get_timestamp_in_ms()

    # Track if training is enabled. Can only be done once args.do_train is assigned after dataloader is built.
    one_logger_utils.track_config_flags(
        args.train_iters,
        cfg_container.validation.skip_train,
        args.do_train,
        args.do_valid,
        args.do_test,
        args.dataloader_type,
    )

    # Print setup timing.
    print_rank_0('done with setup ...')
    timers.log(['model-and-optimizer-setup', 'train/valid/test-data-iterators-setup'], barrier=True)

    one_logger = get_one_logger()
    one_logger and one_logger.log_metrics(app_metrics)

    wandb_writer = get_wandb_writer()
    if wandb_writer:
        # Add job name to the wandb config to make it easier to run more singleton dependency jobs.
        wandb_writer.config.update({'slurm_job_name': os.getenv("SLURM_JOB_NAME", "N/A")})

    # Initialize RL profiler if enabled
    if getattr(args, 'rl_profile', False):
        # Determine output directory: use rl_profile_dir, or save/profiles, or ./profiles
        profile_dir = getattr(args, 'rl_profile_dir', None)
        if profile_dir is None:
            if args.save:
                profile_dir = os.path.join(args.save, 'profiles')
            else:
                profile_dir = './profiles'

        # Generate run ID from job name or timestamp
        run_id = os.getenv("SLURM_JOB_ID", None)
        if run_id is None:
            run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        initialize_rl_profiler(
            output_dir=profile_dir,
            run_id=run_id,
            enabled=True,
            log_to_wandb=(wandb_writer is not None),
            log_to_tensorboard=(get_tensorboard_writer() is not None),
        )
        print_rank_0(f'[RLProfiler] Profiling enabled, output: {profile_dir}')

    if not cfg_container.validation.skip_train or args.perform_rl_step:
        if cfg_container.validation.skip_train:
            print_rank_0('RL inference-only mode (--skip-train --perform-rl-step) ...')
        else:
            print_rank_0('training ...')

        iteration = 0
        args.curr_iteration = iteration
        if args.do_train and (args.train_iters or 0) > 0:
            iteration, num_floating_point_operations_so_far = train(
                forward_step_func,
                model,
                optimizer,
                opt_param_scheduler,
                train_data_iterator,
                valid_data_iterator,
                process_non_loss_data_func,
                model_cfg,
                checkpointing_context,
                non_loss_data_func,
                inference_model,
                p2p_communicator=p2p_communicator,
                pg_collection=pg_collection,
                train_valid_test_dataset_provider=train_valid_test_dataset_provider,
                cfg_container=cfg_container,
                model_type=model_type,
                model_provider=model_provider,
            )

        print_datetime('after training is done')

        if (
            not cfg_container.validation.skip_train
            and cfg_container.checkpoint.save
            and iteration != 0
            and iteration % cfg_container.checkpoint.save_interval != 0
        ):
            save_checkpoint_and_time(
                iteration,
                model,
                optimizer,
                opt_param_scheduler,
                num_floating_point_operations_so_far,
                checkpointing_context,
                train_data_iterator=train_data_iterator,
            )

        one_logger and one_logger.log_metrics(
            {'app_train_loop_finish_time': one_logger_utils.get_timestamp_in_ms()}
        )

    else:
        print_rank_0('skipping training (--skip-train is on) ...')

        iteration = args.iteration

    if args.do_valid:
        prefix = f'iteration {iteration} on validation set'
        if args.perform_rl_step:
            rl_eval_model = model
            rl_training_model = None
            if inference_model is not None:
                inf_core = unwrap_model(inference_model[0])
                # If separate inference and training models, swap training weights
                # back to the inference model for RL evaluation.
                rl_utils._maybe_prefetch_separate_inference_model_weights(inf_core, to_cpu=False)
                swap_model_weights(model, inference_model, args.refit_method)
                rl_eval_model = inference_model
                rl_training_model = model
            rl_utils.evaluate_and_print_results_rl(
                valid_data_iterator,
                rl_eval_model,
                optimizer,
                iteration,
                write_to_tensorboard=not cfg_container.validation.skip_train,
                training_model=rl_training_model,
            )
        else:
            evaluate_and_print_results(
                prefix,
                forward_step_func,
                valid_data_iterator,
                model,
                iteration,
                process_non_loss_data_func,
                model_cfg,
                verbose=True,
                write_to_tensorboard=not cfg_container.validation.skip_train,
                non_loss_data_func=non_loss_data_func,
                pg_collection=pg_collection,
                p2p_communicator=p2p_communicator,
            )

    if args.do_test:
        prefix = f'iteration {iteration} on test set'
        evaluate_and_print_results(
            prefix,
            forward_step_func,
            test_data_iterator,
            model,
            iteration,
            process_non_loss_data_func,
            model_cfg,
            verbose=True,
            write_to_tensorboard=not cfg_container.validation.skip_train,
            non_loss_data_func=non_loss_data_func,
            pg_collection=pg_collection,
            p2p_communicator=p2p_communicator,
        )

    wandb_writer = get_wandb_writer()
    if wandb_writer:
        wandb_writer.finish()

    ft_integration.on_checkpointing_start()
    maybe_finalize_async_save(blocking=True, terminate=True)
    ft_integration.on_checkpointing_end(is_async_finalization=True)

    one_logger and one_logger.log_metrics(
        {'app_finish_time': one_logger_utils.get_timestamp_in_ms()}
    )

    if args.perform_rl_step:
        rl_utils.rl_inference_interface_shutdown()

    ft_integration.shutdown()
    one_logger_utils.finish()


def resolve_ddp_bucket_size(ddp_config, dp_cp_group, overlap_grad_reduce, num_parameters):
    """Resolve the absolute DDP grad-bucket size.

    With ``num_buckets`` set: ``num_parameters // num_buckets``; else if no explicit
    ``bucket_size``: ``max(40_000_000, 1_000_000 * dp_cp_size)``; if ``overlap_grad_reduce``
    is False: ``None`` (overrides the above).
    """
    if ddp_config.num_buckets is not None:
        bucket_size = num_parameters // ddp_config.num_buckets
    elif ddp_config.bucket_size is None:
        bucket_size = max(40000000, 1000000 * get_pg_size(dp_cp_group))
    else:
        bucket_size = ddp_config.bucket_size
    if not overlap_grad_reduce:
        bucket_size = None
    return bucket_size


def get_model(
    model_provider_func,
    model_type=ModelType.encoder_or_decoder,
    wrap_with_ddp=True,
    config=None,
    pg_collection=None,
):
    """Build the model."""
    args = get_args()
    args.model_type = model_type
    if pg_collection is None:
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()

        if args.create_all_gather_group:
            timeout = (
                timedelta(minutes=args.distributed_timeout_minutes)
                if args.distributed_timeout_minutes
                else None
            )
            dp_cp_ag, expt_dp_ag = create_all_gather_groups(
                for_expert_parallelism=(args.expert_model_parallel_size > 1), timeout=timeout
            )
            pg_collection.dp_cp_ag = dp_cp_ag
            pg_collection.expt_dp_ag = expt_dp_ag

            print_rank_0("> created all-gather process groups for AG/RS overlap")
            if expt_dp_ag is not None:
                print_rank_0(">   including expert parallelism AG group")

    if has_nvidia_modelopt:
        from megatron.post_training.checkpointing import has_modelopt_state

        # [ModelOpt]: Check if the checkpoint is a ModelOpt checkpoint and
        # set a flag to use our model provider if so.
        if args.load is not None and has_modelopt_state(args.load):
            print_rank_0(f'ModelOpt checkpoint detected')
            args.modelopt_enabled = True
        elif getattr(args, "export_kd_teacher_load", None):
            # For distillation ckpts without ModelOpt state
            args.modelopt_enabled = True

    # Build model.
    def build_model():
        if (
            get_pg_size(pg_collection.pp) > 1
            and args.virtual_pipeline_model_parallel_size is not None
        ):
            model = []
            vp_size = args.virtual_pipeline_model_parallel_size
            for i in range(vp_size):
                # Set pre_process and post_process only after virtual rank is set.
                pre_process = is_pp_first_stage(pg_collection.pp) and is_vp_first_stage(
                    vp_stage=i, vp_size=vp_size
                )
                post_process = is_pp_last_stage(pg_collection.pp) and is_vp_last_stage(
                    vp_stage=i, vp_size=vp_size
                )
                this_model = model_provider_func(
                    pre_process=pre_process,
                    post_process=post_process,
                    vp_stage=i,
                    config=config,
                    pg_collection=pg_collection,
                )
                this_model.model_type = model_type
                this_model.vp_stage = i
                model.append(this_model)
        else:
            pre_process = is_pp_first_stage(pg_collection.pp)
            post_process = is_pp_last_stage(pg_collection.pp)
            model = model_provider_func(
                pre_process=pre_process,
                post_process=post_process,
                config=config,
                pg_collection=pg_collection,
            )
            model.model_type = model_type
        return model

    if args.init_model_with_meta_device:
        with torch.device('meta'):
            model = build_model()
    else:
        model = build_model()

    if not isinstance(model, list):
        model = [model]

    # For rare operations like post-training logits saving
    # (0.19 arg absent in dcu 0.18.2 argparse)
    if getattr(args, 'freeze_all_layers', False):
        for model_module in model:
            model_module.requires_grad_(False)
            # Additionally freeze expert biases of routers
            for module in model_module.modules():
                if hasattr(module, "frozen_expert_bias"):
                    module.frozen_expert_bias = True

    # Set tensor model parallel attributes if not set.
    # Only parameters that are already tensor model parallel have these
    # attributes set for them. We should make sure the default attributes
    # are set for all params so the optimizer can use them.
    for model_module in model:
        for param in model_module.parameters():
            tensor_parallel.set_defaults_if_not_set_tensor_model_parallel_attributes(param)

    # Print number of parameters.
    num_parameters = sum(
        [sum([p.nelement() for p in model_module.parameters()]) for model_module in model]
    )
    if get_pg_rank(pg_collection.dp) == 0 and get_pg_rank(pg_collection.cp) == 0:
        print(
            ' > number of parameters on (tensor, pipeline) '
            'model parallel rank ({}, {}): {}'.format(
                get_pg_rank(pg_collection.tp), get_pg_rank(pg_collection.pp), num_parameters
            ),
            flush=True,
        )

    # GPU allocation.
    # For FSDP2, we don't allocate GPU memory here. We allocate GPU memory
    # in the fully_shard function of FSDP2 instead.
    if (
        not (args.use_torch_fsdp2 and args.use_cpu_initialization)
        and not args.init_model_with_meta_device
    ):
        for model_module in model:
            model_module.cuda(torch.cuda.current_device())

    # Fp16 conversion.
    if args.fp16 or args.bf16:
        config = get_model_config(model[0])
        model = [Float16Module(config, model_module) for model_module in model]

    # Materialize tensors on meta device (GPU allocation) if not using FSDP2 and not using Megatron FSDP.
    if args.init_model_with_meta_device and not args.use_torch_fsdp2 and not args.use_megatron_fsdp:
        model = [
            to_empty_if_meta_device(model_module, device=torch.device("cuda"))
            for model_module in model
        ]

    # Before TE2.x: The model_module.bfloat16()/model_module.half() above will call the inplace
    #               copy of TE's Float8Tensor, which will write an unwanted value (amax calculated
    #               from the current fp8 param) to its amax_history. The below function will correct
    #               the amax_history back.
    # After TE2.x: Below function is an empty function and does nothing.
    correct_amax_history_if_needed(model)

    if wrap_with_ddp:
        if args.use_torch_fsdp2:
            assert HAVE_FSDP2, "Torch FSDP2 requires torch>=2.4.0"
            DP = torch_FSDP
        elif args.use_megatron_fsdp:
            DP = megatron_FSDP
        else:
            DP = DDP

        config = get_model_config(model[0])

        ddp_config = get_megatron_ddp_config(args)
        if not getattr(args, "use_torch_fsdp2", False):
            # In the Megatron FSDP and DDP use path, we need to initialize the bucket size.
            ddp_config.bucket_size = resolve_ddp_bucket_size(
                ddp_config, pg_collection.dp_cp, ddp_config.overlap_grad_reduce, num_parameters
            )

        # Compute per-chunk bucket sizes / disable_bucketing flags. Bucketing is
        # disabled for non-first chunks, when overlap_param_gather_with_optimizer_step
        # is on, or for non-zero pipeline-parallel ranks.
        pp_rank = get_pg_rank(pg_collection.pp)
        per_chunk_disable_bucketing = [
            (chunk_idx > 0) or args.overlap_param_gather_with_optimizer_step
            for chunk_idx in range(len(model))
        ]
        per_chunk_bucket_sizes = [
            None if (disable or pp_rank > 0) else ddp_config.bucket_size
            for disable in per_chunk_disable_bucketing
        ]

        # Setup stream for ddp initialization. The side-stream may be necessary for cuda graph
        #  capture support with DDP, but we sync it with the current stream to avoid races.
        ddp_stream = torch.cuda.Stream()
        # Wait for the default stream to complete before starting ddp_stream
        ddp_stream.wait_stream(torch.cuda.current_stream())
        # Make ddp_stream start after whatever the default stream already queued
        with torch.cuda.stream(ddp_stream):
            model = wrap_model_chunks_with_ddp(
                model,
                config,
                ddp_config,
                use_layer_wise_distributed_optimizer=getattr(
                    args, 'use_layer_wise_distributed_optimizer', False
                ),
                use_layer_wise_param_layout=getattr(args, 'use_layer_wise_param_layout', True),
                DP=DP,
                pg_collection=pg_collection if args.use_megatron_fsdp else None,
                bucket_sizes=per_chunk_bucket_sizes,
                disable_bucketing_per_chunk=per_chunk_disable_bucketing,
            )
        # End of setup_stream
        # Critical: ensure side-stream work completes before touching params on default stream
        torch.cuda.current_stream().wait_stream(ddp_stream)

        # Broadcast params from data parallel src rank to other data parallel ranks.
        if args.data_parallel_random_init:
            for model_module in model:
                model_module.broadcast_params()

    return model


def setup_model_and_optimizer(
    model_type,
    model_provider_func=None,
    checkpointing_context=None,
    *,
    cfg_container: PretrainConfigContainer | None = None,
    pg_collection: ProcessGroupCollection | MultiModuleProcessGroupCollection | None = None,
    initialize_nonuniform_parallel_runtime: bool = True,
    optimizer_param_group_sync_group=None,
):
    """Setup model and optimizer."""
    args = get_args()
    timers = get_timers()
    one_logger = get_one_logger()

    # Typically, --skip-train is the only thing needed to disable the optimizer.
    has_normal_optimizer = not args.skip_train
    # Even with --skip-train, RL still creates an optimizer unless --no-load-optim is set.
    has_rl_optimizer = args.perform_rl_step and not args.no_load_optim
    skip_optimizer = not (has_normal_optimizer or has_rl_optimizer)
    wrap_with_ddp = not skip_optimizer

    def _build_model_wrapper(wrap_with_ddp: bool):
        if cfg_container is not None and getattr(cfg_container, "model", None) is not None:
            from megatron.training.utils import start_memory_history_recording

            start_memory_history_recording(cfg_container.profiling)

            cfg = cfg_container
            model_config = cfg.model
            builder_cls = model_config.get_builder_cls()
            builder = builder_cls(model_config)
            return builder.build_distributed_models(
                pg_collection=pg_collection,
                ddp_config=cfg.ddp,
                overlap_param_gather_with_optimizer_step=cfg.optimizer.overlap_param_gather_with_optimizer_step,
                use_megatron_fsdp=cfg.dist.use_megatron_fsdp,
                use_torch_fsdp2=cfg.dist.use_torch_fsdp2,
                wrap_with_ddp=wrap_with_ddp,
                data_parallel_random_init=cfg.rng.data_parallel_random_init,
            )
        else:
            assert (
                model_provider_func is not None
            ), "Must provide a model config via config_container or a model_provider_func."
            return get_model(
                model_provider_func,
                model_type,
                wrap_with_ddp=wrap_with_ddp,
                pg_collection=pg_collection,
            )

    model = _build_model_wrapper(wrap_with_ddp)
    unwrapped_model = unwrap_model(model)
    nonuniform_parallel_runtime = get_active_nonuniform_parallel_runtime()
    if nonuniform_parallel_runtime is not None and initialize_nonuniform_parallel_runtime:
        nonuniform_parallel_runtime.canonicalize_model_parameters_after_build(
            model, base_seed=args.seed
        )
        nonuniform_parallel_runtime.attach_grad_sync_hooks(model)

    # (0.19 args absent in dcu 0.18.2 argparse)
    if getattr(args, 'logits_save_dir', None) is not None:
        from megatron.training.distillation import LogitsSaverHooks

        logits_saver = LogitsSaverHooks(
            save_dir=args.logits_save_dir,
            k=args.logits_save_top_k,
            p=args.logits_save_top_p,
            min_k=args.logits_save_top_p_min_k,
            save_dtype=args.logits_save_dtype,
        )
        logits_saver.attach_hooks(unwrapped_model[-1])

    if getattr(args, 'logits_load_dir', None) is not None:
        from megatron.training.distillation import StudentLogitsCapture

        student_logits_capture = StudentLogitsCapture()
        student_logits_capture.attach_hooks(unwrapped_model[-1])

    one_logger and one_logger.log_metrics(
        {"app_build_optimzer_start_time": one_logger_utils.get_timestamp_in_ms()}
    )
    if skip_optimizer:
        optimizer, opt_param_scheduler = None, None
        # In RL inference-only mode, train_iters must still be set despite having no optimizer.
        if args.perform_rl_step:
            update_train_iters(args)
    else:
        config, config_overrides = get_megatron_optimizer_config(args)
        config.timers = timers
        if getattr(args, "use_mup", False):
            model_config_source = (
                unwrapped_model[0] if isinstance(unwrapped_model, list) else unwrapped_model
            )
            model_config = get_model_config(model_config_source)
            mup_overrides = get_mup_config_overrides(
                config=config,
                mup_width_mult=model_config.mup_width_mult,
                optimizer_type=config.optimizer,
            )
            if mup_overrides:
                config_overrides = {**(config_overrides or {}), **mup_overrides}

        optimizer = get_megatron_optimizer(
            config,
            model,
            config_overrides=config_overrides,
            use_gloo_process_groups=args.use_gloo_process_groups,
            pg_collection=pg_collection,
            dump_param_to_param_group_map=args.dump_param_to_param_group_map,
            # Nonuniform parallel recovery rebuilds this optimizer while a
            # failed rank is absent from the default world group; the param
            # group alignment all-gather must then run on the repaired
            # replica's model-parallel group or it waits on the dead rank.
            param_group_sync_group=optimizer_param_group_sync_group,
        )
        opt_param_scheduler = get_optimizer_param_scheduler(optimizer)

    one_logger and one_logger.log_metrics(
        {"app_build_optimzer_finish_time": one_logger_utils.get_timestamp_in_ms()}
    )

    if args.moe_use_upcycling:
        torch.distributed.barrier()
        assert not checkpoint_exists(args.save), (
            "The upcycling destination directory already exists. "
            "Please check if --moe-use-upcycling is mistakenly enabled. "
            "Upcycling should only be set for the first run when converting the dense model. "
            "All subsequent runs should remove this flag. "
        )
        # before changing moe related global args, save them in local variables
        num_experts = args.num_experts
        expert_model_parallel_size = args.expert_model_parallel_size
        moe_ffn_hidden_size = args.ffn_hidden_size

        # set dense model related args in to global args before getting dense model
        args.num_experts = None
        args.expert_model_parallel_size = 1
        args.ffn_hidden_size = moe_ffn_hidden_size * args.moe_upcycling_granularity

        # get dense model
        dense_model_for_upcycling = _build_model_wrapper(wrap_with_ddp=True)

        # recover moe upcycling related args in global args before executing upcycling
        args.num_experts = num_experts
        args.expert_model_parallel_size = expert_model_parallel_size
        args.ffn_hidden_size = moe_ffn_hidden_size

        # execute upcycling
        _, args.num_floating_point_operations_so_far = upcycling_utils.load_and_upcycle_model(
            load_checkpoint,
            unwrapped_model,
            dense_model_for_upcycling,
            load_kwargs={
                'model': dense_model_for_upcycling,
                'optimizer': None,
                'opt_param_scheduler': None,
            },
        )
        args.iteration = 1
        save_checkpoint(
            args.iteration, model, None, None, args.num_floating_point_operations_so_far
        )
        torch.distributed.barrier()
        del dense_model_for_upcycling
        if (args.fp16 or args.bf16) and optimizer is not None:
            optimizer.reload_model_params()
        print_rank_0(f'Upcycled checkpoint saved to {args.save}')

    if (
        args.load is not None or args.pretrained_checkpoint is not None
    ) and not args.moe_use_upcycling:
        assert (
            get_active_nonuniform_parallel_runtime() is None
        ), "--nonuniform-parallel-layout does not support load_checkpoint / pretrained checkpoints"
        one_logger and one_logger.log_metrics(
            {'load_checkpoint_start_time': one_logger_utils.get_timestamp_in_ms()}
        )
        timers('load-checkpoint', log_level=0).start(barrier=True)

        ckpt_pgc = getattr(unwrapped_model[0], "pg_collection", None)
        args.iteration, args.num_floating_point_operations_so_far = load_checkpoint(
            model,
            optimizer,
            opt_param_scheduler,
            checkpointing_context=checkpointing_context,
            skip_load_to_model_and_opt=HAVE_FSDP2
            and getattr(args, "use_torch_fsdp2", False)
            and args.ckpt_format == "torch_dist",
            tp_group=ckpt_pgc.tp if ckpt_pgc is not None else None,
            pp_group=ckpt_pgc.pp if ckpt_pgc is not None else None,
            dp_cp_group=ckpt_pgc.dp_cp if ckpt_pgc is not None else None,
            dp_group=ckpt_pgc.dp if ckpt_pgc is not None else None,
            expt_dp_group=ckpt_pgc.expt_dp if ckpt_pgc is not None else None,
            rng_state_key_prefix=getattr(unwrapped_model[0], "rng_state_key_prefix", ""),
        )
        timers('load-checkpoint').stop(barrier=True)
        timers.log(['load-checkpoint'])
        one_logger and one_logger.log_metrics(
            {
                'load_checkpoint_finish_time': one_logger_utils.get_timestamp_in_ms(),
                'load_checkpoint_time': timers('load-checkpoint').active_time(),
            }
        )
    else:
        args.iteration = 0
        args.num_floating_point_operations_so_far = 0

    # Validate that the world size can accommodate the current batch size.
    # This catches the case where GPUs were scaled up mid-training but the
    # current position in the batch size schedule yields a batch size that
    # is too small for the number of data-parallel replicas.
    num_microbatches = get_num_microbatches()
    current_global_batch_size = get_current_global_batch_size()
    data_parallel_size = (
        mpu.get_data_parallel_world_size()
        if mpu.model_parallel_is_initialized()
        else args.data_parallel_size
    )
    assert num_microbatches is not None and num_microbatches >= 1, (
        f'current global batch size ({current_global_batch_size}) is too small for '
        f'micro_batch_size ({args.micro_batch_size}) * data_parallel_size ({data_parallel_size}) = '
        f'{args.micro_batch_size * data_parallel_size}. The world size cannot accommodate the '
        f'batch size. This can happen when resuming with more GPUs than the current batch size '
        f'schedule entry supports.'
    )

    # get model without FP16 and/or DDP wrappers
    if (
        args.iteration == 0
        and len(unwrapped_model) == 1
        and hasattr(unwrapped_model[0], 'init_state_dict_from_bert')
    ):
        print_rank_0("Initializing ICT from pretrained BERT model")
        unwrapped_model[0].init_state_dict_from_bert()
        if args.fp16:
            optimizer.reload_model_params()

    # Convert checkpoint format.
    if args.ckpt_convert_format is not None:
        load_ckpt_format = args.ckpt_format
        args.ckpt_format = args.ckpt_convert_format
        args.save = os.path.join(args.ckpt_convert_save, args.ckpt_convert_format)
        update_use_dist_ckpt(args)

        save_checkpoint(
            args.iteration,
            model,
            optimizer,
            opt_param_scheduler,
            args.num_floating_point_operations_so_far,
            preprocess_common_state_dict_fn=preprocess_common_state_dict,
        )

        print_rank_0("> converted checkpoint: %s -> %s." % (load_ckpt_format, args.ckpt_format))
        torch.distributed.barrier()
        exit()

    return model, optimizer, opt_param_scheduler


def dummy_train_step(data_iterator):
    """Single dummy training step."""
    args = get_args()
    nonuniform_parallel_runtime = get_active_nonuniform_parallel_runtime()

    num_microbatches = get_num_microbatches()
    rerun_state_machine = get_rerun_state_machine()
    while rerun_state_machine.should_run_forward_backward(data_iterator):
        _drain_one_train_step_data_iterator(
            data_iterator,
            args=args,
            nonuniform_parallel_runtime=nonuniform_parallel_runtime,
            num_microbatches=num_microbatches,
        )


def _drain_one_train_step_data_iterator(
    data_iterator, *, args, nonuniform_parallel_runtime, num_microbatches
) -> None:
    """Consume one train step worth of batches without running model compute."""

    if nonuniform_parallel_runtime is None:
        tp_rank = mpu.get_tensor_model_parallel_rank()
        broadcast_src_rank = mpu.get_tensor_model_parallel_src_rank()
        broadcast_group = mpu.get_tensor_model_parallel_group()
        is_pipeline_first_stage = mpu.is_pipeline_first_stage()
        is_pipeline_last_stage = mpu.is_pipeline_last_stage()
        cp_group = get_context_parallel_group()
        hybrid_cp_group_func = get_hybrid_data_context_parallel_groups
    else:
        tp_rank = nonuniform_parallel_runtime.metadata.stage_rank.tp_rank
        broadcast_src_rank = nonuniform_parallel_runtime.tp_broadcast_src_rank()
        broadcast_group = nonuniform_parallel_runtime.process_groups.tp
        is_pipeline_first_stage = nonuniform_parallel_runtime.is_pipeline_first_stage()
        is_pipeline_last_stage = nonuniform_parallel_runtime.is_pipeline_last_stage()
        cp_group = nonuniform_parallel_runtime.process_groups.cp
        hybrid_cp_group_func = None

    has_cu_seqlens = getattr(args, 'sft', False) or getattr(
        args, 'dataloader_inter_document_masking', False
    )
    is_hybrid_cp = args.hybrid_context_parallel

    BATCH_KEYS = [
        "tokens",
        "labels",
        "loss_mask",
        "position_ids",
        "attention_mask",
        "cu_seqlens",
        "cu_seqlens_padded",
        "max_seqlen",
        "local_cp_size",
        "hybrid_cp_group",
    ]

    for _ in range(num_microbatches):
        # Re-use methods used in get_batch() from pretrain_{gpt, mamba}.py.
        batch = {}
        if tp_rank == 0:
            batch = next(data_iterator)
            for key in BATCH_KEYS:
                batch[key] = (
                    batch[key].cuda(non_blocking=True)
                    if key in batch and batch[key] is not None
                    else None
                )
        batch = get_batch_on_this_tp_rank(
            batch,
            broadcast_src_rank=broadcast_src_rank,
            broadcast_group=broadcast_group,
            has_cu_seqlens=has_cu_seqlens,
            is_hybrid_cp=is_hybrid_cp,
            create_attention_mask_in_dataloader=args.create_attention_mask_in_dataloader,
            cp_size=args.context_parallel_size,
            tp_rank=tp_rank,
            micro_batch_size=args.micro_batch_size,
            seq_length=args.seq_length,
            mtp_on_this_rank=False,
            pipeline_model_parallel_size=args.pipeline_model_parallel_size,
            is_pipeline_first_stage=is_pipeline_first_stage,
            is_pipeline_last_stage=is_pipeline_last_stage,
        )
        batch = get_batch_on_this_cp_rank(
            batch,
            is_hybrid_cp=is_hybrid_cp,
            cp_group=cp_group,
            hybrid_cp_group_func=hybrid_cp_group_func,
        )


def _wait_pending_recovery_transfer(recovery_step_state: RecoveryStepState | None) -> None:
    """Wait once for a healthy rank's donor transfer."""

    if recovery_step_state is None or recovery_step_state.pending_transfer is None:
        return
    transfer = recovery_step_state.pending_transfer
    if getattr(transfer, "_nonuniform_train_step_wait_attempted", False):
        return
    setattr(transfer, "_nonuniform_train_step_wait_attempted", True)
    transfer.wait()


def train_step(
    forward_step_func,
    data_iterator,
    model,
    optimizer,
    opt_param_scheduler,
    config,
    forward_backward_func,
    iteration=None,
    pg_collection: Optional[ProcessGroupCollection | MultiModuleProcessGroupCollection] = None,
    p2p_communicator: Optional[P2PCommunicator] = None,
    recovery_step_state: RecoveryStepState | None = None,
):
    """Run one training step and drain a pending recovery transfer on every error path."""

    try:
        return _train_step_impl(
            forward_step_func,
            data_iterator,
            model,
            optimizer,
            opt_param_scheduler,
            config,
            forward_backward_func,
            iteration=iteration,
            pg_collection=pg_collection,
            p2p_communicator=p2p_communicator,
            recovery_step_state=recovery_step_state,
        )
    except BaseException:
        _wait_pending_recovery_transfer(recovery_step_state)
        raise


def _train_step_impl(
    forward_step_func,
    data_iterator,
    model,
    optimizer,
    opt_param_scheduler,
    config,
    forward_backward_func,
    iteration=None,
    pg_collection: Optional[ProcessGroupCollection | MultiModuleProcessGroupCollection] = None,
    p2p_communicator: Optional[P2PCommunicator] = None,
    recovery_step_state: RecoveryStepState | None = None,
):
    """Single training step.

    pg_collection: optional carrier forwarded to the schedule for the cross-grid case; None
        preserves the default behavior. Reductions source per-rank groups from the model.
    p2p_communicator: optional communicator forwarded to the schedule for cross-grid P2P; None
        preserves the default behavior.
    """
    args = get_args()
    timers = get_timers()
    nonuniform_parallel_runtime = get_active_nonuniform_parallel_runtime()

    rerun_state_machine = get_rerun_state_machine()
    save_params_in_this_iteration = (
        args.save_params_interval is not None and (iteration + 1) % args.save_params_interval == 0
    )
    save_activations_in_this_iteration = (
        args.save_activations_interval is not None
        and (iteration + 1) % args.save_activations_interval == 0
    )
    save_tpe_in_this_iteration = (
        args.save_tokens_per_expert_interval is not None
        and (iteration + 1) % args.save_tokens_per_expert_interval == 0
    )
    save_wgrads_in_this_iteration = (
        args.save_wgrads_interval is not None and (iteration + 1) % args.save_wgrads_interval == 0
    )
    save_dgrads_in_this_iteration = (
        args.save_dgrads_interval is not None and (iteration + 1) % args.save_dgrads_interval == 0
    )
    is_catchup_recovery_step = recovery_step_state is not None and recovery_step_state.role in (
        RecoveryStepRole.HEALTHY_CONTRIBUTOR,
        RecoveryStepRole.ZERO_GRADIENT_PARTICIPANT,
    )
    if is_catchup_recovery_step:
        if rerun_state_machine.state is not RerunState.NOT_RUNNING_YET:
            raise RuntimeError(
                "nonuniform parallel recovery requires rerun state NOT_RUNNING_YET at train-step entry"
            )
        recovery_group = nonuniform_parallel_runtime.process_groups.active
        rerun_state_machine.set_reduction_group(recovery_group)
        timings_ns = recovery_step_state.timings_ns
        if timings_ns is None:
            timings_ns = {}
        role_name = (
            "healthy"
            if recovery_step_state.role is RecoveryStepRole.HEALTHY_CONTRIBUTOR
            else "damaged"
        )
        if recovery_step_state.role is RecoveryStepRole.HEALTHY_CONTRIBUTOR:
            nonuniform_parallel_runtime._recovery_grad_sync_enter_callback = functools.partial(
                _log_nonuniform_parallel_recovery_event,
                "healthy_grad_sync_entered",
                iteration=iteration,
                epoch=recovery_step_state.membership_epoch.epoch_id,
                replica=nonuniform_parallel_runtime.metadata.stage_rank.replica_id,
                role=role_name,
                action=RecoveryAction.RECONFIGURE,
                timings_ns=timings_ns,
            )
    if nonuniform_parallel_runtime is not None:
        if recovery_step_state is None:
            nonuniform_parallel_runtime.advance_membership_epoch(
                step=iteration if iteration is not None else 0
            )
        else:
            if iteration != recovery_step_state.iteration:
                raise RuntimeError("recovery step state iteration does not match train_step")
            if nonuniform_parallel_runtime.membership_epoch != recovery_step_state.membership_epoch:
                raise RuntimeError("recovery step state MembershipEpoch does not match runtime")
            if tuple(nonuniform_parallel_runtime.topology.layout.active_ranks) != tuple(
                recovery_step_state.membership_epoch.active_ranks
            ):
                raise RuntimeError("recovery step active ranks do not match target runtime")
            local_replica_id = nonuniform_parallel_runtime.metadata.stage_rank.replica_id
            if (
                recovery_step_state.role is RecoveryStepRole.ZERO_GRADIENT_PARTICIPANT
                and local_replica_id not in recovery_step_state.rebuild_target_replica_ids
            ):
                raise RuntimeError("zero-gradient participant is not in a rebuild target replica")
            if (
                recovery_step_state.role is RecoveryStepRole.HEALTHY_CONTRIBUTOR
                and local_replica_id in recovery_step_state.rebuild_target_replica_ids
            ):
                raise RuntimeError(
                    "a rebuild target replica cannot be a healthy recovery contributor"
                )
    elif recovery_step_state is not None:
        raise RuntimeError("recovery step state requires an active nonuniform parallel runtime")

    if (
        recovery_step_state is not None
        and recovery_step_state.role is RecoveryStepRole.ZERO_GRADIENT_PARTICIPANT
    ):
        if recovery_step_state.rebuild_target_replica_ids == frozenset(
            nonuniform_parallel_runtime.topology.layout.replica_ids
        ):
            raise RuntimeError("all-replica recovery must train normally after migration")
        if data_iterator is not None:
            raise RuntimeError("zero-gradient recovery participant cannot receive a data iterator")
        rerun_data_iterator = None
    else:
        rerun_data_iterator = data_iterator

    losses_reduced = []
    while rerun_state_machine.should_run_forward_backward(rerun_data_iterator):
        # Set grad to zero.
        for model_chunk in model:
            model_chunk.zero_grad_buffer()
            # If saving main_grads in this iteration, then all-reduce instead of reduce-scatter.
            model_chunk.force_all_reduce = save_wgrads_in_this_iteration
        optimizer.zero_grad()

        if (
            recovery_step_state is not None
            and recovery_step_state.role is RecoveryStepRole.ZERO_GRADIENT_PARTICIPANT
        ):
            for model_chunk in model:
                model_chunk.start_zero_grad_sync()
            if config.finalize_model_grads_func is None:
                raise RuntimeError("zero-gradient recovery requires a model-grad finalize hook")
            total_num_tokens = (
                torch.zeros([], dtype=torch.int, device=torch.cuda.current_device())
                if config.calculate_per_token_loss
                else None
            )
            saved_schedule_timers = getattr(config, "timers", None)
            try:
                config.timers = None
                config.finalize_model_grads_func(
                    model,
                    total_num_tokens,
                    pg_collection=pg_collection,
                    force_all_reduce=save_wgrads_in_this_iteration,
                )
            finally:
                config.timers = saved_schedule_timers
            for model_chunk in model:
                model_chunk.force_all_reduce = False
            continue

        if has_nvidia_modelopt and getattr(args, "modelopt_enabled", False):
            # Distillation shape-adjust reads parallel_state; only for modelopt-enabled runs.
            adjust_tensor_shapes_fn = get_tensor_shapes_adjust_fn_for_distillation(
                model,
                seq_length=args.seq_length,
                micro_batch_size=args.micro_batch_size,
                decoder_seq_length=args.decoder_seq_length,
            )
        else:
            adjust_tensor_shapes_fn = None

        # For the mxfp8_param with reuse_grad_buf_for_mxfp8_param_ag and dp_ag_overlap,
        # we need to call the _copy_main_params_to_param_buffer() after the grad buffer
        # is zeroed by zero_grad_buffer() because param and grad buffer are shared.
        #
        # However, we should skip this on the first iteration when forward_pre_hook is disabled,
        # because:
        # 1. The first iteration's params are already in param.data (from init or checkpoint).
        # 2. Without forward_pre_hook, finish_param_sync() won't be called to zero the grad buffer,
        #    so the main grads will be polluted by the main params.
        #
        # Exception: when a full-iteration CUDA graph has been captured, the all-gather
        # and subsequent param_data zero are baked into the graph and replay
        # unconditionally. We must populate param_data so the replayed AG gathers
        # correct weights, even when forward pre-hooks are disabled.
        if args.reuse_grad_buf_for_mxfp8_param_ag and args.overlap_param_gather:
            # Check if forward_pre_hook is enabled by checking if hooks are registered.
            forward_pre_hook_enabled = len(model[0].remove_forward_pre_hook_handles) > 0
            full_cg_captured = FullCudaGraphWrapper.cuda_graph.get("training") is not None
            if forward_pre_hook_enabled or full_cg_captured:
                for optim_instance in optimizer.chained_optimizers:
                    if isinstance(optim_instance, DistributedOptimizer):
                        optim_instance._copy_main_params_to_param_buffer()

        # Forward pass.
        if save_activations_in_this_iteration:
            enable_activation_logging(model, args.save)
        if save_tpe_in_this_iteration:
            enable_tokens_per_expert_logging(model, args.save)
        if save_dgrads_in_this_iteration:
            enable_dgrad_logging(model, args.save)
        if is_catchup_recovery_step and "healthy_forward_started" not in timings_ns:
            _log_nonuniform_parallel_recovery_event(
                "healthy_forward_started",
                iteration=iteration,
                epoch=recovery_step_state.membership_epoch.epoch_id,
                replica=nonuniform_parallel_runtime.metadata.stage_rank.replica_id,
                role="healthy",
                action=RecoveryAction.RECONFIGURE,
                timings_ns=timings_ns,
            )
        saved_schedule_timers = getattr(config, "timers", None)
        try:
            if is_catchup_recovery_step:
                config.timers = None
            losses_reduced = forward_backward_func(
                forward_step_func=forward_step_func,
                data_iterator=data_iterator,
                model=model,
                num_microbatches=get_num_microbatches(),
                seq_length=args.seq_length,
                micro_batch_size=args.micro_batch_size,
                decoder_seq_length=args.decoder_seq_length,
                forward_only=False,
                adjust_tensor_shapes_fn=adjust_tensor_shapes_fn,
                force_all_reduce=save_wgrads_in_this_iteration,
                p2p_communicator=p2p_communicator,
                pg_collection=pg_collection,
            )
        finally:
            config.timers = saved_schedule_timers
        if save_activations_in_this_iteration:
            save_activations(iteration + 1)
            disable_activation_logging()
        if save_tpe_in_this_iteration:
            save_tokens_per_expert(iteration + 1)
            disable_tokens_per_expert_logging()
        if save_dgrads_in_this_iteration:
            save_dgrads(iteration + 1)
            disable_dgrad_logging()

        # Advance the router tracer step if active.
        # (import falls back to None on 0.18.2, which lacks the tracer)
        tracer = get_moe_router_tracer() if get_moe_router_tracer is not None else None
        if tracer is not None:
            tracer.advance_step(iteration)

        # Reset force_all_reduce field.
        for model_chunk in model:
            model_chunk.force_all_reduce = False

    _wait_pending_recovery_transfer(recovery_step_state)
    if is_catchup_recovery_step:
        get_timers().set_barrier_group(nonuniform_parallel_runtime.process_groups.active)

    def _save_state_dict(attr_name, label):
        # Collect state_dict of the given attribute for each parameter.
        state_dict = defaultdict(dict)
        for model_chunk_id, model_chunk in enumerate(model):
            model_chunk_name = f"model_chunk{model_chunk_id}"
            unwrapped_model_chunk = unwrap_model(model_chunk)
            for param_name, param in unwrapped_model_chunk.named_parameters():
                if getattr(param, attr_name, None) is not None:
                    tensor_on_cpu = getattr(param, attr_name).cpu()
                    state_dict[model_chunk_name][param_name] = tensor_on_cpu

        # iteration is 0-indexed, move to 1-indexed for checkpoint name and logging.
        save_grads(args.save, state_dict, iteration + 1, label)

    # Checkpoint wgrads with parameter names.
    if save_wgrads_in_this_iteration:
        _save_state_dict(attr_name="main_grad", label="wgrads")

    should_checkpoint, should_exit, exit_code = rerun_state_machine.should_checkpoint_and_exit()
    if should_exit:
        return {}, True, should_checkpoint, should_exit, exit_code, None, None, 0

    # Empty unused memory.
    if args.empty_unused_memory_level >= 1:
        torch.cuda.empty_cache()

    # Vision gradients.
    if args.vision_pretraining and args.vision_pretraining_type == "dino":
        unwrapped_model = unwrap_model(model[0])
        unwrapped_model.cancel_gradients_last_layer(args.curr_iteration)

    # Update parameters.

    timers('optimizer', log_level=1).start(barrier=args.barrier_with_L1_time)
    update_successful, grad_norm, num_zeros_in_grad = optimizer.step()

    # get max attention logit for logging and run clip_qk()
    # Part of MuonClip Optimizer step
    log_max_attention_logit = 0
    if args.qk_clip or args.log_max_attention_logit:
        log_max_attention_logit = clip_qk(model, log_max_only=not args.qk_clip)

    timers('optimizer').stop()

    # Checkpoint params with parameter names.
    if save_params_in_this_iteration:
        _save_state_dict(attr_name="data", label="params")

    # Reductions source per-rank groups from the model (encoder rank -> encoder groups).
    pg_collection = get_attr_wrapped_model(model[0], "pg_collection")
    if pg_collection is None:
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    for _required in ("mp", "pp", "dp_cp"):
        assert (
            getattr(pg_collection, _required, None) is not None
        ), f"model pg_collection used by train_step must define {_required}"
    mp_group = pg_collection.mp
    dp_cp_group = pg_collection.dp_cp
    is_last_stage = is_pp_last_stage(pg_collection.pp)
    # when freezing sub-models we may have a mixture of successful and unsucessful ranks,
    # so we must gather across mp ranks
    update_successful = logical_and_across_model_parallel_group(update_successful, group=mp_group)
    # grad_norm and num_zeros_in_grad will be None on ranks without trainable params,
    # so we must gather across mp ranks
    grad_norm = reduce_max_stat_across_model_parallel_group(grad_norm, group=mp_group)
    if args.log_num_zeros_in_grad:
        num_zeros_in_grad = reduce_max_stat_across_model_parallel_group(
            num_zeros_in_grad, group=mp_group
        )
    if is_catchup_recovery_step:
        active_group = nonuniform_parallel_runtime.process_groups.active
        update_successful = logical_and_across_model_parallel_group(
            update_successful, group=active_group
        )
        grad_norm = reduce_max_stat_across_model_parallel_group(grad_norm, group=active_group)
        if args.log_num_zeros_in_grad:
            num_zeros_in_grad = reduce_max_stat_across_model_parallel_group(
                num_zeros_in_grad, group=active_group
            )

    # Vision momentum.
    if args.vision_pretraining and args.vision_pretraining_type == "dino":
        unwrapped_model = unwrap_model(model[0])
        unwrapped_model.update_momentum(args.curr_iteration)

    # Update learning rate.
    if update_successful:
        opt_param_scheduler.step(increment=get_current_running_global_batch_size())
        skipped_iter = 0
    else:
        skipped_iter = 1

    # Empty unused memory.
    if args.empty_unused_memory_level >= 2:
        torch.cuda.empty_cache()

    if nonuniform_parallel_runtime is not None:
        if is_catchup_recovery_step:
            _log_nonuniform_parallel_recovery_event(
                "recovery_step_done",
                iteration=iteration,
                epoch=recovery_step_state.membership_epoch.epoch_id,
                replica=nonuniform_parallel_runtime.metadata.stage_rank.replica_id,
                role=role_name,
                action=RecoveryAction.RECONFIGURE,
                timings_ns=timings_ns,
            )
            pause_start = timings_ns.get("fault_detected")
            forward_start = timings_ns.get("healthy_forward_started")
            grad_enter = timings_ns.get("healthy_grad_sync_entered")
            done = timings_ns.get("recovery_step_done")
            if forward_start is not None and pause_start is not None and done is not None:
                print(
                    json.dumps(
                        {
                            "event": "recovery_metrics",
                            "healthy_pause_ms": (forward_start - pause_start) / 1_000_000,
                            "grad_wait_ms": (
                                (done - grad_enter) / 1_000_000 if grad_enter is not None else None
                            ),
                            "logical_rank": get_nonuniform_parallel_logical_rank(),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
            print_rank_0(
                f"nonuniform parallel recovery step {iteration} completed without loss reporting"
            )
            return (
                {},
                skipped_iter,
                should_checkpoint,
                should_exit,
                exit_code,
                grad_norm,
                num_zeros_in_grad,
                log_max_attention_logit,
            )
        loss_reduced = nonuniform_parallel_runtime.reduce_loss_report(losses_reduced, sft=args.sft)
        return (
            loss_reduced,
            skipped_iter,
            should_checkpoint,
            should_exit,
            exit_code,
            grad_norm,
            num_zeros_in_grad,
            log_max_attention_logit,
        )

    if is_last_stage and losses_reduced:
        # Average loss across microbatches.
        # Last stage may have no loss (e.g. MIMO encoder-grid ranks).
        loss_reduced = {}
        for key in losses_reduced[0].keys():
            val = [x[key].view(-1) for x in losses_reduced]
            if val[0].numel() == 2:
                # there is one dict per microbatch. in new reporting, we average
                # over the total number of tokens across the global batch.
                val = torch.vstack(val).sum(dim=0)
                torch.distributed.all_reduce(val, group=dp_cp_group)
                loss_reduced[key] = val[0] / val[1]
            elif val[0].numel() == 1:
                # legacy behavior, we average over the number of microbatches
                val = torch.cat(val).mean()
                loss_reduced[key] = val
            else:
                raise ValueError(f"Invalid value shape: {val[0].shape} for key {key}")
        return (
            loss_reduced,
            skipped_iter,
            should_checkpoint,
            should_exit,
            exit_code,
            grad_norm,
            num_zeros_in_grad,
            log_max_attention_logit,
        )
    return (
        {},
        skipped_iter,
        should_checkpoint,
        should_exit,
        exit_code,
        grad_norm,
        num_zeros_in_grad,
        log_max_attention_logit,
    )


def enable_forward_pre_hook(model_chunks):
    for model_chunk in model_chunks:
        assert isinstance(model_chunk, DDP)
        model_chunk.enable_forward_pre_hook()


def disable_forward_pre_hook(model_chunks, optimizer=None, param_sync=True):
    if param_sync and optimizer is not None:
        optimizer.prepare_model_params_for_param_sync()
    for model_chunk in model_chunks:
        assert isinstance(model_chunk, DDP)
        model_chunk.disable_forward_pre_hook(param_sync=param_sync)


def force_param_sync(model_chunks: list[DDP], optimizer=None) -> None:
    if optimizer is not None:
        optimizer.prepare_model_params_for_param_sync()
    for model_chunk in model_chunks:
        assert isinstance(model_chunk, DDP)
        model_chunk.start_param_sync(force_sync=True)


def _assert_align_grad_reduce_locked_off(args) -> None:
    """Reject aligned grad-reduce on the nonuniform executor path.

    Locked off in nonuniform_feature.py (P4, 2026-09-15): with
    config.grad_sync_func wired, the non-interleaved schedule defers
    enable_grad_sync() on every non-first PP stage to the pipeline bubble,
    so DDP per-param grad-ready counts never fill on the last stage, the
    golden baseline never forms, and recovery landing validation fails.
    This guard fires if anything re-enables the flag after feature
    normalization. See nonuniform_feature.py for the full rationale.
    """

    if get_active_nonuniform_parallel_runtime() is not None:
        assert not getattr(args, 'align_grad_reduce', False), (
            '--nonuniform-parallel-layout requires align_grad_reduce=False '
            '(normalized by nonuniform_feature.py): aligned grad-reduce defers '
            'the last PP stage grad sync past every backward hook, leaving the '
            'DDP grad-ready baseline empty and failing recovery validation'
        )


def _refresh_train_step_model_hooks(args, config, model) -> None:
    _assert_align_grad_reduce_locked_off(args)
    if isinstance(model[0], (megatron_FSDP, DDP)) and args.overlap_grad_reduce:
        config.no_sync_func = [model_chunk.no_sync for model_chunk in model]
        if len(model) == 1:
            config.no_sync_func = config.no_sync_func[0]
        if args.align_grad_reduce:
            config.grad_sync_func = [model_chunk.start_grad_sync for model_chunk in model]
            if len(model) == 1:
                config.grad_sync_func = config.grad_sync_func[0]
    if args.overlap_param_gather and args.align_param_gather:
        config.param_sync_func = [model_chunk.start_param_sync for model_chunk in model]
        if len(model) == 1:
            config.param_sync_func = config.param_sync_func[0]


def _rebuild_forward_backward_func_after_nonuniform_parallel_recovery(args, pg_collection):
    if args.cuda_graph_impl != "none":
        raise RuntimeError(
            "--nonuniform-parallel-prototype-elastic-config does not support CUDA graph training"
        )
    if args.optimizer_cuda_graph:
        raise RuntimeError(
            "--nonuniform-parallel-prototype-elastic-config does not support optimizer CUDA graphs"
        )
    if args.moe_expert_rank_capacity_factor is not None:
        raise RuntimeError(
            "--nonuniform-parallel-prototype-elastic-config does not support MoE paged stash"
        )
    return get_forward_backward_func(schedule_pg_collection=pg_collection)


def _nonuniform_parallel_recovery_barrier(active_ranks: tuple[int, ...], group) -> None:
    if not torch.distributed.is_initialized() or group is None:
        return
    if get_nonuniform_parallel_logical_rank() not in active_ranks:
        return
    torch.distributed.barrier(group=group)


def _log_nonuniform_parallel_recovery_event(
    event: str,
    *,
    iteration: int,
    epoch: int,
    replica: int | tuple[int, ...] | None,
    role: str,
    action: RecoveryAction,
    timings_ns: dict[str, int],
) -> None:
    timestamp_ns = time.perf_counter_ns()
    timings_ns[event] = timestamp_ns
    print(
        json.dumps(
            {
                "event": event,
                "epoch": epoch,
                "iteration": iteration,
                "logical_rank": get_nonuniform_parallel_logical_rank(),
                "replica": replica,
                "role": role,
                "action": action.value,
                "timestamp_ns": timestamp_ns,
            },
            sort_keys=True,
        ),
        flush=True,
    )


def _get_nonuniform_parallel_active_rank_group():
    nonuniform_parallel_runtime = get_active_nonuniform_parallel_runtime()
    if nonuniform_parallel_runtime is None:
        return None, 0
    active_ranks = tuple(nonuniform_parallel_runtime.topology.layout.active_ranks)
    group = getattr(getattr(nonuniform_parallel_runtime, "process_groups", None), "active", None)
    if group is None:
        group = get_or_create_nonuniform_parallel_group(
            active_ranks, namespace=_ACTIVE_PROCESS_GROUP_NAMESPACE
        )
    return group, nonuniform_parallel_distributed_rank(active_ranks[0])


def _refresh_nonuniform_parallel_args_after_recovery(args, target_runtime) -> None:
    apply_nonuniform_parallel_topology_to_args(
        args, target_runtime.topology, rank=args.rank, update_global_batch_size=True
    )
    _reconfigure_nonuniform_parallel_microbatches(args, args.nonuniform_parallel_microbatch_plan)


def _reconfigure_nonuniform_parallel_microbatches(args, plan: ReplicaMicrobatchPlan) -> None:
    reconfigure_num_microbatches_calculator(
        rank=args.rank,
        global_batch_size=args.global_batch_size,
        micro_batch_size=args.micro_batch_size,
        data_parallel_size=args.data_parallel_size,
        decrease_batch_size_if_needed=getattr(args, "decrease_batch_size_if_needed", False),
        step_batch_size_schedule=getattr(args, "step_batch_size_schedule", None),
        seq_length=getattr(args, "seq_length", None),
        nonuniform_microbatch_plan=plan,
    )


def _set_nonuniform_parallel_microbatch_plan(args, plan: ReplicaMicrobatchPlan) -> None:
    """Install one rank-local plan in args and the shared calculator."""

    args.nonuniform_parallel_microbatch_plan = plan
    _reconfigure_nonuniform_parallel_microbatches(args, plan)


def _refresh_nonuniform_parallel_model_config_after_recovery(cfg_container, target_runtime) -> None:
    """Refresh and validate the config actually used by either model builder."""
    from megatron.training.arguments import core_transformer_config_from_args

    rank_layout = target_runtime.metadata.stage_rank
    layout = target_runtime.topology.layout
    expected_layout = PipelineParallelLayerLayout(
        layout=layout.pipeline_model_parallel_layout(rank_layout.replica_id),
        pipeline_model_parallel_size=rank_layout.local_pp_size,
    )
    if cfg_container is not None and getattr(cfg_container, "model", None) is not None:
        transformer_config = dataclasses.replace(
            cfg_container.model.transformer,
            tensor_model_parallel_size=rank_layout.local_tp_size,
            pipeline_model_parallel_size=rank_layout.local_pp_size,
            pipeline_model_parallel_layout=expected_layout,
        )
        cfg_container.model.transformer = transformer_config
    else:
        # The model-provider entry uses the hcu cached args conversion. Its cache
        # is scoped to the immutable layout, so this cannot reuse donor config.
        transformer_config = core_transformer_config_from_args(get_args())
    if (
        transformer_config.tensor_model_parallel_size != rank_layout.local_tp_size
        or transformer_config.pipeline_model_parallel_size != rank_layout.local_pp_size
        or getattr(transformer_config.pipeline_model_parallel_layout, "layout", None)
        != expected_layout.layout
    ):
        raise RuntimeError("recovery model config does not match the target TP/PP layer layout")


def _rebind_nonuniform_parallel_model_process_groups(model, target_runtime) -> None:
    """Retarget cached process-group carriers without rebuilding model state."""
    for model_chunk in model:
        for module in model_chunk.modules():
            if hasattr(module, "pg_collection"):
                module.pg_collection = target_runtime.pg_collection
            if hasattr(module, "tp_group"):
                module.tp_group = target_runtime.tp_group


def _rebind_nonuniform_parallel_optimizer_process_groups(optimizer, target_runtime) -> None:
    """Retarget optimizer collectives while preserving parameters and state objects."""

    pg_collection = target_runtime.pg_collection
    stack = [optimizer]
    while stack:
        current = stack.pop()
        children = getattr(current, "chained_optimizers", None)
        if children is not None:
            stack.extend(children)
            continue
        if hasattr(current, "grad_stats_parallel_group"):
            current.grad_stats_parallel_group = pg_collection.mp
        if hasattr(current, "tp_group"):
            current.tp_group = pg_collection.tp


def _finish_calibration_measurement(
    *,
    job,
    windows,
    injection_wait_seconds,
    executor_recovery_seconds,
    low_fidelity_throughput,
    args,
):
    """Freeze one calibration job's windows into its record and write it.

    ``windows`` holds one independent ``(throughput, progress)`` window per
    repeat, each frozen at its last training observation, so the measured
    face carries real repeats and nothing else leaks into its denominator.
    The analytical baseline was captured from the startup compile (a
    calibration job compiles without the frozen table), so the record
    carries the measured value and the model value side by side — which is
    exactly what the bound needs to raise its ceiling over every measured
    value. The memory peak is the MAX over the active ranks, taken over the
    still-healthy active group after the last window: on a heterogeneous
    layout the tightest rank is not necessarily rank 0, and only rank 0
    writes the record.
    """

    import torch.distributed as dist
    from hcu_megatron.features_manager.nonuniform.nonuniform_calibration_job import (
        finish_measurement,
        write_record,
    )

    from megatron.core.recovery_decision.physical_topology import PhysicalTopology

    peak_memory_bytes = 0
    if torch.cuda.is_available():
        peak_memory_bytes = int(torch.cuda.max_memory_allocated())
    group = getattr(
        getattr(get_active_nonuniform_parallel_runtime(), "process_groups", None),
        "active",
        None,
    )
    if group is not None and dist.is_initialized():
        holder = torch.tensor([peak_memory_bytes], dtype=torch.int64)
        if torch.cuda.is_available():
            holder = holder.to(torch.device("cuda", torch.cuda.current_device()))
        dist.all_reduce(holder, op=dist.ReduceOp.MAX, group=group)
        peak_memory_bytes = int(holder.item())
    record = finish_measurement(
        job=job,
        windows=windows,
        injection_wait_seconds=injection_wait_seconds,
        executor_recovery_seconds=executor_recovery_seconds,
        low_fidelity_throughput=low_fidelity_throughput,
        topology=PhysicalTopology.from_args(args),
        peak_memory_bytes=peak_memory_bytes,
    )
    if dist.is_initialized() and dist.get_rank() != 0:
        return
    write_record(job.output_path, record)
    print(
        json.dumps(
            {
                "event": "recovery_calibration_record",
                "item": job.item.label,
                "outcome": record.outcome.value,
                "measured_throughput": record.measured_throughput,
                "injection_wait_seconds": record.injection_wait_seconds,
                "executor_recovery_seconds": record.executor_recovery_seconds,
                "progress_samples": record.progress_samples,
                "peak_memory_bytes": record.peak_memory_bytes,
                "output": job.output_path,
            },
            sort_keys=True,
        ),
        flush=True,
    )


def _write_calibration_failure(*, job, error, args) -> None:
    """Record an OOM reached while running the item's transition.

    The OOM surfaces in the recovery execution or the target layout's
    training steps — never in the record finalization — and on a
    heterogeneous layout it may strike ANY rank, not just the writer of the
    primary record. Every rank therefore records its own verdict in a
    rank-suffixed file next to the record path; the driver aggregates them,
    so no verdict depends on a collective across a possibly-faulted group.
    The record keys the item's target identity, which is what makes the
    verdict filter the candidate at compile time.
    """

    from pathlib import Path

    from hcu_megatron.features_manager.nonuniform.nonuniform_calibration_job import (
        build_failure_record,
        measurement_key,
        write_record,
    )

    from megatron.core.recovery_decision.measurement import MeasurementOutcome
    from megatron.core.recovery_decision.physical_topology import PhysicalTopology

    template_id, placement = measurement_key(job.item.target, PhysicalTopology.from_args(args))
    record = build_failure_record(
        item_label=job.item.label,
        outcome=MeasurementOutcome.INFEASIBLE,
        detail=f"OOM on the target layout: {error}",
        template_id=template_id,
        placement=placement,
        run_fingerprint=job.fingerprint,
    )
    output = Path(job.output_path)
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    failure_path = output.with_name(f"{output.stem}.rank-{rank}.json")
    write_record(failure_path, record)
    print(
        json.dumps(
            {
                "event": "recovery_calibration_record",
                "item": job.item.label,
                "outcome": record.outcome.value,
                "rank": rank,
                "detail": record.detail,
                "output": str(failure_path),
            },
            sort_keys=True,
        ),
        flush=True,
    )


def _calibration_baseline(artifacts, job) -> float:
    """The item's analytical score in the startup compile.

    The startup compile of a calibration job is the table-free analytical
    compile, so its artifacts ARE the item's preliminary scores. The
    manifest names either the identity's certified argmax (scored once at
    certification) or its RETIRE alternative (present as a record entry);
    both are looked up by the full structural key — the
    ``(template_id, is_retire)`` identity the manifest carries — never by
    name fragments. Returns 0.0 only where the artifacts hold no
    realizations (off the compile rank, or a precompile-store hit).
    """

    from megatron.core.recovery_decision.portfolio import structural_key

    for realization in artifacts.realizations:
        if (realization.source, realization.delta) != job.identity:
            continue
        if structural_key(realization.argmax.skeleton) == job.item.candidate_name:
            return realization.argmax.q_post
        for entry in realization.entries:
            if structural_key(entry.realized) == job.item.candidate_name:
                return entry.static.q_low
    return 0.0


def _calibration_job_baseline(artifacts, job, runtime) -> float:
    """Derive the item's analytical baseline once and share it with every rank.

    The compile artifacts exist only on the rank that ran the recompile, and
    the injected fault may remove any rank before the record is written, so
    the baseline is derived on the compile rank and broadcast over the active
    group BEFORE training starts. A non-positive value after the broadcast
    means the startup compile could not price the item (a precompile-store
    hit carries no realizations) — a calibration job cannot price its record
    against a zero analytical value, so this fails by name instead of
    silently writing a residual against zero.
    """

    baseline = _calibration_baseline(artifacts, job)
    group = getattr(getattr(runtime, "process_groups", None), "active", None)
    if torch.distributed.is_initialized() and group is not None:
        holder = [baseline]
        torch.distributed.broadcast_object_list(
            holder,
            group=group,
            group_src=0,
            device=(
                torch.device("cuda", torch.cuda.current_device())
                if torch.cuda.is_available()
                else None
            ),
        )
        baseline = holder[0]
    if baseline <= 0.0:
        raise RuntimeError(
            f"the startup compile derived no analytical baseline for calibration item "
            f"{job.item.label!r}; a calibration job must run on the plain analytical "
            "compile (check that --recovery-precompile-store is not set for calibration "
            "runs)"
        )
    return baseline


def _validate_calibration_job(args, job, runtime) -> None:
    """Fail fast when the launched job does not match this training invocation.

    The driver's JSON config and the ``--launcher`` command are independent
    inputs, so the job spec alone proves nothing about the run that is about
    to execute it: the run's own fingerprint must equal the one the job was
    generated under, the live source layout must be the item's identity, and
    the injected fault event must be exactly the item's transition.
    """

    from hcu_megatron.features_manager.nonuniform.nonuniform_recovery_engine import (
        executor_fingerprint,
    )

    from megatron.core.recovery_decision.calibration import RunFingerprint
    from megatron.core.recovery_decision.physical_topology import PhysicalTopology

    actual = RunFingerprint.from_args(
        args,
        PhysicalTopology.from_args(args),
        executor_version=executor_fingerprint(),
    )
    if actual != job.fingerprint:
        raise ValueError(
            f"recovery calibration job {args.recovery_calibration_job!r} was generated for "
            "a different run configuration:\n"
            f"  job: {job.fingerprint.to_document()}\n"
            f"  this run: {actual.to_document()}\n"
            "Regenerate the manifest for this configuration."
        )
    layout = runtime.topology.layout
    if layout != job.item.source:
        raise ValueError(
            f"recovery calibration job {args.recovery_calibration_job!r} pins item "
            f"{job.item.label!r} on a different source layout; the live layout cannot "
            "execute the pinned transition"
        )
    events = tuple(getattr(args.nonuniform_parallel_prototype_elastic, "faults", ()) or ())
    matches = len(events) == 1 and (
        frozenset(events[0].kill_ranks) == job.item.failed_ranks
        and int(events[0].iteration) == job.fault_iteration
    )
    if not matches:
        raise ValueError(
            f"recovery calibration job {args.recovery_calibration_job!r} pins item "
            f"{job.item.label!r} (fault={sorted(job.item.failed_ranks)} at iteration "
            f"{job.fault_iteration}), but the scheduled fault injection does not inject "
            "exactly that event"
        )
    # Window purity: the measurement spans the iterations right after the
    # fault, one window per repeat (warmup discards + the opener + the
    # measured steps). A skipped iteration inside the span credits untrained
    # samples into the window (a throughput spike); an evaluation inside it
    # deflates it. Both are launcher configuration, so they fail by name
    # here rather than corrupting the record.
    span_last = job.fault_iteration + job.repeats * (
        job.warmup_steps + 1 + job.measure_steps
    )
    train_iters = int(getattr(args, "train_iters", 0) or 0)
    if train_iters < span_last:
        # A run that ends before the span ends exits with no record at all;
        # the driver would only report the item missing after the fact.
        raise ValueError(
            f"recovery calibration job {args.recovery_calibration_job!r} cannot complete "
            f"its measurement windows (fault_iteration={job.fault_iteration}, span ends "
            f"at {span_last}) because --train-iters is {train_iters}; raise --train-iters "
            "beyond the span or the job exits without a record"
        )
    span = range(job.fault_iteration + 1, span_last + 1)
    skipped = [it for it in (getattr(args, "iterations_to_skip", ()) or ()) if it in span]
    if skipped:
        raise ValueError(
            f"recovery calibration job {args.recovery_calibration_job!r} cannot measure "
            f"with skipped iterations inside the window (fault_iteration={job.fault_iteration}, "
            f"span ends at {span_last}): skipped={sorted(skipped)}. Remove them from "
            "--iterations-to-skip for calibration runs."
        )
    eval_interval = int(getattr(args, "eval_interval", 0) or 0)
    if eval_interval > 0:
        evaluated = [it for it in span if it % eval_interval == 0]
        if evaluated:
            raise ValueError(
                f"recovery calibration job {args.recovery_calibration_job!r} cannot measure "
                f"with evaluations inside the window (fault_iteration={job.fault_iteration}, "
                f"span ends at {span_last}): eval iterations={evaluated}. Raise "
                "--eval-interval beyond the span or disable it for calibration runs."
            )


def _maybe_setup_nonuniform_parallel_prototype_fault_injection(
    event: NonuniformParallelPrototypeFaultEvent,
) -> None:
    if not event.inject_fault:
        return
    rank = (
        get_nonuniform_parallel_logical_rank()
        if torch.distributed.is_initialized()
        else int(os.getenv("RANK", "0"))
    )
    if rank in event.kill_ranks:
        if event.fault_type.lower() != "crash":
            raise ValueError(
                "nonuniform parallel prototype fault injection only supports fault_type='crash' "
                f"when directly killing ranks, got {event.fault_type!r}"
            )
        if event.fault_delay_seconds > 0:
            time.sleep(event.fault_delay_seconds)
        print(
            "nonuniform parallel prototype fault injection exiting rank "
            f"{rank} at iteration {event.iteration}",
            flush=True,
        )
        _terminate_nonuniform_parallel_prototype_rank()
        return

    survivor_delay_seconds = event.fault_delay_seconds + event.post_fault_delay_seconds
    if survivor_delay_seconds > 0:
        time.sleep(survivor_delay_seconds)


def _terminate_nonuniform_parallel_prototype_rank() -> None:
    sys.stdout.flush()
    sys.stderr.flush()
    # Stock torchrun tears down the worker group on nonzero rank exits; this keeps
    # scheduled nonuniform parallel fault events as process removal rather than job failure.
    os._exit(0)


class NonuniformParallelRecoveryResult(NamedTuple):
    """Training-loop state produced by one nonuniform parallel recovery transition."""

    model: Any
    optimizer: Any
    opt_param_scheduler: Any
    config: Any
    pg_collection: Any
    p2p_communicator: Any
    forward_backward_func: Any
    model_pg_collection: Any
    recovery_step_state: RecoveryStepState | None
    rank_active: bool


def _run_nonuniform_parallel_prototype_elastic_recovery(
    *,
    args,
    fault_event: NonuniformParallelPrototypeFaultEvent,
    iteration: int,
    model,
    optimizer,
    opt_param_scheduler,
    config,
    pg_collection,
    cfg_container,
    model_type,
    model_provider,
    checkpointing_context,
):
    old_runtime = get_active_nonuniform_parallel_runtime()
    if old_runtime is None:
        raise RuntimeError(
            "--nonuniform-parallel-prototype-elastic-config requires an active nonuniform parallel runtime"
        )
    if optimizer is None:
        raise RuntimeError(
            "--nonuniform-parallel-prototype-elastic-config requires a live optimizer"
        )
    if opt_param_scheduler is None:
        raise RuntimeError(
            "--nonuniform-parallel-prototype-elastic-config requires a live optimizer scheduler"
        )
    source_optimizer = optimizer

    source_layout = old_runtime.topology.layout
    decision = decide_recovery(source_layout, fault_event.kill_ranks)
    # Stable machine-readable output: functional-test AFTER_SCRIPT scripts grep this
    # exact JSON. Do not reformat, localize, or downgrade to logging — that breaks e2e.
    print(
        json.dumps(
            {
                "event": "recovery_decision",
                "action": decision.action.value,
                "active_ranks": decision.target_layout.active_ranks,
                "failed_ranks": tuple(sorted(decision.failed_ranks)),
                "reason": decision.reason,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    recovery_timings_ns: dict[str, int] = {}
    source_stage_rank = getattr(getattr(old_runtime, "metadata", None), "stage_rank", None)
    if source_stage_rank is None:
        source_stage_rank = source_layout.stage_rank(args.rank)
    source_replica_id = source_stage_rank.replica_id
    _log_nonuniform_parallel_recovery_event(
        "fault_detected",
        iteration=iteration,
        epoch=old_runtime.membership_epoch.epoch_id + 1,
        replica=source_replica_id,
        role="survivor",
        action=decision.action,
        timings_ns=recovery_timings_ns,
    )
    repaired_layout = decision.target_layout
    if repaired_layout.total_num_microbatches != source_layout.total_num_microbatches:
        raise RuntimeError("recovery must preserve the global training batch size")
    repaired_layout.validate_stage_local_model_dims(**stage_local_model_dims(args))
    target_topology = repaired_layout.build_topology(
        untied_embeddings=getattr(args, "untie_embeddings_and_output_weights", False)
    )
    target_epoch_id = old_runtime.membership_epoch.epoch_id + 1
    survivor_world_ranks = tuple(sorted(repaired_layout.active_ranks))
    reinitialize_nonuniform_distributed_world(
        survivor_world_ranks,
        rendezvous_id=f"epoch-{target_epoch_id}-iteration-{iteration}",
        logical_rank=args.rank,
    )
    rank_active_after_recovery = args.rank in repaired_layout.active_ranks
    model_pg_collection = get_attr_wrapped_model(model[0], "pg_collection")
    if not rank_active_after_recovery:
        print_rank_0(
            "nonuniform parallel prototype elastic recovery complete at iteration "
            f"{iteration}: rank {args.rank} is no longer active"
        )
        return NonuniformParallelRecoveryResult(
            model=model,
            optimizer=optimizer,
            opt_param_scheduler=opt_param_scheduler,
            config=config,
            pg_collection=pg_collection,
            p2p_communicator=None,
            forward_backward_func=None,
            model_pg_collection=model_pg_collection,
            recovery_step_state=None,
            rank_active=False,
        )

    reconfigure_nonuniform_parallel_process_groups(
        old_runtime.topology, target_topology, force_recreate=True
    )
    recovery_group = get_or_create_nonuniform_parallel_group(
        tuple(repaired_layout.active_ranks),
        namespace=_ACTIVE_PROCESS_GROUP_NAMESPACE,
    )
    rebuild_set: frozenset[int] = frozenset()
    recovery_microbatch_plans = None
    if decision.action is RecoveryAction.RECONFIGURE:
        rebuild_set = rebuild_target_replica_ids(decision.source_layout, decision.target_layout)
        if rebuild_set:
            recovery_microbatch_plans = build_recovery_microbatch_plans(
                decision, args.micro_batch_size
            )

    target_runtime = NonuniformParallelRuntime.from_topology(
        target_topology,
        rank=args.rank,
        active_group=recovery_group,
        exchange_window_cap_bytes=getattr(
            args, "nonuniform_parallel_exchange_window_cap_mb", None
        ),
        exchange_ring_depth=getattr(args, "nonuniform_parallel_exchange_ring_depth", None),
    )
    target_epoch = MembershipEpoch(
        epoch_id=target_epoch_id, step=iteration, active_ranks=repaired_layout.active_ranks
    )
    target_runtime.set_membership_epoch(target_epoch)
    target_runtime.configure_parallel_state_overrides(repaired_layout.dp_size)
    set_active_nonuniform_parallel_runtime(target_runtime)

    if decision.action is RecoveryAction.RETIRE_REPLICA:
        rebuilt_model = model
        report = None
        transfer_handle = None
        _rebind_nonuniform_parallel_optimizer_process_groups(optimizer, target_runtime)
    elif not rebuild_set:
        # Legal no-migration RECONFIGURE: every survivor kept its ownership
        # (the comparison is replica-id agnostic), so no state transfers, no
        # rank rebuilds, and every rank trains this step normally.
        rebuilt_model = model
        report = None
        transfer_handle = None
        _rebind_nonuniform_parallel_optimizer_process_groups(optimizer, target_runtime)
    else:
        rebuild_local_state = target_runtime.metadata.stage_rank.replica_id in rebuild_set
        _refresh_nonuniform_parallel_args_after_recovery(args, target_runtime)
        _refresh_nonuniform_parallel_model_config_after_recovery(cfg_container, target_runtime)
        transfer_handle = prepare_recovery_transfer(
            decision,
            model,
            source_optimizer,
            epoch=target_epoch.epoch_id,
            step=target_epoch.step,
            recovery_group=recovery_group,
            source_runtime=old_runtime,
            target_runtime=target_runtime,
            rank=args.rank,
            allocate_local_targets=rebuild_local_state,
            previous_iteration_skipped=iteration in getattr(args, "iterations_to_skip", ()),
        )
        launch_async_segments(transfer_handle, {DONOR})
        _log_nonuniform_parallel_recovery_event(
            "donor_enqueued",
            iteration=iteration,
            epoch=target_epoch.epoch_id,
            replica=target_runtime.metadata.stage_rank.replica_id,
            role="damaged" if rebuild_local_state else "healthy",
            action=decision.action,
            timings_ns=recovery_timings_ns,
        )
        if rebuild_local_state:
            launch_async_segments(transfer_handle, {SELF, INTRA_REPLICA})
            from megatron.core.tensor_parallel.random import (
                _get_all_rng_states,
                _set_all_rng_states,
            )

            rng_states = _get_all_rng_states()
            scheduler_state = opt_param_scheduler.state_dict()
            saved_load, saved_pretrained = args.load, args.pretrained_checkpoint
            saved_iteration = args.iteration
            saved_flops = args.num_floating_point_operations_so_far
            try:
                try:
                    args.load = None
                    args.pretrained_checkpoint = None
                    rebuilt_model, optimizer, opt_param_scheduler = setup_model_and_optimizer(
                        model_type,
                        model_provider_func=model_provider,
                        checkpointing_context=checkpointing_context,
                        cfg_container=cfg_container,
                        pg_collection=target_runtime.pg_collection,
                        initialize_nonuniform_parallel_runtime=False,
                        # Only the damaged replica rebuilds here, and its ranks
                        # are exactly the repaired model-parallel group. The
                        # optimizer's param-group alignment all-gather runs on
                        # that group instead of the default world group, which
                        # the failed rank has left (soft_v0.2 uses the same
                        # kwarg at its recovery rebuild site).
                        optimizer_param_group_sync_group=target_runtime.process_groups.mp,
                    )
                finally:
                    transfer_handle.wait()
            finally:
                _set_all_rng_states(*rng_states)
                args.load, args.pretrained_checkpoint = saved_load, saved_pretrained
                args.iteration = saved_iteration
                args.num_floating_point_operations_so_far = saved_flops
            rebuilt_model, report = land_recovered_model_optimizer(
                transfer_handle, rebuilt_model, optimizer, target_runtime=target_runtime
            )
            opt_param_scheduler.load_state_dict(scheduler_state)
            _log_nonuniform_parallel_recovery_event(
                "damaged_state_ready",
                iteration=iteration,
                epoch=target_epoch.epoch_id,
                replica=tuple(sorted(rebuild_set)),
                role="damaged",
                action=decision.action,
                timings_ns=recovery_timings_ns,
            )
        else:
            rebuilt_model = model
            report = transfer_handle.report
            _rebind_nonuniform_parallel_optimizer_process_groups(optimizer, target_runtime)

    # With no unchanged replica, migration is synchronous on every survivor.
    # All replicas must now train the SAME unconsumed window normally. An
    # all-zero Adam step would still update momentum/weights and lose a batch.
    overlap_recovery = bool(recovery_microbatch_plans)
    model[:] = rebuilt_model
    _refresh_nonuniform_parallel_args_after_recovery(args, target_runtime)
    _refresh_nonuniform_parallel_model_config_after_recovery(cfg_container, target_runtime)
    _rebind_nonuniform_parallel_model_process_groups(model, target_runtime)
    config = get_model_config(model[0])
    config.grad_scale_func = optimizer.scale_loss
    config.timers = get_timers()
    config.finalize_model_grads_func = target_runtime.finalize_model_grads
    target_runtime.rebuild_grad_sync_plan_after_recovery(
        model, defer_sequence_hash=overlap_recovery
    )
    _refresh_train_step_model_hooks(args, config, model)
    pg_collection = target_runtime.pg_collection
    model_pg_collection = target_runtime.pg_collection
    p2p_communicator = target_runtime.build_p2p_communicator(
        config,
        boundary_logical_shape=nonuniform_parallel_boundary_logical_shape(args, config),
    )
    forward_backward_func = _rebuild_forward_backward_func_after_nonuniform_parallel_recovery(
        args, pg_collection
    )
    if not overlap_recovery:
        # No donor transfer remains in flight, including full-world rebuilds
        # and ownership-preserving RECONFIGURE. Never retain destroyed groups.
        _nonuniform_parallel_recovery_barrier(tuple(repaired_layout.active_ranks), recovery_group)
        get_rerun_state_machine().set_reduction_group(recovery_group)
        get_timers().set_barrier_group(recovery_group)
    if decision.action is RecoveryAction.RETIRE_REPLICA:
        print_rank_0(
            f"nonuniform parallel prototype retired replicas at iteration {iteration}: {decision.reason}"
        )
    elif not rebuild_set:
        print_rank_0(
            "nonuniform parallel prototype elastic recovery complete at iteration "
            f"{iteration}: no state migration required ({decision.reason})"
        )
    else:
        print_rank_0(
            "nonuniform parallel prototype elastic recovery complete at iteration "
            f"{iteration}: bytes_moved={report.bytes_moved}, chunks_moved={report.chunks_moved}, "
            f"rebuilt_params={report.rebuilt_params}, rebuilt_buckets={report.rebuilt_buckets}, "
            f"rebuilt_optimizer_states={report.rebuilt_optimizer_states}"
        )

    normal_microbatch_plan = repaired_layout.microbatch_plan(
        target_runtime.metadata.stage_rank.replica_id, args.micro_batch_size
    )
    if not overlap_recovery:
        # Once all transfers complete, every replica contributes real gradients.
        recovery_step_state = RecoveryStepState(
            iteration=iteration,
            membership_epoch=target_epoch,
            role=RecoveryStepRole.NORMAL,
            rebuild_target_replica_ids=frozenset(),
            normal_microbatch_plan=normal_microbatch_plan,
            recovery_microbatch_plan=None,
            timings_ns=recovery_timings_ns,
        )
    else:
        assert recovery_microbatch_plans is not None
        assert report is not None
        local_replica_id = target_runtime.metadata.stage_rank.replica_id
        if local_replica_id in rebuild_set:
            recovery_step_state = RecoveryStepState(
                iteration=iteration,
                membership_epoch=target_epoch,
                role=RecoveryStepRole.ZERO_GRADIENT_PARTICIPANT,
                rebuild_target_replica_ids=rebuild_set,
                normal_microbatch_plan=normal_microbatch_plan,
                recovery_microbatch_plan=None,
                timings_ns=recovery_timings_ns,
            )
        else:
            recovery_step_state = RecoveryStepState(
                iteration=iteration,
                membership_epoch=target_epoch,
                role=RecoveryStepRole.HEALTHY_CONTRIBUTOR,
                rebuild_target_replica_ids=rebuild_set,
                normal_microbatch_plan=normal_microbatch_plan,
                recovery_microbatch_plan=recovery_microbatch_plans[local_replica_id],
                pending_transfer=transfer_handle,
                timings_ns=recovery_timings_ns,
            )
    return NonuniformParallelRecoveryResult(
        model=model,
        optimizer=optimizer,
        opt_param_scheduler=opt_param_scheduler,
        config=config,
        pg_collection=pg_collection,
        p2p_communicator=p2p_communicator,
        forward_backward_func=forward_backward_func,
        model_pg_collection=model_pg_collection,
        recovery_step_state=recovery_step_state,
        rank_active=True,
    )


def _materialized_recovery_dataset(source_train_data_iterator):
    """Return the already-built dataset, including from a sampler-only iterator."""

    if isinstance(source_train_data_iterator, list):
        return [_materialized_recovery_dataset(iterator) for iterator in source_train_data_iterator]
    if source_train_data_iterator is None:
        return None
    source_dataloader = getattr(source_train_data_iterator, "_megatron_source_dataloader", None)
    return getattr(source_dataloader, "dataset", None)


def _aligned_recovery_consumed(args, plan: ReplicaMicrobatchPlan) -> int:
    """Require the exact next global sample window; never replay consumed data."""

    window = args.global_batch_size
    consumed = args.consumed_train_samples
    if window != plan.global_num_samples or consumed % window:
        raise RuntimeError(
            f"recovery sample cursor {consumed} is not aligned to preserved batch size {window}"
        )
    return consumed


def _build_recovery_iterator_from_dataset(*, args, dataset):
    """Build only the recovery sampler, loader, and iterator for one dataset."""

    if isinstance(dataset, list):
        return [_build_recovery_iterator_from_dataset(args=args, dataset=item) for item in dataset]
    if dataset is None:
        return None
    batch_sampler = build_nonuniform_pretraining_batch_sampler(
        dataset,
        _aligned_recovery_consumed(args, args.nonuniform_parallel_microbatch_plan),
        microbatch_plan=args.nonuniform_parallel_microbatch_plan,
        dataloader_type=args.dataloader_type,
        data_sharding=args.data_sharding,
        global_batch_size=args.global_batch_size,
    )
    dataloader = build_pretraining_data_loader(
        dataset, args.consumed_train_samples, batch_sampler=batch_sampler
    )
    return build_rerun_data_iterator(args.dataloader_type, dataloader)


def _activate_nonuniform_parallel_recovery_step_data_path(
    *,
    args,
    config,
    recovery_step_state: RecoveryStepState,
    train_valid_test_dataset_provider,
    recovery_train_dataset,
):
    """Activate the role-specific calculator and iterator before the loop caches it."""

    if recovery_step_state.role is RecoveryStepRole.HEALTHY_CONTRIBUTOR:
        assert recovery_step_state.recovery_microbatch_plan is not None
        _set_nonuniform_parallel_microbatch_plan(args, recovery_step_state.recovery_microbatch_plan)
    else:
        _set_nonuniform_parallel_microbatch_plan(args, recovery_step_state.normal_microbatch_plan)
    if recovery_step_state.role is RecoveryStepRole.ZERO_GRADIENT_PARTICIPANT:
        return None
    # The initial elastic entry materializes the dataset on every rank. Reuse
    # that exact index stream even when a rank becomes a new pipeline boundary.
    return _build_recovery_iterator_from_dataset(args=args, dataset=recovery_train_dataset)


def _restore_nonuniform_parallel_data_path_after_recovery_step(
    *, args, recovery_step_state: RecoveryStepState, recovery_train_dataset
):
    """Restore the permanent plan and iterator from the updated consumed offset."""

    _set_nonuniform_parallel_microbatch_plan(args, recovery_step_state.normal_microbatch_plan)
    return _build_recovery_iterator_from_dataset(args=args, dataset=recovery_train_dataset)


def train(
    forward_step_func,
    model,
    optimizer,
    opt_param_scheduler,
    train_data_iterator,
    valid_data_iterator,
    process_non_loss_data_func,
    config,
    checkpointing_context,
    non_loss_data_func,
    inference_model=None,
    p2p_communicator: Optional[P2PCommunicator] = None,
    pg_collection: Optional[ProcessGroupCollection | MultiModuleProcessGroupCollection] = None,
    train_valid_test_dataset_provider=None,
    cfg_container: PretrainConfigContainer | None = None,
    model_type: ModelType | None = None,
    model_provider=None,
):
    """Training function: run train_step desired number of times, run validation, checkpoint.

    p2p_communicator: optional communicator forwarded to the schedule for cross-grid P2P; None
        preserves the default behavior.
    pg_collection: optional carrier forwarded to the schedule for the cross-grid case; None
        preserves the default behavior.
    """
    args = get_args()
    timers = get_timers()
    fault_injector_kwargs = {}
    for f in dataclasses.fields(FaultInjectorConfig):
        if hasattr(args, f.name):
            fault_injector_kwargs[f.name] = getattr(args, f.name)
    fault_injector_config = FaultInjectorConfig(**fault_injector_kwargs)

    _maybe_raise_workload_exception = None
    if (
        fault_injector_config.fault_injector_ranks is not None
        or fault_injector_config.fault_injector_num_ranks is not None
    ):
        from megatron.core.fault_injector import (
            maybe_raise_workload_exception as _maybe_raise_workload_exception,
        )
        from megatron.core.fault_injector import (
            setup_fault_injection,
            should_setup_fault_injection_at_iteration,
            should_setup_fault_injection_at_start,
        )

        if should_setup_fault_injection_at_start(fault_injector_config):
            setup_fault_injection(fault_injector_config)

    if args.perform_rl_step:
        assert has_rl_utils, "RL cannot run without the megatron.rl package"

    # Additional variable initialization for RL training
    if args.perform_rl_step:
        if args.skip_train:
            # In inference-only mode, use current weights as reference.
            print_rank_0("> RL inference-only: using current weights as reference.")
            ref_state_dict = {
                k: (v.cpu() if v is not None else v) for k, v in model[0].state_dict().items()
            }
        else:
            print_rank_0("> Loading pretrained checkpoint for reference weights in RL training...")
            load, finetune, no_load_optim = args.load, args.finetune, args.no_load_optim
            args.no_load_optim = True

            # Load pretrained checkpoint
            args.load = None
            args.finetune = True
            load_checkpoint(
                model,
                None,  # Don't load optimizer state
                None,  # Don't load scheduler state
                checkpointing_context=checkpointing_context,
                skip_load_to_model_and_opt=HAVE_FSDP2
                and getattr(args, "use_torch_fsdp2", False)
                and args.ckpt_format == "torch_dist",
            )
            ref_state_dict = {
                k: (v.cpu() if v is not None else v) for k, v in model[0].state_dict().items()
            }

            # Reload RL training checkpoint weights
            args.load = load
            args.finetune = finetune
            print_rank_0("> Reloading RL training checkpoint...")
            load_checkpoint(
                model,
                None,
                None,
                checkpointing_context=checkpointing_context,
                skip_load_to_model_and_opt=HAVE_FSDP2
                and getattr(args, "use_torch_fsdp2", False)
                and args.ckpt_format == "torch_dist",
            )

            args.no_load_optim = no_load_optim

    lang_pgc = (
        pg_collection.get_language_model_collection()
        if isinstance(pg_collection, MultiModuleProcessGroupCollection)
        and pg_collection.has_language_model()
        else None
    )

    def _dp_world_size():
        if lang_pgc is not None:
            return lang_pgc.dp.size()
        if mpu.model_parallel_is_initialized():
            return mpu.get_data_parallel_world_size()
        # args.data_parallel_size equals the language (llm) dp on all ranks (entry validate_args).
        return args.data_parallel_size

    # IMPORTANT FIX: For RL training, reinitialize the microbatch calculator with the correct configuration
    if args.perform_rl_step:
        print_rank_0("> Reinitializing microbatch calculator for GRPO training...")
        from megatron.core.num_microbatches_calculator import (
            destroy_num_microbatches_calculator,
            init_num_microbatches_calculator,
        )

        # First destroy the existing calculator
        destroy_num_microbatches_calculator()
        # Then initialize with the correct perform_rl_step=True context
        init_num_microbatches_calculator(
            rank=args.rank,
            global_batch_size=args.global_batch_size,
            micro_batch_size=args.micro_batch_size,
            data_parallel_size=_dp_world_size(),
            decrease_batch_size_if_needed=args.decrease_batch_size_if_needed,
            step_batch_size_schedule=args.step_batch_size_schedule,
            seq_length=args.seq_length,
            nonuniform_microbatch_plan=getattr(args, 'nonuniform_parallel_microbatch_plan', None),
        )
        print_rank_0(f"> GRPO training: num_microbatches set to {get_num_microbatches()}")

    energy_monitor = get_energy_monitor()
    one_logger = get_one_logger()

    if args.hybrid_context_parallel:
        train_data_iterator = iter(HybridCPDataLoaderWrapper(train_data_iterator, config))

    if args.run_workload_inspector_server:
        try:
            import threading

            from workload_inspector.utils.webserver import run_server

            threading.Thread(
                target=run_server, daemon=True, args=(torch.distributed.get_rank(),)
            ).start()
        except ModuleNotFoundError:
            print_rank_0("workload inspector module not found.")

    # Write args to tensorboard
    write_args_to_tensorboard()

    # Turn on training mode which enables dropout.
    for model_module in model:
        model_module.train()

    model_pg_collection = get_attr_wrapped_model(model[0], "pg_collection")

    # Tracking loss.
    total_loss_dict = {}

    # Iterations.
    iteration = args.iteration
    # Make sure rerun_state_machine has the right iteration loaded from checkpoint.
    rerun_state_machine = get_rerun_state_machine()
    if rerun_state_machine.current_iteration != iteration:
        print_rank_0(
            f"Overwriting rerun_state_machine.current_iteration from "
            f"{rerun_state_machine.current_iteration} to {iteration}..."
        )
        rerun_state_machine.current_iteration = iteration

    # Track E2E metrics at the start of training.
    one_logger_utils.on_train_start(
        iteration=iteration,
        consumed_train_samples=args.consumed_train_samples,
        train_samples=args.train_samples,
        seq_length=args.seq_length,
        train_iters=args.train_iters,
        save=args.save,
        async_save=args.async_save,
        log_throughput=args.log_throughput,
        num_floating_point_operations_so_far=args.num_floating_point_operations_so_far,
    )

    num_floating_point_operations_so_far = args.num_floating_point_operations_so_far

    # Setup some training config params.
    config.grad_scale_func = optimizer.scale_loss if optimizer is not None else None
    config.timers = timers
    _assert_align_grad_reduce_locked_off(args)
    if isinstance(model[0], (megatron_FSDP, DDP)) and args.overlap_grad_reduce:
        assert config.no_sync_func is None, (
            'When overlap_grad_reduce is True, config.no_sync_func must be None; '
            'a custom no_sync_func is not supported when overlapping grad-reduce'
        )
        config.no_sync_func = [model_chunk.no_sync for model_chunk in model]
        if len(model) == 1:
            config.no_sync_func = config.no_sync_func[0]
        if args.align_grad_reduce:
            config.grad_sync_func = [model_chunk.start_grad_sync for model_chunk in model]
            if len(model) == 1:
                config.grad_sync_func = config.grad_sync_func[0]
    if args.overlap_param_gather and args.align_param_gather:
        config.param_sync_func = [model_chunk.start_param_sync for model_chunk in model]
        if len(model) == 1:
            config.param_sync_func = config.param_sync_func[0]
    # Preserve a builder-installed finalize hook; only default it when unset.
    if config.finalize_model_grads_func is None:
        config.finalize_model_grads_func = finalize_model_grads

    if args.log_energy:
        energy_monitor.setup()
        energy_monitor.resume()

    timers('interval-time', log_level=0).start(barrier=True)
    print_datetime('before the start of training step')

    # GPU sniff test at start of training.
    if args.gpu_sniff_test_interval is not None:
        _run_gpu_sniff_test('before training')

    # Initialize router trace if requested.  The tracer attaches forward hooks
    # to all TopKRouter modules and writes one JSONL record per (iteration,
    # layer).  advance_step() is called at the end of each train_step().
    if getattr(args, 'moe_routing_trace_path', None):
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        max_steps = getattr(args, 'moe_routing_trace_max_training_iters', None) or args.train_iters
        init_moe_router_tracer(
            output_dir=args.moe_routing_trace_path,
            max_steps=max_steps,
            rank=rank,
            training_mode=True,
            capture_hidden_states=getattr(args, 'moe_routing_trace_capture_hidden_states', False),
            capture_logits=getattr(args, 'moe_routing_trace_capture_logits', False),
            dump_router_weights=getattr(args, 'moe_routing_trace_dump_weights', False),
        )
        get_moe_router_tracer().register_hooks(model)

    report_memory_flag = True
    pre_hook_enabled = False
    should_exit = False
    exit_code = 0
    is_first_iteration = True

    if args.manual_gc:
        # Disable the default garbage collector and perform the collection manually.
        # This is to align the timing of garbage collection across ranks.
        assert (
            args.manual_gc_interval >= 0
        ), 'Manual garbage collection interval should be larger than or equal to 0'
        gc.disable()
        gc.collect()

    # Singleton initialization of straggler detector.
    if args.log_straggler:
        global stimer
        world = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
        mmcnt = args.straggler_minmax_count
        stimer.configure(
            world,
            rank,
            mmcnt=mmcnt,
            enabled=not args.disable_straggler_on_startup,
            port=args.straggler_ctrlr_port,
        )
    num_floating_point_operations_since_last_log_event = 0.0

    num_microbatches = get_num_microbatches()
    eval_duration = 0.0
    eval_iterations = 0
    # Wrap forward_backward_func for Full iteration CUDA graph
    forward_backward_func = get_forward_backward_func(schedule_pg_collection=pg_collection)
    if args.cuda_graph_impl == "full_iteration":
        forward_backward_func = FullCudaGraphWrapper(
            forward_backward_func,
            cuda_graph_warmup_steps=args.cuda_graph_warmup_steps,
            use_single_mempool=config.cuda_graph_use_single_mempool,
        )
    # Wrap forward_backward_func for overflow handling with moe_expert_rank_capacity_factor
    if args.moe_expert_rank_capacity_factor is not None:
        copy_main_params = args.reuse_grad_buf_for_mxfp8_param_ag and args.overlap_param_gather
        forward_backward_func = PagedStashRunner(
            config, copy_main_params, model, optimizer, forward_backward_func
        )
    if args.optimizer_cuda_graph:
        optimizer.step = OptimizerCudaGraphWrapper(
            optimizer.step,
            cuda_graph_warmup_steps=args.cuda_graph_warmup_steps,
            use_single_mempool=config.cuda_graph_use_single_mempool,
        )
    nonuniform_parallel_prototype_events = ()
    nonuniform_parallel_prototype_event_index = 0
    recovery_step_state = None
    recovery_train_dataset = None
    calibration_sampler = None
    calibration_finished = False
    calibration_job = None
    calibration_baseline = 0.0
    calibration_windows: list = []
    calibration_injection_wait_seconds = 0.0
    calibration_executor_recovery_seconds = 0.0
    if getattr(args, "nonuniform_parallel_prototype_elastic", None) is not None:
        if args.cuda_graph_impl != "none" or args.optimizer_cuda_graph:
            raise RuntimeError(
                "--nonuniform-parallel-prototype-elastic-config does not support CUDA graph training"
            )
        # Destroy-and-rebuild single path (DCU port decision). The engine is
        # selected explicitly: "stub" (default) installs the YAML-driven
        # deterministic directives, "planner" runs the exact offline compile
        # and installs its decision table. Both replay the whole fault chain
        # against the source layout here, so an unrecoverable or
        # out-of-coverage schedule fails at startup instead of mid-flight.
        nonuniform_parallel_prototype_events = args.nonuniform_parallel_prototype_elastic.faults
        recovery_train_dataset = _materialized_recovery_dataset(train_data_iterator)
        recovery_runtime = get_active_nonuniform_parallel_runtime()
        if recovery_runtime is None:
            raise RuntimeError(
                "--nonuniform-parallel-prototype-elastic-config requires the nonuniform "
                "parallel runtime, which only pretrain_gpt_nu.py initializes (via "
                "initialize_nonuniform_distributed); launch from an entry point that "
                "bootstraps it"
            )
        from hcu_megatron.features_manager.nonuniform.nonuniform_recovery_engine import (
            install_recovery_engine,
        )

        # The calibration harness runs one manifest item per job with a PINNED
        # decision, so the measurement prices the item itself rather than the
        # chain's current winner. Test-only entry: production never sets it.
        calibration_job = None
        forced_decision = None
        if getattr(args, "recovery_calibration_job", None):
            from hcu_megatron.features_manager.nonuniform.nonuniform_calibration_job import (
                load_job_spec,
            )

            calibration_job = load_job_spec(args.recovery_calibration_job)
            forced_decision = calibration_job.forced_decision()
            # The driver's config and the launcher are independent inputs:
            # this run must be the configuration the job was generated for,
            # on the item's exact source layout and fault event.
            _validate_calibration_job(args, calibration_job, recovery_runtime)

        _engine, compile_artifacts = install_recovery_engine(
            args=args, runtime=recovery_runtime, forced_decision=forced_decision
        )
        if calibration_job is not None:
            # The startup compile of a calibration job is the table-free
            # analytical compile: the item's preliminary score is derived on
            # the compile rank and broadcast BEFORE any fault, so the record
            # never prices against a zero baseline.
            calibration_baseline = _calibration_job_baseline(
                compile_artifacts, calibration_job, recovery_runtime
            )

    def get_e2e_base_metrics():
        """Get base metrics values for one-logger to calculate E2E tracking metrics."""
        num_floating_point_operations_since_current_train_start = (
            num_floating_point_operations_so_far - args.num_floating_point_operations_so_far
        )
        return {
            'iteration': iteration,
            'train_duration': timers('interval-time').active_time(),
            'eval_duration': eval_duration,
            'eval_iterations': eval_iterations,
            'total_flops_since_current_train_start': num_floating_point_operations_since_current_train_start,
            'num_floating_point_operations_so_far': num_floating_point_operations_so_far,
            'consumed_train_samples': args.consumed_train_samples,
            'world_size': args.world_size,
            'seq_length': args.seq_length,
        }

    # Cache into one-logger for callback.
    if one_logger:
        with one_logger.get_context_manager():
            one_logger.store_set('get_e2e_base_metrics', get_e2e_base_metrics)

    prof = None
    nsys_nvtx_context = None  # reference to context for nsys profiling, so it can be cleaned up
    if (
        args.profile
        and (len(args.profile_ranks) == 0 or torch.distributed.get_rank() in args.profile_ranks)
        and args.use_pytorch_profiler
    ):
        if args.pytorch_profiler_collect_chakra:
            et_dir = Path(f"{args.tensorboard_dir}/../chakra")
            et_dir.mkdir(parents=True, exist_ok=True)
            et = torch.profiler.ExecutionTraceObserver().register_callback(
                f"{et_dir}/rank-{torch.distributed.get_rank()}.json.gz"
            )
        else:
            et = None

        def trace_handler(p):
            profile_dir = Path(f"{args.tensorboard_dir}/../torch_profile")
            profile_dir.mkdir(parents=True, exist_ok=True)
            p.export_chrome_trace(f"{profile_dir}/rank-{torch.distributed.get_rank()}.json.gz")

        prof = torch.profiler.profile(
            schedule=torch.profiler.schedule(
                wait=max(args.profile_step_start - 1, 0),
                warmup=1 if args.profile_step_start > 0 else 0,
                active=args.profile_step_end - args.profile_step_start,
                repeat=1,
            ),
            on_trace_ready=trace_handler,
            record_shapes=args.pytorch_profiler_collect_shapes,
            with_stack=args.pytorch_profiler_collect_callstack,
            execution_trace_observer=et,
        )
        prof.start()

    start_iteration = iteration
    # Disable forward pre-hook to start training to ensure that errors in checkpoint loading
    # or random initialization don't propagate to all ranks in first all-gather (which is a
    # no-op if things work correctly).
    if should_disable_forward_pre_hook(args):
        disable_forward_pre_hook(model, param_sync=False)
        # Also remove param_sync_func temporarily so that sync calls made in
        # `forward_backward_func` are no-ops.
        param_sync_func = config.param_sync_func
        config.param_sync_func = None
        pre_hook_enabled = False
    # Also, check weight hash across DP replicas to be very pedantic.
    if args.check_weight_hash_across_dp_replicas_interval is not None:
        assert check_param_hashes_across_dp_replicas(
            model, cross_check=True
        ), "Parameter hashes not matching across DP replicas"
        torch.distributed.barrier()
        print_rank_0(f">>> Weight hashes match after {iteration} iterations...")

    # Initialize CUDA Graphs helper.
    if args.cuda_graph_impl == "transformer_engine":
        cuda_graph_helper = TECudaGraphHelper(
            model=model,
            config=config,
            seq_length=args.seq_length,
            micro_batch_size=args.micro_batch_size,
            optimizers=[optimizer],
        )

    # Run training iterations till done.
    buffered_rollouts = None
    while iteration < args.train_iters:
        if args.profile and (
            len(args.profile_ranks) == 0 or torch.distributed.get_rank() in args.profile_ranks
        ):
            # Enable NVTX range when profiling starts and nvtx_ranges is set.
            if iteration == args.profile_step_start and args.nvtx_ranges:
                configure_nvtx_profiling(True)
            if args.use_pytorch_profiler:
                prof.step()
            elif iteration == args.profile_step_start:
                torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStart())
                nsys_nvtx_context = torch.autograd.profiler.emit_nvtx(
                    record_shapes=args.record_shapes
                )
                nsys_nvtx_context.__enter__()

        ft_integration.on_checkpointing_start()
        maybe_finalize_async_save(blocking=False)
        ft_integration.on_checkpointing_end(is_async_finalization=True)
        # Update the timeout for all process groups after initialization
        # We update the timeout after the first successful iteration,
        # which takes longer than others usually
        if (
            args.distributed_timeout_seconds_after_init is not None
            and iteration == start_iteration + 1
        ):
            # TODO: some dynamic timeout setting is required
            # based on the iteration time considering interval-based steps (e.g. eval, checkpoint)
            # e.g. timeout for normal iterations vs timeout for iterations with checkpoint
            # this timeout is triggered when there's no collective communication
            # for the duration of timeout
            update_pg_timeout(timedelta(seconds=args.distributed_timeout_seconds_after_init))
        if (
            nonuniform_parallel_prototype_event_index < len(nonuniform_parallel_prototype_events)
            and iteration
            == nonuniform_parallel_prototype_events[
                nonuniform_parallel_prototype_event_index
            ].iteration
        ):
            if recovery_step_state is not None:
                raise RuntimeError("a second failure cannot start during a recovery step")
            if (iteration + 1) in args.iterations_to_skip:
                raise RuntimeError("a recovery step cannot be configured as a skipped iteration")
            nonuniform_parallel_fault_event = nonuniform_parallel_prototype_events[
                nonuniform_parallel_prototype_event_index
            ]
            # Calibration clocks: the injection wait and the executor's own
            # recovery time are recorded SEPARATELY, because only the latter is
            # a recovery cost and folding them together would credit the
            # executor for time it did not spend.
            calibration_injection_started_ns = time.perf_counter_ns()
            _maybe_setup_nonuniform_parallel_prototype_fault_injection(
                nonuniform_parallel_fault_event
            )
            calibration_recovery_started_ns = time.perf_counter_ns()
            try:
                recovery_result = _run_nonuniform_parallel_prototype_elastic_recovery(
                    args=args,
                    fault_event=nonuniform_parallel_fault_event,
                    iteration=iteration,
                    model=model,
                    optimizer=optimizer,
                    opt_param_scheduler=opt_param_scheduler,
                    config=config,
                    pg_collection=pg_collection,
                    cfg_container=cfg_container,
                    model_type=model_type,
                    model_provider=model_provider,
                    checkpointing_context=checkpointing_context,
                )
            except torch.cuda.OutOfMemoryError as error:
                if calibration_job is not None:
                    # The item's verdict: the target layout cannot run.
                    _write_calibration_failure(job=calibration_job, error=error, args=args)
                raise
            model = recovery_result.model
            optimizer = recovery_result.optimizer
            opt_param_scheduler = recovery_result.opt_param_scheduler
            config = recovery_result.config
            pg_collection = recovery_result.pg_collection
            p2p_communicator = recovery_result.p2p_communicator
            forward_backward_func = recovery_result.forward_backward_func
            model_pg_collection = recovery_result.model_pg_collection
            recovery_step_state = recovery_result.recovery_step_state
            if not recovery_result.rank_active:
                _terminate_nonuniform_parallel_prototype_rank()
                break
            train_data_iterator = _activate_nonuniform_parallel_recovery_step_data_path(
                args=args,
                config=config,
                recovery_step_state=recovery_step_state,
                train_valid_test_dataset_provider=train_valid_test_dataset_provider,
                recovery_train_dataset=recovery_train_dataset,
            )
            num_microbatches = get_num_microbatches()
            nonuniform_parallel_prototype_event_index += 1
            if calibration_job is not None and calibration_sampler is None:
                # The measurement window opens now: the target layout is live
                # and steady. Its warmup steps are discarded, and the wall
                # clock is the executor's recovery END plus the discarded
                # warmup — never the recovery itself. The memory peak restarts
                # here too: the process-lifetime peak would charge the record
                # with the SOURCE layout's pre-fault memory.
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                calibration_sampler = WindowSampler(
                    warmup_steps=calibration_job.warmup_steps,
                    measure_steps=calibration_job.measure_steps,
                )
                calibration_recovery_ready_ns = time.perf_counter_ns()
                calibration_executor_recovery_seconds = (
                    calibration_recovery_ready_ns - calibration_recovery_started_ns
                ) / 1e9
                calibration_injection_wait_seconds = (
                    calibration_recovery_started_ns - calibration_injection_started_ns
                ) / 1e9
        # Update number of microbatches first without consistency check to decide if a
        # checkpoint should be saved. If the number of microbatches is different
        # from the previous iteration, save a checkpoint. Then run consistency check
        # to make sure training configuration is still valid.
        # Fixed nonuniform parallel plans and standard batch schedules share this calculator interface.
        update_num_microbatches(args.consumed_train_samples, consistency_check=False, verbose=True)
        # Skip automatic checkpoint on microbatch changes when sequence packing is active
        # as it intentionally reconfigures microbatches
        if get_num_microbatches() != num_microbatches and iteration != 0:
            if args.rl_use_sequence_packing:
                print_rank_0(
                    f"[Sequence Packing] Skipping automatic checkpoint at iteration {iteration} "
                    f"(microbatch change: {num_microbatches} -> {get_num_microbatches()})"
                )
            else:
                assert get_num_microbatches() > num_microbatches, (
                    f"Number of microbatches should not decrease; "
                    f"going from {num_microbatches} to {get_num_microbatches()}"
                )
                if args.save is not None:
                    save_checkpoint_and_time(
                        iteration,
                        model,
                        optimizer,
                        opt_param_scheduler,
                        num_floating_point_operations_so_far,
                        checkpointing_context,
                        train_data_iterator=train_data_iterator,
                    )
        num_microbatches = get_num_microbatches()
        update_num_microbatches(args.consumed_train_samples, consistency_check=True, verbose=True)

        # Capture CUDA Graphs.
        if (
            args.cuda_graph_impl == "transformer_engine"
            and not cuda_graph_helper.capture_finished()
            and iteration - start_iteration == args.cuda_graph_warmup_steps
        ):
            if args.cuda_graph_warmup_steps > 0 and should_disable_forward_pre_hook(args):
                disable_forward_pre_hook(model, param_sync=False)
            cuda_graph_helper.create_cudagraphs()
            if args.cuda_graph_warmup_steps > 0 and should_disable_forward_pre_hook(args):
                enable_forward_pre_hook(model)
                cuda_graph_helper.cuda_graph_set_manual_hooks()

        # Completely skip iteration if needed.
        if (iteration + 1) in args.iterations_to_skip:
            # Dummy train_step to fast forward train_data_iterator.
            dummy_train_step(train_data_iterator)
            if iteration == start_iteration:
                start_iteration = iteration + 1
            iteration += 1
            batch_size = get_current_running_global_batch_size()
            args.consumed_train_samples += batch_size
            args.skipped_train_samples += batch_size
            continue

        args.curr_iteration = iteration
        # For GRPO, we keep the data for a few epochs. DeepSeekMath paper calls this number $\mu$.
        # It is similar to a PPO epoch.

        if args.perform_rl_step:
            if optimizer is None:
                # Release stale CUDA cached memory before inference.
                torch.cuda.empty_cache()
            with torch.no_grad():
                train_data_iterator = rl_utils.get_grpo_data_iterator(
                    model,
                    inference_model,
                    optimizer,
                    iteration,
                    ref_state_dict,
                    grpo_iterations=args.grpo_iterations,
                    grpo_prompts_per_step=args.grpo_prompts_per_step,
                    grpo_group_size=args.grpo_group_size,
                    global_batch_size=args.global_batch_size,
                    sequence_packing=args.rl_use_sequence_packing,
                    buffered_rollouts=buffered_rollouts,
                    is_correction=args.rl_inference_logprobs_is_correction,
                    optimizer_is_on_cpu=args.rl_offload_optimizer_during_inference,
                )
                # Buffered rollouts are used as a state container for setups when
                # we use previously-generated data for an update.
                buffered_rollouts = train_data_iterator

        if args.skip_train:
            # RL inference-only mode: skip gradient updates, just collect rollouts.
            loss_dict = {}
            skipped_iter = 0
            should_checkpoint = False
            should_exit = False
            exit_code = 0
            grad_norm = 0.0
            num_zeros_in_grad = 0
            max_attention_logit = None
        else:
            ft_integration.on_training_step_start()
            try:
                (
                    loss_dict,
                    skipped_iter,
                    should_checkpoint,
                    should_exit,
                    exit_code,
                    grad_norm,
                    num_zeros_in_grad,
                    max_attention_logit,
                ) = train_step(
                    forward_step_func,
                    train_data_iterator,
                    model,
                    optimizer,
                    opt_param_scheduler,
                    config,
                    forward_backward_func,
                    iteration=iteration,
                    pg_collection=pg_collection,
                    p2p_communicator=p2p_communicator,
                    recovery_step_state=recovery_step_state,
                )
            except torch.cuda.OutOfMemoryError as error:
                if calibration_sampler is not None:
                    # The measurement phase trains the TARGET layout, so an
                    # OOM here is the item's INFEASIBLE verdict.
                    _write_calibration_failure(job=calibration_job, error=error, args=args)
                raise
            ft_integration.on_training_step_end()
            if _maybe_raise_workload_exception is not None and iteration != start_iteration:
                _maybe_raise_workload_exception()
            # Fault delay timing can start at the end of iteration N. Self-firing faults
            # (signals, GIL, GPU) may then manifest in iteration N or N+1 depending on the
            # configured delay; workload-exception faults manifest on a later poll.
            if (
                _maybe_raise_workload_exception is not None
                and should_setup_fault_injection_at_iteration(fault_injector_config, iteration)
            ):
                setup_fault_injection(fault_injector_config)
        if should_checkpoint and args.save is not None:
            # The executor bans checkpoint saving; a rerun-state-machine save
            # request without --save must not reach the saver.
            save_checkpoint_and_time(
                iteration,
                model,
                optimizer,
                opt_param_scheduler,
                num_floating_point_operations_so_far,
                checkpointing_context,
                train_data_iterator=train_data_iterator,
            )
        if should_exit:
            break

        # Enable forward pre-hooks after first set of forward and backward passes.
        # When running in fp16, skip all NaN iterations until steady-state loss scaling value
        # is reached.
        if iteration == start_iteration:
            if skipped_iter:
                # Only enable forward pre-hook after a training step has successfully run. Relevant
                # for fp16 codepath where first XX iterations are skipped until steady-state loss
                # scale value is reached.
                start_iteration = iteration + 1
            else:
                # Enable forward pre-hook after training step has successfully run. All subsequent
                # forward passes will use the forward pre-hook / `param_sync_func` in
                # `forward_backward_func`.
                if should_disable_forward_pre_hook(args):
                    enable_forward_pre_hook(model)
                    config.param_sync_func = param_sync_func
                    pre_hook_enabled = True
                    # Set the manual hooks here since it's not set right after the capturing.
                    if (
                        args.cuda_graph_impl == "transformer_engine"
                        and args.cuda_graph_warmup_steps == 0
                    ):
                        assert (
                            cuda_graph_helper.capture_finished()
                        ), "CUDA Graph capture should have been finished."
                        cuda_graph_helper.cuda_graph_set_manual_hooks()

        iteration += 1

        # If requested, manually register FSDP communication buffers after a short warmup.
        if (
            getattr(args, "fsdp_manual_registration", False)
            and getattr(args, "nccl_ub", False)
            and getattr(args, "use_megatron_fsdp", False)
            and iteration == start_iteration + 1
        ):
            for model_chunk in model:
                if isinstance(model_chunk, megatron_FSDP) and getattr(
                    model_chunk.ddp_config, "fsdp_manual_registration", False
                ):
                    param_and_grad_buffer = getattr(model_chunk, "param_and_grad_buffer", None)
                    if param_and_grad_buffer is not None:
                        param_and_grad_buffer.manual_buffer_registration()

        if args.perform_rl_step and args.rl_use_sequence_packing:
            iteration_sequences = rl_utils.get_iteration_sequence_count(args)
            # Track bins separately for packed mode
            bin_count = get_current_running_global_batch_size()
            args.consumed_train_bins += bin_count
        else:
            batch_size = get_current_running_global_batch_size()
            iteration_sequences = batch_size

        # Update consumed samples (always means sequences now)
        args.consumed_train_samples += iteration_sequences

        if recovery_step_state is not None:
            if recovery_step_state.role in (
                RecoveryStepRole.HEALTHY_CONTRIBUTOR,
                RecoveryStepRole.ZERO_GRADIENT_PARTICIPANT,
            ):
                train_data_iterator = _restore_nonuniform_parallel_data_path_after_recovery_step(
                    args=args,
                    recovery_step_state=recovery_step_state,
                    recovery_train_dataset=recovery_train_dataset,
                )
                num_microbatches = get_num_microbatches()
            recovery_step_state = None

        # Use iteration_sequences as batch_size for floating point operations
        batch_size = iteration_sequences

        num_skipped_samples_in_batch = (
            get_current_global_batch_size() - get_current_running_global_batch_size()
        )
        if args.decrease_batch_size_if_needed:
            assert num_skipped_samples_in_batch >= 0
        else:
            assert num_skipped_samples_in_batch == 0
        args.skipped_train_samples += num_skipped_samples_in_batch
        # Drain the per-iteration packed-sequence stats so the FLOPs computation
        # reflects THD per-chunk causal attention AND excludes padding tokens
        # from token-linear work. Returns ``(None, None)`` for unpacked BSHD
        # runs (no collective issued), letting ``num_floating_point_operations``
        # fall back to its closed-form defaults.
        total_real_tokens_in_batch, seqlen_squared_sum_in_batch = (
            consume_seqlen_stats_in_iteration()
        )
        num_floating_point_operations_in_batch = num_floating_point_operations(
            args,
            batch_size,
            seqlen_squared_sum_in_batch=seqlen_squared_sum_in_batch,
            total_real_tokens_in_batch=total_real_tokens_in_batch,
        )
        num_floating_point_operations_so_far += num_floating_point_operations_in_batch
        num_floating_point_operations_since_last_log_event += num_floating_point_operations_in_batch

        # Logging.
        if optimizer is not None and not optimizer.is_stub_optimizer:
            loss_scale = optimizer.get_loss_scale().item()
        else:
            loss_scale = 1.0
        params_norm = None

        if args.log_params_norm:
            params_norm = calc_params_l2_norm(model)
        if optimizer is not None:
            learning_rate = get_canonical_lr_for_logging(optimizer.param_groups)
        else:
            learning_rate = None
        report_memory_flag = training_log(
            loss_dict,
            total_loss_dict,
            learning_rate,
            iteration,
            loss_scale,
            report_memory_flag,
            skipped_iter,
            grad_norm,
            params_norm,
            num_zeros_in_grad,
            max_attention_logit,
            pg_collection=model_pg_collection,
            is_first_iteration=is_first_iteration,
            seqlen_squared_sum_in_batch=seqlen_squared_sum_in_batch,
            total_real_tokens_in_batch=total_real_tokens_in_batch,
            # 0.19's suppress_loss_reporting kwarg has no 0.18.2 counterpart;
            # recovery-step loss suppression is not supported here.
        )
        is_first_iteration = False

        # Evaluation.
        if (
            args.eval_interval
            and iteration % args.eval_interval == 0
            and args.do_valid
            and (args.start_eval_at_iter is None or iteration >= args.start_eval_at_iter)
        ):
            if args.log_energy:
                energy_monitor.pause()
            timers('interval-time').stop()
            if should_disable_forward_pre_hook(args):
                disable_forward_pre_hook(model, optimizer=optimizer)
                pre_hook_enabled = False
            if args.manual_gc and args.manual_gc_eval:
                # Collect all objects.
                gc.collect()
            prefix = f'iteration {iteration}'
            timers('eval-time', log_level=0).start(barrier=True)
            if args.perform_rl_step:
                rl_eval_model = model
                rl_training_model = None
                # If separate inference and training models, swap training weights
                # back to the inference model for RL evaluation.
                if inference_model is not None:
                    inf_core = unwrap_model(inference_model[0])
                    rl_utils._maybe_prefetch_separate_inference_model_weights(
                        inf_core, to_cpu=False
                    )
                    swap_model_weights(model, inference_model, args.refit_method)
                    rl_eval_model = inference_model
                    rl_training_model = model
                rl_utils.evaluate_and_print_results_rl(
                    valid_data_iterator,
                    rl_eval_model,
                    optimizer,
                    iteration,
                    write_to_tensorboard=True,
                    training_model=rl_training_model,
                )
            else:
                evaluate_and_print_results(
                    prefix,
                    forward_step_func,
                    valid_data_iterator,
                    model,
                    iteration,
                    process_non_loss_data_func,
                    config,
                    verbose=False,
                    write_to_tensorboard=True,
                    non_loss_data_func=non_loss_data_func,
                    pg_collection=pg_collection,
                    p2p_communicator=p2p_communicator,
                )

            eval_duration += timers('eval-time').elapsed()
            eval_iterations += (
                sum(args.eval_iters) if isinstance(args.eval_iters, list) else args.eval_iters
            )
            timers('eval-time').stop()
            one_logger_utils.track_e2e_metrics()

            if args.manual_gc and args.manual_gc_eval:
                # Collect only the objects created and used in evaluation.
                gc.collect(generation=0)
            if should_disable_forward_pre_hook(args):
                enable_forward_pre_hook(model)
                pre_hook_enabled = True
            timers('interval-time', log_level=0).start(barrier=True)
            if args.log_energy:
                energy_monitor.resume()
            if args.num_experts is not None:
                get_moe_metrics_tracker().clear()

        # Miscellaneous post-training-step functions (e.g., FT heartbeats, GC).
        # Some of these only happen at specific iterations. Capture updated FLOPs accumulator
        # (it is reset inside the callback after logging).
        num_floating_point_operations_since_last_log_event = post_training_step_callbacks(
            model,
            optimizer,
            opt_param_scheduler,
            iteration,
            prof,
            num_floating_point_operations_since_last_log_event,
            nsys_nvtx_context,
        )

        # Checkpoint and decide whether to exit.
        if calibration_sampler is not None and not calibration_finished:
            if calibration_sampler.observe(
                now=time.perf_counter(), consumed_samples=args.consumed_train_samples
            ):
                calibration_windows.append(calibration_sampler.result())
                if len(calibration_windows) < calibration_job.repeats:
                    # Each repeat is its own independent window: a fresh
                    # sampler discards its own warmup before measuring.
                    calibration_sampler = WindowSampler(
                        warmup_steps=calibration_job.warmup_steps,
                        measure_steps=calibration_job.measure_steps,
                    )
                else:
                    calibration_finished = True
                    _finish_calibration_measurement(
                        job=calibration_job,
                        windows=calibration_windows,
                        injection_wait_seconds=calibration_injection_wait_seconds,
                        executor_recovery_seconds=calibration_executor_recovery_seconds,
                        low_fidelity_throughput=calibration_baseline,
                        args=args,
                    )
                    break

        should_exit = checkpoint_and_decide_exit(
            model,
            optimizer,
            opt_param_scheduler,
            iteration,
            num_floating_point_operations_so_far,
            checkpointing_context,
            train_data_iterator,
        )
        if should_exit:
            break

    # Destroy CUDA Graphs.
    if args.cuda_graph_impl == "transformer_engine" and cuda_graph_helper.graphs_created():
        cuda_graph_helper.delete_cuda_graphs()

    # Call OptimizerCudaGraph destructor to destroy optimizer CUDA graph
    if args.optimizer_cuda_graph:
        del optimizer.step

    one_logger_utils.track_e2e_metrics()

    # Flush TensorBoard, WandB writers and one-logger.
    writer = get_tensorboard_writer()
    if writer:
        writer.flush()

    # Close out pre-hooks if using distributed optimizer and overlapped param gather.
    if pre_hook_enabled:
        disable_forward_pre_hook(model, optimizer=optimizer)

    ft_integration.on_checkpointing_start()
    # This will finalize all unfinalized async request and terminate
    # a persistent async worker if persistent ckpt worker is enabled
    maybe_finalize_async_save(blocking=True, terminate=True)
    ft_integration.on_checkpointing_end(is_async_finalization=True)

    if args.log_energy:
        energy_monitor.lap()
        total_energy = energy_monitor.get_total()
        print_rank_0(f"Total training energy (GPU): {total_energy / 1e6:.3f} MJ")
        energy_monitor.shutdown()

    # Shutdown RL profiler and export summary
    if getattr(args, 'rl_profile', False):
        shutdown_rl_profiler()

    # If any exit conditions (signal handler, duration, iterations) have been reached, exit.
    if should_exit:
        # Deregister NCCL user-buffer memory pools before exit.
        # Without this, ProcessGroupNCCL's destructor calls abort() which uses
        # ncclCommDeregister on handles created by ncclCommWindowRegister,
        # causing "NCCL WARN Deregister: Could not find handle" and a crash.
        torch.distributed.barrier()
        for model_module in model:
            if isinstance(model_module, DDP):
                for buf in model_module.buffers + model_module.expert_parallel_buffers:
                    if getattr(buf, 'nccl_mem_pool', None) is not None:
                        nccl_allocator.deregister_mem_pool(
                            buf.nccl_mem_pool, buf.data_parallel_group
                        )
        wandb_writer = get_wandb_writer()
        if wandb_writer:
            wandb_writer.finish()
        ft_integration.shutdown()
        one_logger_utils.finish()
        if args.perform_rl_step:
            rl_utils.rl_inference_interface_shutdown()
        sys.exit(exit_code)

    return iteration, num_floating_point_operations_so_far


def evaluate(
    forward_step_func,
    data_iterator,
    model,
    process_non_loss_data_func,
    config,
    verbose=False,
    non_loss_data_func=None,
    eval_iters=None,
    pg_collection=None,
    p2p_communicator=None,
):
    """Evaluation."""
    args = get_args()
    timers = get_timers()

    timers('evaluate', log_level=0).start(barrier=True)

    # Turn on evaluation mode which disables dropout.
    for model_module in model:
        model_module.eval()

    # Disable result validation during evaluation
    rerun_state_machine = get_rerun_state_machine()
    rerun_mode = rerun_state_machine.get_mode()
    rerun_state_machine.set_mode(RerunMode.DISABLED)

    total_loss_dict = {}

    # make validation batch size independent from training batch size
    eval_batch_size = args.eval_global_batch_size
    eval_micro_batch_size = args.eval_micro_batch_size
    nonuniform_parallel_runtime = get_active_nonuniform_parallel_runtime()
    if nonuniform_parallel_runtime is not None:
        eval_global_microbatches = eval_batch_size // eval_micro_batch_size
        assert (
            eval_global_microbatches
            % nonuniform_parallel_runtime.topology.layout.total_num_microbatches
            == 0
        )
        eval_repeat = (
            eval_global_microbatches
            // nonuniform_parallel_runtime.topology.layout.total_num_microbatches
        )
        eval_num_microbatches = (
            nonuniform_parallel_runtime.metadata.stage_rank.num_microbatches * eval_repeat
        )
    else:
        eval_num_microbatches = eval_batch_size // (eval_micro_batch_size * args.data_parallel_size)
    forward_backward_func = get_forward_backward_func(schedule_pg_collection=pg_collection)
    # Reductions source per-rank groups from the model (encoder rank -> encoder groups).
    eval_pgc = get_attr_wrapped_model(model[0], "pg_collection")
    if eval_pgc is None:
        eval_pgc = ProcessGroupCollection.use_mpu_process_groups()
    if args.cuda_graph_impl == "full_iteration":
        forward_backward_func = FullCudaGraphWrapper(
            forward_backward_func,
            cuda_graph_warmup_steps=args.cuda_graph_warmup_steps,
            use_single_mempool=config.cuda_graph_use_single_mempool,
        )
    # Wrap forward_backward_func for overflow handling with moe_expert_rank_capacity_factor
    if args.moe_expert_rank_capacity_factor is not None:
        copy_main_params = args.reuse_grad_buf_for_mxfp8_param_ag and args.overlap_param_gather
        forward_backward_func = PagedStashRunner(
            config, copy_main_params, model, None, forward_backward_func
        )

    if has_nvidia_modelopt and getattr(args, "modelopt_enabled", False):
        # [ModelOpt]: Pipeline-parallel Distillation stacks student and teacher tensors
        adjust_tensor_shapes_fn = get_tensor_shapes_adjust_fn_for_distillation(
            model,
            seq_length=args.seq_length,
            micro_batch_size=eval_micro_batch_size,
            decoder_seq_length=args.decoder_seq_length,
        )
    else:
        adjust_tensor_shapes_fn = None

    if eval_iters is None:
        eval_iters = args.eval_iters

    with torch.no_grad():
        iteration = 0
        if verbose:
            print_rank_0(f'Evaluating on {eval_iters * eval_batch_size} samples')
        while iteration < eval_iters:
            iteration += 1
            if verbose:
                print_rank_0(f'Evaluating iter {iteration}/{eval_iters}')

            # Don't care about timing during evaluation
            config.timers = None
            ft_integration.on_eval_step_start()
            loss_dicts = forward_backward_func(
                forward_step_func=forward_step_func,
                data_iterator=data_iterator,
                model=model,
                num_microbatches=eval_num_microbatches,
                seq_length=args.seq_length,
                micro_batch_size=eval_micro_batch_size,
                decoder_seq_length=args.decoder_seq_length,
                forward_only=True,
                adjust_tensor_shapes_fn=adjust_tensor_shapes_fn,
                pg_collection=pg_collection,
                p2p_communicator=p2p_communicator,
            )
            ft_integration.on_eval_step_end()
            config.timers = get_timers()

            # Empty unused memory
            if args.empty_unused_memory_level >= 1:
                torch.cuda.empty_cache()

            nonuniform_parallel_runtime = get_active_nonuniform_parallel_runtime()
            if nonuniform_parallel_runtime is not None:
                loss_reduced = nonuniform_parallel_runtime.reduce_loss_report(
                    loss_dicts, sft=args.sft, return_token_totals=not args.sft
                )
                for key, val in loss_reduced.items():
                    if key not in total_loss_dict:
                        total_loss_dict[key] = torch.tensor(
                            [0.0, 0.0], dtype=torch.float, device='cuda'
                        )
                    if val.view(-1).numel() == 2:
                        total_loss_dict[key] += val
                    else:
                        total_loss_dict[key][0] += val
                        total_loss_dict[key][1] += 1
            elif is_pp_last_stage(eval_pgc.pp) and loss_dicts:
                # Reduce across processes.
                for key in loss_dicts[0].keys():
                    if key not in total_loss_dict:
                        total_loss_dict[key] = torch.tensor(
                            [0.0, 0.0], dtype=torch.float, device='cuda'
                        )
                    val = [x[key].view(-1) for x in loss_dicts]

                    if val[0].numel() == 2:
                        if args.sft:
                            # normalize over micro batch instead of global
                            val = torch.vstack(val)
                            val = val[:, 0] / val[:, 1].clamp(min=1)
                            val = val.mean()
                            torch.distributed.all_reduce(val, group=eval_pgc.dp_cp)
                            val /= torch.distributed.get_world_size(group=eval_pgc.dp_cp)
                            total_loss_dict[key][0] += val
                            total_loss_dict[key][1] += 1
                        else:
                            val = torch.vstack(val).sum(dim=0)
                            torch.distributed.all_reduce(val, group=eval_pgc.dp_cp)
                            total_loss_dict[key] += val
                    elif val[0].numel() == 1:
                        val = torch.cat(val).sum()
                        total_loss_dict[key][0] += val
                        total_loss_dict[key][1] += len(loss_dicts)
                    else:
                        raise ValueError(f"Invalid value shape: {val[0].shape} for key {key}")

            args.consumed_valid_samples += eval_batch_size

            if args.exit_duration_in_mins:
                train_time = (time.time() - _TRAIN_START_TIME) / 60.0
                done_cuda = torch.tensor(
                    [train_time > args.exit_duration_in_mins], dtype=torch.int, device='cuda'
                )
                torch.distributed.all_reduce(done_cuda, op=torch.distributed.ReduceOp.MAX)
                done = done_cuda.item()
                if done:
                    rerun_state_machine.set_mode(rerun_mode)
                    print_rank_0('Exiting during evaluation, timelimit reached')
                    return None, None, True

        collected_non_loss_data = None
        if non_loss_data_func is not None:
            collected_non_loss_data = non_loss_data_func(model)
        elif process_non_loss_data_func is not None and is_last_rank():
            collected_non_loss_data = forward_backward_func(
                forward_step_func=forward_step_func,
                data_iterator=data_iterator,
                model=model,
                num_microbatches=eval_num_microbatches,
                seq_length=args.seq_length,
                micro_batch_size=eval_micro_batch_size,
                decoder_seq_length=args.decoder_seq_length,
                forward_only=True,
                collect_non_loss_data=True,
                pg_collection=pg_collection,
                p2p_communicator=p2p_communicator,
            )

    # Move model back to the train mode.
    for model_module in model:
        model_module.train()

    for key in total_loss_dict:
        numerator, denominator = total_loss_dict[key]
        total_loss_dict[key] = numerator / denominator

    timers('evaluate').stop()
    timers.log(['evaluate'])

    rerun_state_machine.set_mode(rerun_mode)

    return total_loss_dict, collected_non_loss_data, False


def evaluate_and_print_results(
    prefix,
    forward_step_func,
    data_iterator,
    model,
    iteration,
    process_non_loss_data_func,
    config,
    verbose=False,
    write_to_tensorboard=True,
    non_loss_data_func=None,
    pg_collection=None,
    p2p_communicator=None,
):
    """Helper function to evaluate and dump results on screen."""
    args = get_args()
    if write_to_tensorboard:
        writer = get_tensorboard_writer()
    else:
        writer = None

    wandb_writer = get_wandb_writer()

    data_iterators = data_iterator if args.multiple_validation_sets else [data_iterator]

    if not args.multiple_validation_sets:
        eval_iters = [args.eval_iters]
    else:
        eval_iters = args.eval_iters

    if args.full_validation:
        assert len(eval_iters) == len(data_iterators)

        # with full validation we need to distribute eval_iters to all ranks
        if mpu.get_tensor_model_parallel_rank() == 0:
            eval_iters = torch.tensor(args.eval_iters, dtype=torch.long, device='cuda')
        else:
            eval_iters = torch.tensor([0] * len(eval_iters), dtype=torch.long, device='cuda')
        torch.distributed.broadcast(eval_iters, 0)
        eval_iters = eval_iters.tolist()
        args.eval_iters = eval_iters[0] if not args.multiple_validation_sets else eval_iters
    elif not args.multiple_validation_sets:
        eval_iters = [args.eval_iters]
    else:
        eval_iters = args.eval_iters

    if args.validation_set_names:
        assert (
            args.multiple_validation_sets
        ), "--validation-set-names requires --multiple-validation-sets"
        assert len(args.validation_set_names) == len(data_iterators), (
            f"Number of --validation-set-names ({len(args.validation_set_names)}) must match "
            f"the number of validation datasets ({len(data_iterators)})"
        )

    for index, (iterator, iterations) in enumerate(zip(data_iterators, eval_iters)):
        suffix = ""
        if args.multiple_validation_sets:
            if args.validation_set_names:
                suffix = f"-{args.validation_set_names[index]}"
            else:
                suffix = f"-{index}"
        total_loss_dict, collected_non_loss_data, timelimit = evaluate(
            forward_step_func,
            iterator,
            model,
            process_non_loss_data_func,
            config,
            verbose,
            non_loss_data_func,
            eval_iters=iterations,
            pg_collection=pg_collection,
            p2p_communicator=p2p_communicator,
        )
        # Timelimit hit during evaluation
        if timelimit:
            return
        string = f' validation{suffix} loss at {prefix} | '
        for key in total_loss_dict:
            string += '{} value: {:.6E} | '.format(key, total_loss_dict[key].item())
            ppl = math.exp(min(20, total_loss_dict[key].item()))
            string += '{} PPL: {:.6E} | '.format(key, ppl)
            if writer:
                writer.add_scalar(
                    '{} validation{}'.format(key, suffix), total_loss_dict[key].item(), iteration
                )
                writer.add_scalar(
                    '{} validation{} vs samples'.format(key, suffix),
                    total_loss_dict[key].item(),
                    args.consumed_train_samples,
                )
                if args.log_validation_ppl_to_tensorboard:
                    writer.add_scalar('{} validation{} ppl'.format(key, suffix), ppl, iteration)
                    writer.add_scalar(
                        '{} validation{} ppl vs samples'.format(key, suffix),
                        ppl,
                        args.consumed_train_samples,
                    )
                if wandb_writer and is_last_rank():
                    wandb_writer.log(
                        {'{} validation{}'.format(key, suffix): total_loss_dict[key].item()},
                        iteration,
                    )

        if process_non_loss_data_func is not None and writer and is_last_rank():
            process_non_loss_data_func(collected_non_loss_data, iteration, writer)

        length = len(string) + 1
        print_rank_last('-' * length)
        print_rank_last(string)
        print_rank_last('-' * length)
