# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Model and optimizer state capture/landing for nonuniform parallel recovery.

This module translates live model, optimizer, and DDP objects to and from the
generic tensor-transfer contracts. It does not launch or wait for P2P tensor
communication.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.distributed as dist

from megatron.core import tensor_parallel
from megatron.core.distributed import DistributedDataParallel
from megatron.core.nonuniform_parallel import get_nonuniform_parallel_logical_rank
from megatron.core.nonuniform_parallel_layout import (
    NonuniformParallelLayout,
    ParameterSemanticId,
    rebuild_target_replica_ids,
    semantic_id_for_dense_gpt_parameter_name,
)
from megatron.core.nonuniform_parallel_migration import (
    ParameterSpec,
    build_ownership_index,
    layout_digest,
)
from megatron.core.nonuniform_parallel_recovery_policy import (
    RecoveryAction,
    RecoveryDecision,
    unavailable_source_ranks,
)
from megatron.core.nonuniform_parallel_recovery_transfer import (
    RecoveryContext,
    RecoveryReport,
    RecoveryStateKey,
    RecoveryStateKind,
    RecoveryTransferHandle,
    build_recovery_transfer_handle,
    connect_recovery_peers,
    local_shard_shape,
    prepare_topology_reconfiguration_plan,
    validate_recovery_context,
)
from megatron.core.optimizer.optimizer import (
    ChainedOptimizer,
    Float16OptimizerWithFloat16Params,
    copy_optimizer_param_metadata,
)

__all__ = [
    "DDPBuildSpec",
    "land_recovered_model_optimizer",
    "prepare_recovery_transfer",
    "release_retired_state",
    "wrap_recovered_model",
]


@dataclass(frozen=True)
class DDPBuildSpec:
    """Inputs needed to rebuild one Megatron DDP wrapper after parameter landing."""

    config: Any
    ddp_config: Any
    disable_bucketing: bool = False
    pg_collection: Any | None = None
    full_param_layout: Any | None = None
    wrapper_cls: Any | None = None


_OPTIMIZER_STATE_KIND = "optimizer"
_OPTIMIZER_PARAM_GROUP_METADATA_PREFIX = "__param_group__:"
_OPTIMIZER_PARAM_GROUP_METADATA_KEYS = ("step",)


@dataclass(frozen=True)
class _LocalParameterRecord:
    semantic_id: ParameterSemanticId
    module: torch.nn.Module
    qualified_name: str
    leaf_name: str
    param: torch.nn.Parameter


@dataclass(frozen=True)
class _OptimizerParamRecord:
    group_index: int
    is_float16_model_param: bool
    main_param_dtype: torch.dtype


def _validate_survivor_grad_ready_baseline(
    model: Sequence[torch.nn.Module],
    *,
    recovery_group: Any | None,
    step: int,
    previous_iteration_skipped: bool = False,
) -> None:
    """Require all survivors to have finalized the last step and drained any prefix."""

    # Neither a fresh start nor a skipped step can back a recovery prefix.
    if step == 0 or previous_iteration_skipped:
        raise RuntimeError(
            "nonuniform parallel recovery requires every survivor source DDP to have "
            "a complete grad-ready count baseline of exactly one"
        )

    local_invalid = not model
    for model_chunk in model:
        source_ddp = model_chunk
        while not hasattr(source_ddp, "has_valid_grad_ready_count_baseline") and hasattr(
            source_ddp, "module"
        ):
            source_ddp = source_ddp.module
        validator = getattr(source_ddp, "has_valid_grad_ready_count_baseline", None)
        if not callable(validator):
            local_invalid = True
            continue
        local_invalid = local_invalid or not validator(expected_count=1, step=step)

    device = (
        torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    invalid = torch.tensor([int(local_invalid)], dtype=torch.int32, device=device)
    if dist.is_initialized():
        # Skipping the all-reduce on a None group would let ranks disagree
        # (one raises here, its peers hang in the next collective), and
        # gathering over the default world after a fault is never sound.
        if recovery_group is None:
            raise ValueError(
                "the grad-ready baseline check requires the rebuilt recovery "
                "group when torch.distributed is initialized "
                "(recovery_group is None)"
            )
        dist.all_reduce(invalid, op=dist.ReduceOp.MAX, group=recovery_group)
    if invalid.item():
        raise RuntimeError(
            f"invalid survivor DDP at step {step} (local_invalid={local_invalid}): require "
            "one completed gradient sync, valid gradient buffers, no outstanding work "
            "and, for overlap, a complete grad-ready count baseline of exactly one"
        )


def prepare_recovery_transfer(
    decision: RecoveryDecision,
    source_model: list[torch.nn.Module] | torch.nn.Module,
    source_optimizer: Any,
    *,
    epoch: int,
    step: int,
    recovery_group: Any | None = None,
    source_runtime: Any | None = None,
    target_runtime: Any | None = None,
    rank: int | None = None,
    device: torch.device | None = None,
    allocate_local_targets: bool = True,
    retire_source: bool = False,
    bounded_waves: bool = False,
    previous_iteration_skipped: bool = False,
) -> RecoveryTransferHandle:
    """Symmetrically derive metadata and prepare one asynchronous transfer.

    The caller supplies only the deterministic recovery decision and live source
    objects.  Schema gathering, migration-plan construction, context validation,
    optimizer metadata collection, and opening every P2P connection of the
    transfer all happen here, before any transfer is enqueued.  This keeps
    every survivor on the same prepare/launch boundary.
    """

    if decision.action is not RecoveryAction.RECONFIGURE:
        raise ValueError("asynchronous recovery transfer requires a RECONFIGURE decision")
    rank = get_nonuniform_parallel_logical_rank() if rank is None else rank
    if retire_source and (
        not bounded_waves
        or not allocate_local_targets
        or source_runtime is None
        or source_runtime is target_runtime
        or decision.target_layout.stage_rank(rank).replica_id
        not in rebuild_target_replica_ids(decision.source_layout, decision.target_layout)
    ):
        raise ValueError("only a rebuilding rank with bounded waves can retire its source")
    source_chunks = _as_model_list(source_model)
    source_raw_chunks = [_unwrap_ddp_wrapped_model_chunk(chunk) for chunk in source_chunks]
    source_mapper = _resolve_semantic_id_for_param_name(None, runtime=source_runtime)
    source_records = _collect_local_parameter_records(
        source_raw_chunks, semantic_id_for_param_name=source_mapper
    )
    _validate_survivor_grad_ready_baseline(
        source_chunks,
        recovery_group=recovery_group,
        step=step,
        previous_iteration_skipped=previous_iteration_skipped,
    )
    local_schema = _derive_param_schema(decision.source_layout, rank, source_records)
    param_schema = _gather_param_schema(local_schema, group=recovery_group)
    reconfiguration_plan = prepare_topology_reconfiguration_plan(decision, param_schema)
    context = RecoveryContext(
        old_layout=decision.source_layout,
        new_layout=decision.target_layout,
        plan=reconfiguration_plan.migration_plan,
        failed_ranks=unavailable_source_ranks(decision),
        epoch=epoch,
        step=step,
        recovery_group=recovery_group,
    )
    validate_recovery_context(context, param_schema)
    _validate_runtime_target_layout(target_runtime, context)
    _validate_runtime_recovery_epoch(target_runtime, context)

    source_float16_optimizer = _resolve_float16_optimizer(source_optimizer)
    source_optimizer_records = _collect_optimizer_records(source_float16_optimizer, source_records)
    local_source_tensors, local_optimizer_state_metadata = _collect_local_source_tensors(
        source_records, source_float16_optimizer, source_optimizer_records, rank, context
    )
    state_keys = _derive_recovery_state_keys(
        param_schema, tuple(local_source_tensors), group=context.recovery_group
    )
    optimizer_state_metadata = _gather_optimizer_state_metadata(
        local_optimizer_state_metadata, context=context
    )
    if retire_source:
        _retire_transfer_source(
            source_chunks, source_optimizer, source_runtime, source_records, local_source_tensors
        )
    handle = build_recovery_transfer_handle(
        context=context,
        param_schema=param_schema,
        state_keys=state_keys,
        local_source_tensors=local_source_tensors,
        optimizer_state_metadata=optimizer_state_metadata,
        rank=rank,
        device=device,
        allocate_local_targets=allocate_local_targets,
        retire_source=retire_source,
        bounded_waves=bounded_waves,
    )
    connect_recovery_peers(handle)
    return handle


def _retire_transfer_source(
    chunks: Sequence[torch.nn.Module],
    optimizer: Any,
    runtime: Any,
    records: Sequence[_LocalParameterRecord],
    sources: Mapping[RecoveryStateKey, torch.Tensor],
) -> None:
    """Make detached source shards the owners after a validated, irreversible recovery cut.

    The old modules can outlive this function in train/pretrain and hook closures.
    Rebind their tensors to empty storage, never resize storage shared with a send
    or SELF target. A failure beyond this point must terminate the chain.
    """
    old = _resolve_float16_optimizer(optimizer)
    params = [p for chunk in chunks for p in chunk.parameters()]
    if not sources or set(params) != {record.param for record in records}:
        raise RuntimeError("cannot retire a model with unmapped parameters")
    masters = [p for group in old.optimizer.param_groups for p in group["params"]]
    slots = [
        value for state in old.optimizer.state.values() for value in state.values()
        if torch.is_tensor(value) and value.ndim
    ]
    owners = set(params + masters + slots)
    storage = {t.untyped_storage().data_ptr() for t in sources.values()}
    if any(t.requires_grad or t in owners for t in sources.values()):
        raise RuntimeError("recovery sources must be detached from retired tensor objects")
    if any(t.untyped_storage().data_ptr() not in storage for t in owners):
        raise RuntimeError("cannot retire uncaptured parameter or optimizer storage")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    runtime.release_grad_sync_plan()  # Reject pending bucket work before dropping any hooks.
    _clear_old_wrapper_references(chunks)
    for chunk in chunks:
        _clear_te_weight_tensor_refs(chunk)
        for module in chunk.modules():
            if torch.is_tensor(getattr(module, "input_tensor", None)):
                module.input_tensor = None
            for name in ("embedding_activation_buffer", "grad_output_buffer"):
                buffer = getattr(module, name, None)
                if isinstance(buffer, list):
                    buffer.clear()
    with torch.no_grad():
        for tensor in owners:
            _clear_stale_parameter_references(tensor)
            tensor.set_(tensor.new_empty(0))
    old.optimizer.state.clear()
    old.optimizer.param_groups.clear()
    old.float16_groups.clear()
    old.fp32_from_float16_groups.clear()
    old.fp32_from_fp32_groups.clear()
    for owner in (optimizer, old):
        if hasattr(owner, "model_chunks"):
            owner.model_chunks = []


def wrap_recovered_model(
    handle: RecoveryTransferHandle,
    raw_chunks: list[torch.nn.Module],
    specs: Sequence[DDPBuildSpec],
    *,
    target_runtime: Any,
) -> list[torch.nn.Module]:
    """Bind migrated BF16 weights before creating the chain's only DDP and optimizer."""
    if not handle._wait_complete or not handle.retire_source or handle.local_source_tensors:
        raise RuntimeError("direct installation requires a drained, retired transfer")
    if not specs or any(spec.ddp_config.use_distributed_optimizer for spec in specs):
        raise ValueError("direct installation requires non-distributed optimizer DDP")
    if any(_is_ddp_like_wrapper(chunk) for chunk in raw_chunks):
        raise ValueError("bind recovered weights before DDP construction")
    records = _validated_target_records(handle, raw_chunks, target_runtime)
    if not records or {r.param for r in records} != {p for c in raw_chunks for p in c.parameters()}:
        raise ValueError("incomplete recovery parameter mapping")
    params = _replace_local_model_parameters(
        records, handle.local_targets, handle.param_schema, handle.context, handle.rank
    )
    # Drop the temporary model weights before DDP allocates the FP32 gradient buffer.
    del records
    for semantic, param in params.items():
        if param.requires_grad and param.dtype == torch.bfloat16:
            key = _state_key(semantic, RecoveryStateKind.MASTER, torch.float32)
            if key not in handle.local_targets:
                raise ValueError(f"missing recovered FP32 master for {semantic}")
            param._nu_recovered_master = handle.local_targets[key]
    wrapped, _ = _rebuild_ddp_wrappers(raw_chunks, specs)
    return wrapped


def _validated_target_records(handle, raw_chunks, runtime):
    _validate_runtime_target_layout(runtime, handle.context)
    _validate_runtime_recovery_epoch(runtime, handle.context)
    records = _collect_local_parameter_records(
        raw_chunks, semantic_id_for_param_name=_resolve_semantic_id_for_param_name(None, runtime=runtime)
    )
    _validate_recovered_tensor_keys(handle.local_targets)
    _validate_recovered_tensor_coverage(
        handle.local_targets, records, handle.state_keys, handle.rank, handle.param_schema, handle.context
    )
    return records


def land_recovered_model_optimizer(
    handle: RecoveryTransferHandle,
    target_model: list[torch.nn.Module] | torch.nn.Module,
    target_optimizer: Any,
    *,
    target_runtime: Any | None = None,
    prebound: bool = False,
) -> tuple[list[torch.nn.Module], RecoveryReport]:
    """Land a completed transfer into one damaged rank's target objects."""

    if not handle._wait_complete:
        raise RuntimeError("recovery transfer must complete successfully before landing")
    target_chunks = _as_model_list(target_model)
    target_raw_chunks = [_unwrap_ddp_wrapped_model_chunk(chunk) for chunk in target_chunks]
    target_records = _validated_target_records(handle, target_raw_chunks, target_runtime)
    target_float16_optimizer = _resolve_float16_optimizer(target_optimizer)
    target_optimizer_records = _collect_optimizer_records(target_float16_optimizer, target_records)
    if prebound:
        new_params_by_semantic = {r.semantic_id: r.param for r in target_records}
        for semantic, param in new_params_by_semantic.items():
            key = _model_state_key(handle.local_targets, semantic)
            if not param.is_set_to(handle.local_targets[key]):
                raise RuntimeError(f"DDP lost the recovered model shard for {semantic}")
            if param.requires_grad and param.dtype == torch.bfloat16:
                master = _state_key(semantic, RecoveryStateKind.MASTER, torch.float32)
                if (
                    semantic not in target_optimizer_records
                    or hasattr(param, "_nu_recovered_master")
                    or not param.main_param.is_set_to(handle.local_targets[master])
                ):
                    raise RuntimeError(f"optimizer lost the recovered master shard for {semantic}")
    else:
        target_ddp_build_specs = _derive_ddp_build_specs(target_chunks, runtime=target_runtime)
        old_param_ids = {id(record.param) for record in target_records}
        new_params_by_semantic = _replace_local_model_parameters(
            target_records, handle.local_targets, handle.param_schema, handle.context, handle.rank
        )
    rebuilt_optimizer_states = _rebuild_float16_optimizer(
        target_float16_optimizer,
        target_optimizer_records,
        new_params_by_semantic,
        handle.local_targets,
        handle.optimizer_state_metadata,
    )
    if prebound:
        rebuilt_model = target_chunks
        rebuilt_buckets = sum(
            len(chunk.bucket_groups) + len(getattr(chunk, "expert_parallel_bucket_groups", ()))
            for chunk in target_chunks
        )
    else:
        _clear_old_wrapper_references(target_chunks)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        rebuilt_model, rebuilt_buckets = _rebuild_ddp_wrappers(
            target_raw_chunks, target_ddp_build_specs
        )
        _assert_no_stale_references(target_float16_optimizer, rebuilt_model, old_param_ids)

    return rebuilt_model, RecoveryReport(
        bytes_moved=handle.report.bytes_moved,
        chunks_moved=handle.report.chunks_moved,
        rebuilt_params=len(new_params_by_semantic),
        rebuilt_buckets=rebuilt_buckets,
        rebuilt_optimizer_states=rebuilt_optimizer_states,
    )


def _as_model_list(model: list[torch.nn.Module] | torch.nn.Module) -> list[torch.nn.Module]:
    return list(model) if isinstance(model, list) else [model]


def _unwrap_ddp_wrapped_model_chunk(model_chunk: torch.nn.Module) -> torch.nn.Module:
    if _is_ddp_like_wrapper(model_chunk):
        return model_chunk.module
    return model_chunk


def release_retired_state(
    retired: Sequence[torch.nn.Module],
    live: Sequence[torch.nn.Module],
    source_optimizer: Any,
    target_optimizer: Any,
) -> None:
    """Release a replaced replica after all transfers and target validation.

    Clear owning references only. Never resize a storage, since a live view
    may still own it. An unchanged replica must not enter this path.
    """
    old = _resolve_float16_optimizer(source_optimizer)
    new = _resolve_float16_optimizer(target_optimizer)
    if (old is new or old.optimizer is new.optimizer
            or old.optimizer.state is new.optimizer.state
            or old.optimizer.param_groups is new.optimizer.param_groups):
        raise RuntimeError("refusing to release the active optimizer")
    live_ids = {id(p) for chunk in live for p in chunk.parameters()}
    if any(id(p) in live_ids for chunk in retired for p in chunk.parameters()):
        raise RuntimeError("refusing to release active model parameters")

    _clear_old_wrapper_references(retired)
    for chunk in retired:
        for param in chunk.parameters():
            _clear_stale_parameter_references(param)
    old.optimizer.state.clear()
    old.optimizer.param_groups.clear()
    old.float16_groups.clear()
    old.fp32_from_float16_groups.clear()
    old.fp32_from_fp32_groups.clear()
    for owner in (source_optimizer, old):
        if hasattr(owner, "model_chunks"):
            # Some optimizers point at the same list updated by train in place.
            owner.model_chunks = []


def _clear_old_wrapper_references(model_chunks: Sequence[torch.nn.Module]) -> None:
    """Drop DDP-owned references before old wrappers are discarded."""

    for model_chunk in model_chunks:
        current = model_chunk
        seen: set[int] = set()
        while _is_ddp_like_wrapper(current) and id(current) not in seen:
            seen.add(id(current))
            _clear_ddp_like_wrapper(current)
            current = current.module


def _is_ddp_like_wrapper(module: Any) -> bool:
    return hasattr(module, "module") and (
        hasattr(module, "ddp_config")
        or hasattr(module, "bucket_groups")
        or hasattr(module, "expert_parallel_bucket_groups")
    )


def _clear_ddp_like_wrapper(wrapper: torch.nn.Module) -> None:
    for bucket_group in tuple(getattr(wrapper, "bucket_groups", ())) + tuple(
        getattr(wrapper, "expert_parallel_bucket_groups", ())
    ):
        _clear_bucket_group_references(bucket_group)

    forward_hook_handles = getattr(wrapper, "remove_forward_pre_hook_handles", None)
    if isinstance(forward_hook_handles, dict):
        for handle in list(forward_hook_handles.values()):
            if handle is not None and hasattr(handle, "remove"):
                handle.remove()
        forward_hook_handles.clear()

    for attr in (
        "buffers",
        "expert_parallel_buffers",
        "bucket_groups",
        "expert_parallel_bucket_groups",
        "params_with_grad",
        "grad_accs",
    ):
        if hasattr(wrapper, attr):
            setattr(wrapper, attr, [])

    for attr in ("param_to_bucket_group",):
        if hasattr(wrapper, attr):
            setattr(wrapper, attr, {})

    if hasattr(wrapper, "full_param_layout"):
        wrapper.full_param_layout = None


def _clear_bucket_group_references(bucket_group: Any) -> None:
    for bucket in tuple(getattr(bucket_group, "buckets", ())):
        if hasattr(bucket, "params_list"):
            bucket.params_list = []
        if hasattr(bucket, "param_to_index"):
            bucket.param_to_index = {}
    if hasattr(bucket_group, "buckets"):
        bucket_group.buckets = []
    for attr in (
        "presync_hook",
        "postsync_hook",
        "grad_reduce_handle",
        "param_gather_handle",
        "next_param_gather_bucket_group",
        "previous_grad_reduce_bucket_group",
    ):
        if hasattr(bucket_group, attr):
            setattr(bucket_group, attr, None)


def _resolve_semantic_id_for_param_name(
    semantic_id_for_param_name: Callable[[str], ParameterSemanticId | None] | None,
    *,
    runtime: Any | None,
) -> Callable[[str], ParameterSemanticId | None] | None:
    if semantic_id_for_param_name is not None:
        return semantic_id_for_param_name
    runtime_mapper = getattr(runtime, "_semantic_id_for_param_name", None)
    if runtime_mapper is not None:
        return runtime_mapper
    return None


def _collect_local_parameter_records(
    raw_chunks: Sequence[torch.nn.Module],
    *,
    semantic_id_for_param_name: Callable[[str], ParameterSemanticId | None] | None,
) -> list[_LocalParameterRecord]:
    mapper = semantic_id_for_param_name or semantic_id_for_dense_gpt_parameter_name
    records: list[_LocalParameterRecord] = []
    seen: set[ParameterSemanticId] = set()
    for raw_chunk in raw_chunks:
        modules = dict(raw_chunk.named_modules())
        for qualified_name, param in raw_chunk.named_parameters():
            semantic_id = mapper(qualified_name)
            if semantic_id is None:
                continue
            if semantic_id in seen:
                raise ValueError(f"duplicate local parameter semantic id {semantic_id}")
            module_name, _, leaf_name = qualified_name.rpartition(".")
            module = modules[module_name] if module_name else raw_chunk
            records.append(
                _LocalParameterRecord(
                    semantic_id=semantic_id,
                    module=module,
                    qualified_name=qualified_name,
                    leaf_name=leaf_name,
                    param=param,
                )
            )
            seen.add(semantic_id)
    return sorted(records, key=lambda record: record.semantic_id)


def _derive_param_schema(
    old_layout: NonuniformParallelLayout, rank: int, local_records: Sequence[_LocalParameterRecord]
) -> dict[ParameterSemanticId, ParameterSpec]:
    try:
        old_stage_rank = old_layout.stage_rank(rank)
    except ValueError as exc:
        raise ValueError("param_schema is required on ranks absent from the old layout") from exc

    schema: dict[ParameterSemanticId, ParameterSpec] = {}
    for record in local_records:
        param = record.param
        partition_dim = int(getattr(param, "partition_dim", -1))
        partition_stride = int(getattr(param, "partition_stride", 1))
        is_tensor_parallel = getattr(param, "tensor_model_parallel", False) and partition_dim >= 0
        local_shape = tuple(param.data.shape)
        if is_tensor_parallel:
            logical_axis = local_shape[partition_dim] * old_stage_rank.local_tp_size
            logical_shape = (
                local_shape[:partition_dim] + (logical_axis,) + local_shape[partition_dim + 1 :]
            )
            schema[record.semantic_id] = ParameterSpec(
                partition_dim=partition_dim,
                partition_stride=partition_stride,
                logical_shape=logical_shape,
            )
        else:
            schema[record.semantic_id] = ParameterSpec(
                partition_dim=None, partition_stride=1, logical_shape=local_shape
            )
    return schema


def _gather_param_schema(
    local_schema: Mapping[ParameterSemanticId, ParameterSpec], *, group: Any | None = None
) -> dict[ParameterSemanticId, ParameterSpec]:
    """Gather per-rank parameter specs into one globally consistent schema."""

    if not dist.is_initialized():
        return dict(local_schema)
    gathered = _all_gather_objects(dict(local_schema), group=group)
    merged: dict[ParameterSemanticId, ParameterSpec] = {}
    for rank, rank_schema in enumerate(gathered):
        for semantic_id, spec in rank_schema.items():
            prior = merged.get(semantic_id)
            if prior is not None and prior != spec:
                raise ValueError(
                    f"inconsistent nonuniform parallel recovery ParameterSpec for {semantic_id}: "
                    f"{prior} vs {spec} from rank {rank}"
                )
            merged[semantic_id] = spec
    if not merged:
        raise ValueError(
            "nonuniform parallel recovery could not derive any parameter schema entries"
        )
    return merged


def _gather_recovery_state_keys(
    local_state_keys: Sequence[RecoveryStateKey], *, group: Any | None = None
) -> tuple[RecoveryStateKey, ...]:
    """Gather available state kinds/dtypes so every rank executes one schedule."""

    if not dist.is_initialized():
        return tuple(sorted(local_state_keys))
    gathered = _all_gather_objects(tuple(local_state_keys), group=group)
    merged = {key for rank_keys in gathered for key in rank_keys}
    if not merged:
        raise ValueError("nonuniform parallel recovery could not derive any state tensor keys")
    return tuple(sorted(merged))


def _derive_recovery_state_keys(
    param_schema: Mapping[ParameterSemanticId, ParameterSpec],
    local_state_keys: Sequence[RecoveryStateKey],
    *,
    group: Any | None = None,
) -> tuple[RecoveryStateKey, ...]:
    """Derive the global state schedule from schema and observed state dtypes."""

    observed = _gather_recovery_state_keys(local_state_keys, group=group)
    model_dtype_by_semantic: dict[ParameterSemanticId, set[torch.dtype]] = {}
    optimizer_keys_by_semantic: dict[ParameterSemanticId, set[RecoveryStateKey]] = {}
    for key in observed:
        if key.semantic_id not in param_schema:
            raise ValueError(
                f"nonuniform parallel recovery observed state key absent from schema: {key}"
            )
        if key.state_kind == RecoveryStateKind.MODEL:
            model_dtype_by_semantic.setdefault(key.semantic_id, set()).add(key.dtype)
        else:
            optimizer_keys_by_semantic.setdefault(key.semantic_id, set()).add(key)

    state_keys: set[RecoveryStateKey] = set()
    for semantic_id in param_schema:
        model_dtypes = model_dtype_by_semantic.get(semantic_id, set())
        if len(model_dtypes) != 1:
            raise ValueError(
                "nonuniform parallel recovery requires exactly one globally observed model dtype "
                f"for {semantic_id}, got {sorted(str(dtype) for dtype in model_dtypes)}"
            )
        state_keys.add(
            RecoveryStateKey(semantic_id, RecoveryStateKind.MODEL, next(iter(model_dtypes)))
        )
        state_keys.update(optimizer_keys_by_semantic.get(semantic_id, set()))
    return tuple(sorted(state_keys))


def _all_gather_objects(value: Any, *, group: Any | None = None) -> list[Any]:
    gathered: list[Any] = [None for _ in range(dist.get_world_size(group=group))]
    dist.all_gather_object(gathered, value, group=group)
    return gathered


def _derive_ddp_build_specs(
    model_chunks: Sequence[torch.nn.Module], *, runtime: Any | None
) -> list[DDPBuildSpec] | None:
    """Build recovery DDP specs from the wrappers currently installed on model chunks."""

    specs: list[DDPBuildSpec] = []
    saw_wrapped_chunk = False
    pg_collection = getattr(runtime, "pg_collection", None) if runtime is not None else None
    for model_chunk in model_chunks:
        ddp_config = getattr(model_chunk, "ddp_config", None)
        config = getattr(model_chunk, "config", None)
        if ddp_config is None or config is None:
            specs.append(None)
            continue
        saw_wrapped_chunk = True
        disable_bucketing = _ddp_rebuild_should_disable_bucketing(model_chunk)
        specs.append(
            DDPBuildSpec(
                config=config,
                ddp_config=ddp_config,
                disable_bucketing=disable_bucketing,
                pg_collection=pg_collection,
                wrapper_cls=type(model_chunk),
            )
        )
    if not saw_wrapped_chunk:
        return None
    if any(spec is None for spec in specs):
        raise ValueError(
            "nonuniform parallel recovery cannot rebuild a mixed wrapped/unwrapped model list"
        )
    return specs


def _ddp_rebuild_should_disable_bucketing(model_chunk: torch.nn.Module) -> bool:
    bucket_groups = tuple(getattr(model_chunk, "bucket_groups", ()))
    expert_bucket_groups = tuple(getattr(model_chunk, "expert_parallel_bucket_groups", ()))
    return len(bucket_groups) + len(expert_bucket_groups) <= 1


def _resolve_float16_optimizer(optimizer: Any) -> Float16OptimizerWithFloat16Params:
    if type(optimizer) is Float16OptimizerWithFloat16Params:
        return optimizer
    if isinstance(optimizer, ChainedOptimizer):
        children = list(getattr(optimizer, "chained_optimizers", ()))
        if len(children) == 1 and type(children[0]) is Float16OptimizerWithFloat16Params:
            return children[0]
    raise TypeError(
        "nonuniform parallel recovery requires Float16OptimizerWithFloat16Params, or a "
        "single-child ChainedOptimizer containing exactly Float16OptimizerWithFloat16Params"
    )


def _state_key(
    semantic_id: ParameterSemanticId,
    kind: RecoveryStateKind | str,
    dtype: torch.dtype,
    state_name: str | None = None,
) -> RecoveryStateKey:
    return RecoveryStateKey(semantic_id, kind, dtype, state_name)


def _model_state_key(
    local_recovered_tensors: Mapping[RecoveryStateKey, torch.Tensor],
    semantic_id: ParameterSemanticId,
) -> RecoveryStateKey:
    matches = [
        key
        for key in local_recovered_tensors
        if key.semantic_id == semantic_id and key.state_kind == RecoveryStateKind.MODEL
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one recovered model tensor for {semantic_id}, got {len(matches)}"
        )
    return matches[0]


def _optimizer_state_key(
    local_recovered_tensors: Mapping[RecoveryStateKey, torch.Tensor],
    semantic_id: ParameterSemanticId,
    kind: RecoveryStateKind,
) -> RecoveryStateKey | None:
    matches = [
        key
        for key in local_recovered_tensors
        if key.semantic_id == semantic_id and key.state_kind == kind
    ]
    if len(matches) > 1:
        raise ValueError(f"found multiple recovered {kind.value} tensors for {semantic_id}")
    return matches[0] if matches else None


def _copy_public_tensor_metadata(destination: torch.Tensor, source: torch.Tensor) -> None:
    tensor_parallel.copy_tensor_model_parallel_attributes(destination, source)
    copy_optimizer_param_metadata(destination, source)
    for name, value in vars(source).items():
        if name in {
            "grad",
            "main_grad",
            "main_grad_copy_in_grad_buffer",
            "main_param",
            "grad_added_to_main_grad",
        }:
            continue
        if name.startswith("_"):
            continue
        if hasattr(destination, name):
            continue
        try:
            setattr(destination, name, value)
        except Exception:
            pass


def _clear_stale_parameter_references(param: torch.nn.Parameter) -> None:
    param.grad = None
    for attr in ("main_grad", "main_grad_copy_in_grad_buffer", "main_param"):
        if hasattr(param, attr):
            setattr(param, attr, None)


def _clear_te_weight_tensor_refs(module: torch.nn.Module) -> None:
    for submodule in module.modules():
        if hasattr(submodule, "weight_tensor"):
            submodule.weight_tensor = None


def _replace_local_model_parameters(
    local_records: Sequence[_LocalParameterRecord],
    local_recovered_tensors: Mapping[RecoveryStateKey, torch.Tensor],
    param_schema: Mapping[ParameterSemanticId, ParameterSpec],
    context: RecoveryContext,
    rank: int,
) -> dict[ParameterSemanticId, torch.nn.Parameter]:
    new_params_by_semantic: dict[ParameterSemanticId, torch.nn.Parameter] = {}
    new_index = build_ownership_index(context.new_layout, param_schema)
    for record in local_records:
        model_key = _model_state_key(local_recovered_tensors, record.semantic_id)
        recovered = local_recovered_tensors[model_key]
        if recovered.dtype != model_key.dtype:
            raise ValueError(
                f"recovered model tensor dtype {recovered.dtype} does not match "
                f"key {model_key.dtype}"
            )
        entry = new_index.get((record.semantic_id, rank))
        if entry is None:
            raise ValueError(f"rank {rank} does not own recovered parameter {record.semantic_id}")
        expected_shape = local_shard_shape(param_schema[record.semantic_id], entry)
        if tuple(recovered.shape) != expected_shape:
            raise ValueError(
                f"recovered model tensor for {record.semantic_id} has shape "
                f"{tuple(recovered.shape)}, expected {expected_shape}"
            )
        new_param = torch.nn.Parameter(recovered.detach(), requires_grad=record.param.requires_grad)
        _copy_public_tensor_metadata(new_param, record.param)
        _clear_stale_parameter_references(record.param)
        record.module._parameters[record.leaf_name] = new_param
        _clear_te_weight_tensor_refs(record.module)
        new_params_by_semantic[record.semantic_id] = new_param
    return new_params_by_semantic


def _collect_optimizer_records(
    optimizer: Float16OptimizerWithFloat16Params, local_records: Sequence[_LocalParameterRecord]
) -> dict[ParameterSemanticId, _OptimizerParamRecord]:
    record_by_param = {record.param: record for record in local_records}
    records: dict[ParameterSemanticId, _OptimizerParamRecord] = {}
    for group_index, model_group in enumerate(optimizer.float16_groups):
        for model_param, main_param in zip(
            model_group, optimizer.fp32_from_float16_groups[group_index]
        ):
            record = record_by_param.get(model_param)
            if record is None:
                continue
            records[record.semantic_id] = _OptimizerParamRecord(
                group_index=group_index,
                is_float16_model_param=True,
                main_param_dtype=main_param.dtype,
            )
    for group_index, fp32_group in enumerate(optimizer.fp32_from_fp32_groups):
        for model_param in fp32_group:
            record = record_by_param.get(model_param)
            if record is None:
                continue
            records[record.semantic_id] = _OptimizerParamRecord(
                group_index=group_index,
                is_float16_model_param=False,
                main_param_dtype=model_param.dtype,
            )
    return records


def _collect_local_source_tensors(
    local_records: Sequence[_LocalParameterRecord],
    optimizer: Float16OptimizerWithFloat16Params,
    optimizer_records: Mapping[ParameterSemanticId, _OptimizerParamRecord],
    rank: int,
    context: RecoveryContext,
) -> tuple[dict[RecoveryStateKey, torch.Tensor], dict[ParameterSemanticId, dict[str, Any]]]:
    if rank not in context.old_layout.active_ranks or rank in context.failed_ranks:
        return {}, {}
    local_source_tensors: dict[RecoveryStateKey, torch.Tensor] = {}
    local_optimizer_state_metadata: dict[ParameterSemanticId, dict[str, Any]] = {}
    for record in local_records:
        param = record.param
        local_source_tensors[
            _state_key(record.semantic_id, RecoveryStateKind.MODEL, param.dtype)
        ] = param.detach()
        optimizer_record = optimizer_records.get(record.semantic_id)
        if optimizer_record is None:
            continue
        param_group = optimizer.optimizer.param_groups[optimizer_record.group_index]
        for group_state_name in _OPTIMIZER_PARAM_GROUP_METADATA_KEYS:
            if group_state_name in param_group:
                local_optimizer_state_metadata.setdefault(record.semantic_id, {})[
                    _optimizer_param_group_metadata_name(group_state_name)
                ] = _clone_optimizer_state_metadata(param_group[group_state_name])
        main_param = _main_param_for_record(optimizer, optimizer_record, param)
        local_source_tensors[
            _state_key(record.semantic_id, RecoveryStateKind.MASTER, main_param.dtype)
        ] = main_param.detach()
        state = optimizer.optimizer.state.get(main_param, {})
        for state_name, state_value in state.items():
            if torch.is_tensor(state_value) and state_value.ndim > 0:
                if tuple(state_value.shape) != tuple(main_param.shape):
                    raise ValueError(
                        "nonuniform parallel recovery cannot infer a target shard for "
                        "optimizer state "
                        f"{state_name!r} of {record.semantic_id}: state shape "
                        f"{tuple(state_value.shape)} does not match parameter shape "
                        f"{tuple(main_param.shape)}"
                    )
                local_source_tensors[
                    _state_key(
                        record.semantic_id, _OPTIMIZER_STATE_KIND, state_value.dtype, state_name
                    )
                ] = state_value.detach()
            else:
                local_optimizer_state_metadata.setdefault(record.semantic_id, {})[state_name] = (
                    _clone_optimizer_state_metadata(state_value)
                )
    return local_source_tensors, local_optimizer_state_metadata


def _clone_optimizer_state_metadata(value: Any) -> Any:
    if torch.is_tensor(value):
        if value.ndim != 0:
            raise ValueError("optimizer state metadata cannot contain a non-scalar tensor")
        return value.detach().cpu().clone()
    if isinstance(value, Mapping):
        raise ValueError("optimizer state metadata cannot contain nested mappings")
    if isinstance(value, (list, tuple, set)):
        raise ValueError("optimizer state metadata cannot contain nested containers")
    try:
        return copy.deepcopy(value)
    except Exception as exc:
        raise ValueError(f"optimizer state metadata {value!r} cannot be copied") from exc


def _gather_optimizer_state_metadata(
    local_metadata: Mapping[ParameterSemanticId, Mapping[str, Any]], *, context: RecoveryContext
) -> dict[ParameterSemanticId, dict[str, Any]]:
    """Require replica-consistent scalar/non-tensor optimizer state before recovery."""

    if dist.is_initialized() and context.recovery_group is None:
        # A default-world gather after a fault either hangs on the dead rank
        # or yields group-relative indices that are not logical ranks — the
        # retired dead-rank filter indexed them as logical ranks. Never
        # supportable; fail loudly instead.
        raise ValueError(
            "optimizer-state metadata gather requires the rebuilt recovery "
            "group when torch.distributed is initialized "
            "(recovery_group is None)"
        )
    gathered = (
        _all_gather_objects(dict(local_metadata), group=context.recovery_group)
        if dist.is_initialized()
        else [dict(local_metadata)]
    )
    merged: dict[ParameterSemanticId, dict[str, Any]] = {}
    for rank_metadata in gathered:
        for semantic_id, states in rank_metadata.items():
            target_states = merged.setdefault(semantic_id, {})
            for state_name, value in states.items():
                prior = target_states.get(state_name)
                if state_name in target_states and not _optimizer_state_metadata_equal(
                    prior, value
                ):
                    raise ValueError(
                        "nonuniform parallel recovery requires replica-consistent optimizer "
                        "state metadata for "
                        f"{semantic_id} state {state_name!r}"
                    )
                target_states[state_name] = _clone_optimizer_state_metadata(value)
    return merged


def _optimizer_state_metadata_equal(left: Any, right: Any) -> bool:
    if torch.is_tensor(left) or torch.is_tensor(right):
        return (
            torch.is_tensor(left)
            and torch.is_tensor(right)
            and left.dtype == right.dtype
            and tuple(left.shape) == tuple(right.shape)
            and torch.equal(left, right)
        )
    return type(left) is type(right) and left == right


def _main_param_for_record(
    optimizer: Float16OptimizerWithFloat16Params,
    optimizer_record: _OptimizerParamRecord,
    model_param: torch.nn.Parameter,
) -> torch.nn.Parameter:
    if optimizer_record.is_float16_model_param:
        group = optimizer.float16_groups[optimizer_record.group_index]
        index = next(idx for idx, param in enumerate(group) if param is model_param)
        return optimizer.fp32_from_float16_groups[optimizer_record.group_index][index]
    return model_param


def _validate_recovered_tensor_keys(
    local_recovered_tensors: Mapping[RecoveryStateKey, torch.Tensor]
) -> None:
    for key, tensor in local_recovered_tensors.items():
        if tensor.dtype != key.dtype:
            raise ValueError(
                f"recovered tensor dtype {tensor.dtype} does not match state key {key.dtype}"
            )


def _validate_recovered_tensor_coverage(
    local_recovered_tensors: Mapping[RecoveryStateKey, torch.Tensor],
    target_records: Sequence[_LocalParameterRecord],
    state_keys: Sequence[RecoveryStateKey],
    rank: int,
    param_schema: Mapping[ParameterSemanticId, ParameterSpec],
    context: RecoveryContext,
) -> None:
    expected_semantics = {record.semantic_id for record in target_records}
    expected_keys = {key for key in state_keys if key.semantic_id in expected_semantics}
    actual_keys = set(local_recovered_tensors)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        unexpected = sorted(actual_keys - expected_keys)
        raise ValueError(
            f"recovered tensor key coverage mismatch on rank {rank}: "
            f"missing={missing} unexpected={unexpected}"
        )
    new_index = build_ownership_index(context.new_layout, param_schema)
    for key, tensor in local_recovered_tensors.items():
        entry = new_index[(key.semantic_id, rank)]
        expected_shape = local_shard_shape(param_schema[key.semantic_id], entry)
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"recovered tensor for {key} has shape {tuple(tensor.shape)}, "
                f"expected {expected_shape}"
            )


def _rebuild_float16_optimizer(
    optimizer: Float16OptimizerWithFloat16Params,
    optimizer_records: Mapping[ParameterSemanticId, _OptimizerParamRecord],
    new_params_by_semantic: Mapping[ParameterSemanticId, torch.nn.Parameter],
    local_recovered_tensors: Mapping[RecoveryStateKey, torch.Tensor],
    optimizer_state_metadata: Mapping[ParameterSemanticId, Mapping[str, Any]],
) -> int:
    new_float16_groups: list[list[torch.nn.Parameter]] = [[] for _ in optimizer.float16_groups]
    new_fp32_from_float16_groups: list[list[torch.nn.Parameter]] = [
        [] for _ in optimizer.fp32_from_float16_groups
    ]
    new_fp32_from_fp32_groups: list[list[torch.nn.Parameter]] = [
        [] for _ in optimizer.fp32_from_fp32_groups
    ]
    new_param_groups = [
        {key: value for key, value in group.items() if key != "params"}
        for group in optimizer.optimizer.param_groups
    ]
    for group in new_param_groups:
        group["params"] = []
    new_optimizer_state: dict[torch.nn.Parameter, dict[str, Any]] = {}
    rebuilt_states = 0
    optimizer.float16_groups = new_float16_groups
    optimizer.fp32_from_float16_groups = new_fp32_from_float16_groups
    optimizer.fp32_from_fp32_groups = new_fp32_from_fp32_groups
    optimizer.optimizer.param_groups[:] = new_param_groups
    optimizer.optimizer.state.clear()

    for semantic_id, new_model_param in sorted(new_params_by_semantic.items()):
        optimizer_record = optimizer_records.get(semantic_id)
        if optimizer_record is None:
            continue
        master_key = _optimizer_state_key(
            local_recovered_tensors, semantic_id, RecoveryStateKind.MASTER
        )
        if master_key is None:
            raise ValueError(f"missing recovered master parameter for {semantic_id}")
        master_value = local_recovered_tensors[master_key].detach()
        rebuilt_states += 1

        if optimizer_record.is_float16_model_param:
            main_tensor = master_value
            if main_tensor.dtype != optimizer_record.main_param_dtype:
                main_tensor = main_tensor.to(dtype=optimizer_record.main_param_dtype)
            main_param = torch.nn.Parameter(main_tensor, requires_grad=True)
            tensor_parallel.copy_tensor_model_parallel_attributes(main_param, new_model_param)
            copy_optimizer_param_metadata(main_param, new_model_param)
            new_model_param.main_param = main_param
            new_float16_groups[optimizer_record.group_index].append(new_model_param)
            new_fp32_from_float16_groups[optimizer_record.group_index].append(main_param)
            optimizer_param = main_param
        else:
            with torch.no_grad():
                new_model_param.data.copy_(master_value.to(dtype=new_model_param.dtype))
            new_fp32_from_fp32_groups[optimizer_record.group_index].append(new_model_param)
            optimizer_param = new_model_param

        new_param_groups[optimizer_record.group_index]["params"].append(optimizer_param)
        _restore_optimizer_param_group_metadata(
            new_param_groups[optimizer_record.group_index],
            optimizer_state_metadata.get(semantic_id, {}),
            device=optimizer_param.device,
        )
        state = _build_optimizer_state(
            semantic_id,
            optimizer_param,
            local_recovered_tensors,
            optimizer_state_metadata.get(semantic_id, {}),
        )
        if state:
            new_optimizer_state[optimizer_param] = state
            rebuilt_states += len(state)

    optimizer.optimizer.state.update(new_optimizer_state)
    return rebuilt_states


def _build_optimizer_state(
    semantic_id: ParameterSemanticId,
    optimizer_param: torch.nn.Parameter,
    local_recovered_tensors: Mapping[RecoveryStateKey, torch.Tensor],
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    state = {
        state_name: _restore_optimizer_state_metadata(value, optimizer_param.device)
        for state_name, value in metadata.items()
        if not _is_optimizer_param_group_metadata_name(state_name)
    }
    for key, value in local_recovered_tensors.items():
        if key.semantic_id != semantic_id:
            continue
        if key.state_kind == _OPTIMIZER_STATE_KIND:
            state_name = key.state_name
            if state_name is None:
                raise ValueError(f"recovered optimizer state for {semantic_id} is missing its name")
        elif key.state_kind in {RecoveryStateKind.EXP_AVG, RecoveryStateKind.EXP_AVG_SQ}:
            state_name = key.state_kind.value
        else:
            continue
        if tuple(value.shape) != tuple(optimizer_param.shape):
            raise ValueError(
                f"recovered {state_name} for {semantic_id} has shape "
                f"{tuple(value.shape)}, expected {tuple(optimizer_param.shape)}"
            )
        if state_name in state:
            raise ValueError(
                f"duplicate recovered optimizer state {state_name!r} for {semantic_id}"
            )
        state[state_name] = value.detach()
    return state


def _optimizer_param_group_metadata_name(state_name: str) -> str:
    return f"{_OPTIMIZER_PARAM_GROUP_METADATA_PREFIX}{state_name}"


def _is_optimizer_param_group_metadata_name(state_name: str) -> bool:
    return state_name.startswith(_OPTIMIZER_PARAM_GROUP_METADATA_PREFIX)


def _restore_optimizer_param_group_metadata(
    param_group: dict[str, Any], metadata: Mapping[str, Any], *, device: torch.device
) -> None:
    for metadata_name, value in metadata.items():
        if not _is_optimizer_param_group_metadata_name(metadata_name):
            continue
        group_state_name = metadata_name.removeprefix(_OPTIMIZER_PARAM_GROUP_METADATA_PREFIX)
        restored = _restore_optimizer_state_metadata(value, device)
        if group_state_name in param_group and not _optimizer_state_metadata_equal(
            param_group[group_state_name], restored
        ):
            raise ValueError(
                "nonuniform parallel recovery requires replica-consistent optimizer "
                "param group metadata "
                f"for state {group_state_name!r}"
            )
        param_group[group_state_name] = restored


def _restore_optimizer_state_metadata(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device=device)
    return copy.deepcopy(value)


def _normalize_ddp_build_specs(
    ddp_build_specs: DDPBuildSpec | Sequence[DDPBuildSpec] | None, count: int
) -> list[DDPBuildSpec] | None:
    if ddp_build_specs is None:
        return None
    if isinstance(ddp_build_specs, DDPBuildSpec):
        specs = [ddp_build_specs]
    else:
        specs = list(ddp_build_specs)
    if len(specs) != count:
        raise ValueError(f"expected {count} DDP build specs, got {len(specs)}")
    return specs


def _rebuild_ddp_wrappers(
    raw_chunks: Sequence[torch.nn.Module],
    ddp_build_specs: DDPBuildSpec | Sequence[DDPBuildSpec] | None,
) -> tuple[list[torch.nn.Module], int]:
    specs = _normalize_ddp_build_specs(ddp_build_specs, len(raw_chunks))
    if specs is None:
        return list(raw_chunks), 0
    rebuilt: list[torch.nn.Module] = []
    rebuilt_buckets = 0
    for raw_chunk, spec in zip(raw_chunks, specs):
        wrapper_cls = spec.wrapper_cls or DistributedDataParallel
        ddp = wrapper_cls(
            spec.config,
            spec.ddp_config,
            raw_chunk,
            disable_bucketing=spec.disable_bucketing,
            pg_collection=spec.pg_collection,
            full_param_layout=spec.full_param_layout,
        )
        rebuilt.append(ddp)
        rebuilt_buckets += len(getattr(ddp, "bucket_groups", ()))
        rebuilt_buckets += len(getattr(ddp, "expert_parallel_bucket_groups", ()))
    return rebuilt, rebuilt_buckets


def _assert_no_stale_references(
    optimizer: Float16OptimizerWithFloat16Params,
    rebuilt_model: Sequence[torch.nn.Module],
    old_param_ids: set[int],
) -> None:
    for param_group in optimizer.optimizer.param_groups:
        for param in param_group["params"]:
            if id(param) in old_param_ids:
                raise RuntimeError("optimizer param group still references a stale model parameter")
    for param in optimizer.optimizer.state:
        if id(param) in old_param_ids:
            raise RuntimeError("optimizer state still references a stale model parameter")
    for model_chunk in rebuilt_model:
        for param in model_chunk.parameters():
            if id(param) in old_param_ids:
                raise RuntimeError("rebuilt model still references a stale parameter")


def _validate_runtime_recovery_epoch(runtime: Any | None, context: RecoveryContext) -> None:
    if runtime is None or not hasattr(runtime, "membership_epoch"):
        return
    membership_epoch = runtime.membership_epoch
    if membership_epoch.epoch_id != context.epoch or membership_epoch.step != context.step:
        raise RuntimeError(
            "nonuniform parallel recovery context epoch/step does not match runtime "
            "MembershipEpoch: "
            f"context=({context.epoch}, {context.step}) runtime="
            f"({membership_epoch.epoch_id}, {membership_epoch.step})"
        )


def _validate_runtime_target_layout(runtime: Any | None, context: RecoveryContext) -> None:
    """Ensure runtime-owned TP groups already describe the target layout."""

    if runtime is None:
        return
    topology = getattr(runtime, "topology", None)
    runtime_layout = getattr(topology, "layout", None)
    if runtime_layout is None:
        return
    if layout_digest(runtime_layout) != layout_digest(context.new_layout):
        raise RuntimeError(
            "nonuniform parallel recovery runtime topology does not match the target "
            "recovery layout. "
            "The default migration-plan landing path retargets module TP groups from "
            "runtime.pg_collection, so callers must install a target-layout runtime "
            "before recovering tensors."
        )
