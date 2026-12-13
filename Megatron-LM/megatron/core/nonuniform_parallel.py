"""Topology helpers for dense GPT nonuniform parallel layouts."""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from enum import Enum
from hashlib import sha256
from typing import Any

import torch
import torch.distributed as dist

from megatron.core import nonuniform_parallel_profiling, parallel_state
from megatron.core.nonuniform_parallel_layout import LogicalPipelineGroup as LogicalPipelineGroup
from megatron.core.nonuniform_parallel_layout import (
    NonuniformParallelLayout as NonuniformParallelLayout,
)
from megatron.core.nonuniform_parallel_layout import (
    NonuniformParallelTopology as NonuniformParallelTopology,
)
from megatron.core.nonuniform_parallel_layout import ParameterSemanticId as ParameterSemanticId
from megatron.core.nonuniform_parallel_layout import RankTopologyMetadata as RankTopologyMetadata
from megatron.core.nonuniform_parallel_layout import ReplicaMicrobatchPlan as ReplicaMicrobatchPlan
from megatron.core.nonuniform_parallel_layout import ReplicaPlan as ReplicaPlan
from megatron.core.nonuniform_parallel_layout import ReplicaStage as ReplicaStage
from megatron.core.nonuniform_parallel_layout import StageBoundaryLink as StageBoundaryLink
from megatron.core.nonuniform_parallel_layout import StageRank as StageRank
from megatron.core.nonuniform_parallel_layout import (
    _uniform_parallel_rank as _uniform_parallel_rank,
)
from megatron.core.nonuniform_parallel_layout import (
    build_uniform_nonuniform_parallel_layout as build_uniform_nonuniform_parallel_layout,
)
from megatron.core.nonuniform_parallel_layout import (
    load_nonuniform_parallel_layout as load_nonuniform_parallel_layout,
)
from megatron.core.nonuniform_parallel_layout import (
    semantic_id_for_dense_gpt_parameter_name as semantic_id_for_dense_gpt_parameter_name,
)
from megatron.core.nonuniform_parallel_p2p import (
    NonuniformPipelineCommunicator as NonuniformPipelineCommunicator,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.utils import get_attr_wrapped_model, get_model_config

_ACTIVE_NONUNIFORM_PARALLEL_RUNTIME: "NonuniformParallelRuntime | None" = None
_NONUNIFORM_PARALLEL_PROCESS_GROUP_CACHE: dict[tuple[str, tuple[int, ...]], Any] = {}
_RUNTIME_PROCESS_GROUP_NAMESPACE = "nonuniform-parallel-runtime"
_RESHARD_PRE_PROCESS_GROUP_NAMESPACE = "nonuniform-parallel-reshard-pre"
_RESHARD_POST_PROCESS_GROUP_NAMESPACE = "nonuniform-parallel-reshard-post"
_ACTIVE_PROCESS_GROUP_NAMESPACE = "nonuniform-parallel-active"
_BOUNDARY_PROCESS_GROUP_NAMESPACE = "nonuniform-parallel-boundary"
_NONUNIFORM_PARALLEL_RANK_MAPPING: "NonuniformParallelRankMapping | None" = None
_NONUNIFORM_PARALLEL_RENDEZVOUS_STORE: Any | None = None


def shard_range(length: int, *, tp_size: int, tp_rank: int) -> tuple[int, int]:
    """Local TP-shard slice ``[lo, hi)`` of a logical axis (C6 name split)."""

    return NonuniformParallelRuntime._rank_logical_range(length, tp_size, tp_rank)


def owner_range(length: int, *, sync_degree: int, sync_rank: int) -> tuple[int, int]:
    """Family-sync owned slice ``[lo, hi)`` of a logical axis (C6 name split)."""

    return NonuniformParallelRuntime._rank_logical_range(length, sync_degree, sync_rank)


def _env_flag(name: str) -> bool:
    """Read one boolean environment flag with the canonical truthy set."""

    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class NonuniformParallelRankMapping:
    """Map stable topology rank IDs to one epoch's contiguous c10d ranks."""

    logical_ranks: tuple[int, ...]

    def __post_init__(self) -> None:
        logical_ranks = tuple(self.logical_ranks)
        object.__setattr__(self, "logical_ranks", logical_ranks)
        if not logical_ranks:
            raise ValueError("nonuniform parallel rank mapping must contain at least one rank")
        if any(rank < 0 for rank in logical_ranks):
            raise ValueError("nonuniform parallel logical ranks must be non-negative")
        if len(set(logical_ranks)) != len(logical_ranks):
            raise ValueError("nonuniform parallel logical ranks must be unique")
        if tuple(sorted(logical_ranks)) != logical_ranks:
            raise ValueError("nonuniform parallel logical ranks must be sorted")

    @property
    def world_size(self) -> int:
        """Return the number of active distributed ranks."""

        return len(self.logical_ranks)

    def distributed_rank(self, logical_rank: int) -> int:
        """Translate a stable logical rank to its distributed rank."""

        try:
            return self.logical_ranks.index(logical_rank)
        except ValueError as exc:
            raise ValueError(
                f"logical rank {logical_rank} is not active in {self.logical_ranks}"
            ) from exc

    def logical_rank(self, distributed_rank: int) -> int:
        """Translate a distributed rank to its stable logical rank."""

        if not 0 <= distributed_rank < self.world_size:
            raise ValueError(
                f"distributed rank {distributed_rank} is outside world_size {self.world_size}"
            )
        return self.logical_ranks[distributed_rank]

    def distributed_ranks(self, logical_ranks: tuple[int, ...]) -> tuple[int, ...]:
        """Translate stable logical ranks to distributed ranks."""

        return tuple(self.distributed_rank(rank) for rank in logical_ranks)


def get_nonuniform_parallel_rank_mapping() -> NonuniformParallelRankMapping:
    """Return the current logical-to-distributed rank mapping."""

    if _NONUNIFORM_PARALLEL_RANK_MAPPING is not None:
        return _NONUNIFORM_PARALLEL_RANK_MAPPING
    if dist.is_initialized():
        try:
            world_size = dist.get_world_size()
        except RuntimeError:
            world_size = int(os.environ.get("WORLD_SIZE", "1"))
    else:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
    return NonuniformParallelRankMapping(tuple(range(world_size)))


def get_nonuniform_parallel_logical_rank(distributed_rank: int | None = None) -> int:
    """Return the stable logical rank for the current c10d rank by default."""

    if distributed_rank is None:
        if not dist.is_initialized():
            return int(os.environ.get("RANK", "0"))
        distributed_rank = dist.get_rank()
    if _NONUNIFORM_PARALLEL_RANK_MAPPING is None:
        return distributed_rank
    return get_nonuniform_parallel_rank_mapping().logical_rank(distributed_rank)


def nonuniform_parallel_distributed_rank(logical_rank: int) -> int:
    """Translate one stable logical rank to the current c10d world rank."""

    if _NONUNIFORM_PARALLEL_RANK_MAPPING is None:
        return logical_rank
    return get_nonuniform_parallel_rank_mapping().distributed_rank(logical_rank)


def nonuniform_parallel_distributed_ranks(logical_ranks: tuple[int, ...]) -> tuple[int, ...]:
    """Translate stable logical ranks to current c10d world ranks."""

    if _NONUNIFORM_PARALLEL_RANK_MAPPING is None:
        return tuple(logical_ranks)
    return get_nonuniform_parallel_rank_mapping().distributed_ranks(tuple(logical_ranks))


def set_active_nonuniform_parallel_runtime(runtime: "NonuniformParallelRuntime | None") -> None:
    """Register the active nonuniform parallel runtime for the current process."""

    global _ACTIVE_NONUNIFORM_PARALLEL_RUNTIME
    _ACTIVE_NONUNIFORM_PARALLEL_RUNTIME = runtime


def get_active_nonuniform_parallel_runtime() -> "NonuniformParallelRuntime | None":
    """Return the active nonuniform parallel runtime if one was registered."""

    return _ACTIVE_NONUNIFORM_PARALLEL_RUNTIME


def clear_nonuniform_parallel_process_group_cache() -> None:
    """Forget cached nonuniform parallel process-group handles after distributed teardown."""

    _NONUNIFORM_PARALLEL_PROCESS_GROUP_CACHE.clear()


def _destroy_cached_process_groups(
    process_groups: tuple[tuple[str, tuple[int, ...]], ...], *, ignore_errors: bool = False
) -> None:
    """Destroy and remove the specified cached process groups."""

    if dist.is_initialized():
        for key in process_groups:
            group = _NONUNIFORM_PARALLEL_PROCESS_GROUP_CACHE.get(key)
            if group is None or group is dist.GroupMember.NON_GROUP_MEMBER:
                continue
            try:
                dist.destroy_process_group(group)
            except Exception:
                if not ignore_errors:
                    raise
    for key in process_groups:
        _NONUNIFORM_PARALLEL_PROCESS_GROUP_CACHE.pop(key, None)


# Keep detached handles until the recovery thread can abort them. The subgroup
# rebuild joins the workers before it allocates replacement communicators.
_NONUNIFORM_PARALLEL_RETIRED_PROCESS_GROUPS: list = []
_NONUNIFORM_PARALLEL_RETIRED_ABORT_THREADS: set = set()
_NONUNIFORM_PARALLEL_RETIRED_ABORT_LOCK = threading.Lock()
_REUSABLE_GROUPS: dict = {}
_RETIRED_ABORT_JOIN_TIMEOUT_SECONDS = 30.0


def _detach_all_process_groups_from_registry() -> list:
    """Pop every registered PG except WORLD from torch's registry, no shutdown.

    Mirrors ``destroy_process_group``'s registry cleanup minus the backend
    shutdown: the comms stay alive (leaked) until the retired-abort pass runs.
    """

    from torch.distributed import distributed_c10d as c10d

    world = c10d._world
    detached = [
        pg
        for pg in list(world.pg_names)
        if pg is not None and pg is not c10d.GroupMember.WORLD
    ]
    for pg in detached:
        world.pg_map.pop(pg, None)
        world.pg_names.pop(pg, None)
        world.pg_group_ranks.pop(pg, None)
        world.pg_backend_config.pop(pg, None)
        world.pg_to_tag.pop(pg, None)
        world.pg_coalesce_state.pop(pg, None)
    for tag in [tag for tag, pg in world.tags_to_pg.items() if pg in detached]:
        world.tags_to_pg.pop(tag, None)
    return detached


def _abort_retired_process_groups_async() -> None:
    """Start aborting detached old-generation communicators."""

    with _NONUNIFORM_PARALLEL_RETIRED_ABORT_LOCK:
        if not _NONUNIFORM_PARALLEL_RETIRED_PROCESS_GROUPS:
            return
        retired = tuple(_NONUNIFORM_PARALLEL_RETIRED_PROCESS_GROUPS)
        _NONUNIFORM_PARALLEL_RETIRED_PROCESS_GROUPS.clear()

    device = torch.cuda.current_device() if torch.cuda.is_available() else None
    parallel = not _env_flag("NU_RECOVERY_SERIAL_ABORT")

    def _abort_one(group: Any) -> None:
        try:
            if device is not None:
                torch.cuda.set_device(device)
            group.abort()
        except Exception as exc:
            # A dead peer can make the abort itself report an error.
            print(f"nonuniform parallel retired group abort failed: {exc}", flush=True)

    def _abort_groups() -> None:
        abort_started = time.perf_counter()
        try:
            # Daemon children preserve the bounded join even if a dead peer
            # hangs in abort. A ThreadPoolExecutor would block interpreter exit.
            if parallel and len(retired) > 1:
                workers = [threading.Thread(target=_abort_one, args=(group,), daemon=True) for group in retired]
                for worker in workers:
                    worker.start()
                for worker in workers:
                    worker.join()
            else:
                for group in retired:
                    _abort_one(group)
        finally:
            print(
                "nonuniform parallel retired process-group aborts finished in "
                f"{(time.perf_counter() - abort_started) * 1e3:.1f} ms "
                f"({len(retired)} group(s), parallel={parallel})",
                flush=True,
            )
            with _NONUNIFORM_PARALLEL_RETIRED_ABORT_LOCK:
                _NONUNIFORM_PARALLEL_RETIRED_ABORT_THREADS.discard(threading.current_thread())

    thread = threading.Thread(
        target=_abort_groups, name="nonuniform-parallel-retired-pg-abort", daemon=True
    )
    with _NONUNIFORM_PARALLEL_RETIRED_ABORT_LOCK:
        _NONUNIFORM_PARALLEL_RETIRED_ABORT_THREADS.add(thread)
    thread.start()


def wait_for_retired_process_group_aborts(
    *, timeout_seconds: float = _RETIRED_ABORT_JOIN_TIMEOUT_SECONDS
) -> None:
    """Bounded wait for a previous recovery generation's in-flight aborts.

    ``group.abort()`` can block indefinitely on a dead NCCL communicator, so
    on expiry this logs and returns instead of hanging teardown; the abort
    thread keeps running in the background.
    """

    deadline = time.monotonic() + timeout_seconds
    while True:
        with _NONUNIFORM_PARALLEL_RETIRED_ABORT_LOCK:
            alive = tuple(
                thread for thread in _NONUNIFORM_PARALLEL_RETIRED_ABORT_THREADS if thread.is_alive()
            )
        if not alive:
            return
        if time.monotonic() >= deadline:
            print(
                "nonuniform parallel retired process-group abort join timed out after "
                f"{timeout_seconds:.1f}s ({len(alive)} abort thread(s) still running); "
                "leaking them in the background",
                flush=True,
            )
            return
        time.sleep(0.05)


def finish_deferred_recovery_aborts(epoch: "MembershipEpoch") -> None:
    """All new-world members must have committed before the first old-group abort."""
    if _env_flag("NU_RECOVERY_DEFER_ABORT"):
        store = dist.distributed_c10d._get_default_store()
        prefix = f"nu-recovery-committed/{epoch.epoch_id}/{epoch.step}"
        store.set(f"{prefix}/{get_nonuniform_parallel_logical_rank()}", "1")
        store.wait([f"{prefix}/{r}" for r in epoch.active_ranks])
        _abort_retired_process_groups_async()


def register_retained_recovery_group(group, snapshot, mapped):
    """Register the live old handle with its new contiguous backend rank map."""
    c10d = dist.distributed_c10d
    # Every survivor consumes the same name, including nonmembers.
    mapped = sorted(mapped)  # Match dist.new_group's backend-local rank ordering.
    name = c10d._process_group_name(mapped, False)
    if snapshot is None:
        return
    world = c10d._world
    if name in world.pg_names.values() or group in world.pg_map:
        raise RuntimeError(f"process group name collision on re-registration: {name}")
    backend_and_store, config = snapshot
    group._set_group_name(name)
    world.pg_map[group] = backend_and_store
    world.pg_backend_config[group] = config
    world.pg_group_ranks[group] = {rank: local for local, rank in enumerate(mapped)}
    world.pg_names[group] = name
    tag = f"ptd:{name}"
    world.pg_to_tag[group] = tag
    world.tags_to_pg.setdefault(tag, []).append(group)
    world.tags_to_pg.setdefault("", []).append(group)
    c10d._register_process_group(name, group)


def _warm_recovery_groups(groups: list[tuple[tuple[int, ...], Any]]) -> None:
    """Initialize local communicators concurrently after globally ordered registration."""
    device = torch.cuda.current_device()
    rank = get_nonuniform_parallel_logical_rank()

    def warm(item: tuple[tuple[int, ...], Any]) -> None:
        ranks, group = item
        torch.cuda.set_device(device)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            payload = torch.tensor([rank + 1], device="cuda", dtype=torch.int64)
            dist.all_reduce(payload, group=group)
            stream.synchronize()
            if payload.item() != sum(r + 1 for r in ranks):
                raise RuntimeError(f"incorrect recovery group warmup for {ranks}")

    if groups:
        with ThreadPoolExecutor(max_workers=len(groups)) as pool:
            list(pool.map(warm, groups))


def reconfigure_nonuniform_parallel_process_groups(
    old_topology: "NonuniformParallelTopology",
    new_topology: "NonuniformParallelTopology",
    *,
    force_recreate: bool = False,
    sequence_parallel: bool | None = None,
) -> None:
    """Replace cached process groups whose topology membership changed.

    ``force_recreate`` is required after rebuilding the default world. It
    recreates every spec, including unchanged logical memberships, with every
    survivor participating in the same global creation rounds.
    """

    old_specs = NonuniformParallelRuntime._process_group_specs_by_namespace(old_topology, sequence_parallel)
    new_specs = NonuniformParallelRuntime._process_group_specs_by_namespace(new_topology, sequence_parallel)
    obsolete = tuple(
        (namespace, ranks)
        for namespace, old_groups in old_specs.items()
        for ranks in old_groups
        if ranks not in new_specs[namespace]
    )
    _destroy_cached_process_groups(obsolete)

    active_group_ranks = new_specs[_ACTIVE_PROCESS_GROUP_NAMESPACE][0]
    if dist.is_initialized() and get_nonuniform_parallel_logical_rank() not in active_group_ranks:
        return

    if force_recreate and _REUSABLE_GROUPS:
        # Eligibility is the intersection of old and new (namespace, logical members).
        # Iterate global topology order so group names remain paired across survivors.
        for namespace, groups in new_specs.items():
            for ranks in groups:
                key = namespace, ranks
                if key not in _REUSABLE_GROUPS:
                    continue
                handle, snapshot = _REUSABLE_GROUPS[key]
                register_retained_recovery_group(handle, snapshot, nonuniform_parallel_distributed_ranks(ranks))
                _NONUNIFORM_PARALLEL_PROCESS_GROUP_CACHE[key] = handle
                if snapshot is not None:
                    with _NONUNIFORM_PARALLEL_RETIRED_ABORT_LOCK:
                        _NONUNIFORM_PARALLEL_RETIRED_PROCESS_GROUPS.remove(handle)
        _REUSABLE_GROUPS.clear()
    if force_recreate and not _env_flag("NU_RECOVERY_DEFER_ABORT"):
        abort_start = time.perf_counter_ns()
        _abort_retired_process_groups_async()
        with _NONUNIFORM_PARALLEL_RETIRED_ABORT_LOCK:
            threads = tuple(_NONUNIFORM_PARALLEL_RETIRED_ABORT_THREADS)
        deadline = time.monotonic() + 25.0
        for thread in threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
            if thread.is_alive():
                raise RuntimeError("retired process group abort exceeded 25s before rebuild")
        print(json.dumps(dict(event="recovery_abort_join", start_ns=abort_start,
                              end_ns=time.perf_counter_ns())), flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    # Match the parallel-used probe on an unbound RCCL WORLD. A bound
    # parent may split eagerly and must keep the original collective order.
    if (
        force_recreate
        and sequence_parallel is False
        and nonuniform_split_disabled()
        and dist.get_backend() == "nccl"
        and not _env_flag("NU_RECOVERY_SERIAL_WARMUP")
    ):
        rank = get_nonuniform_parallel_logical_rank()
        pending = []
        for namespace, specs in new_specs.items():
            fresh = tuple(
                ranks for ranks in specs if (namespace, ranks) not in _NONUNIFORM_PARALLEL_PROCESS_GROUP_CACHE
            )
            created = _create_ordered_groups(fresh, namespace=namespace, lazy_init=True)
            pending.extend((ranks, created[ranks]) for ranks in fresh if rank in ranks)
        # Rendezvous on the generation-specific store before any warmup,
        # including on ranks that only retained cached handles.
        store = dist.distributed_c10d._get_default_store()
        store.set(f"nu-warm-ready/{rank}", "1")
        store.wait([f"nu-warm-ready/{r}" for r in active_group_ranks])
        _warm_recovery_groups(pending)
        return

    active_group = _create_ordered_groups(
        (active_group_ranks,),
        namespace=_ACTIVE_PROCESS_GROUP_NAMESPACE,
        batch_disjoint_groups=force_recreate,
    )[active_group_ranks]
    if not force_recreate and torch.cuda.is_available():
        torch.cuda.empty_cache()
    for namespace, new_groups in new_specs.items():
        if namespace == _ACTIVE_PROCESS_GROUP_NAMESPACE:
            continue
        old_groups = set() if force_recreate else set(old_specs[namespace])
        required = tuple(ranks for ranks in new_groups if ranks not in old_groups)
        _create_ordered_groups(
            required,
            namespace=namespace,
            batch_disjoint_groups=force_recreate,
        )
    if not force_recreate:
        dist.barrier(group=active_group)


def apply_nonuniform_parallel_topology_to_args(
    args: Any,
    topology: NonuniformParallelTopology,
    *,
    rank: int | None = None,
    update_global_batch_size: bool = False,
) -> None:
    """Populate args fields derived from a nonuniform parallel topology."""

    layout = topology.layout
    if rank is None:
        rank = args.rank
    rank_mapping = _NONUNIFORM_PARALLEL_RANK_MAPPING
    if rank_mapping is None:
        world_size = getattr(args, "world_size", None)
        if world_size is None:
            world_size = max(layout.active_ranks) + 1
        rank_mapping = NonuniformParallelRankMapping(tuple(range(world_size)))
    rank_layout = layout.stage_rank(rank)
    args.nonuniform_parallel_logical_rank = rank
    args.nonuniform_parallel_distributed_rank = rank_mapping.distributed_rank(rank)
    args.nonuniform_parallel_rank_mapping = rank_mapping
    args.world_size = rank_mapping.world_size
    args.nonuniform_parallel_layout = layout
    args.nonuniform_parallel_layout_summary = layout.summary()
    args.nonuniform_parallel_topology = topology
    args.nonuniform_parallel_rank = rank_layout
    args.nonuniform_parallel_microbatch_plan = layout.microbatch_plan(
        rank_layout.replica_id, args.micro_batch_size
    )
    args.is_nonuniform_parallel_layout = not layout.is_uniform
    args.nonuniform_parallel_stage_local_tp_sizes = layout.stage_local_tp_sizes
    args.nonuniform_parallel_replica_id = rank_layout.replica_id
    args.nonuniform_parallel_stage_id = rank_layout.stage_id
    args.nonuniform_parallel_tp_rank = rank_layout.tp_rank
    args.nonuniform_parallel_local_tp_size = rank_layout.local_tp_size
    args.tensor_model_parallel_size = rank_layout.local_tp_size
    args.pipeline_model_parallel_size = rank_layout.local_pp_size
    args.transformer_pipeline_model_parallel_size = rank_layout.local_pp_size
    args.data_parallel_size = layout.dp_size
    if update_global_batch_size:
        args.global_batch_size = args.nonuniform_parallel_microbatch_plan.global_num_samples
    args.pipeline_model_parallel_layout = layout.pipeline_model_parallel_layout(
        rank_layout.replica_id
    )


@dataclass(frozen=True)
class NonuniformParallelProcessGroups:
    """Rank-local process groups used by the nonuniform parallel runtime."""

    tp: Any
    cp: Any
    dp: Any
    mp: Any
    stage_leaders: Any
    last_stage_leaders: Any
    pipeline_leaders: Any
    singleton: Any
    active: Any = None
    nonuniform_parallel_reshard_pre: Any = None
    nonuniform_parallel_reshard_post: Any = None
    sync_interval_leaders: tuple[Any, ...] = ()
    sync_interval_groups: tuple[tuple[Any, ...], ...] = ()
    boundary_groups: dict[tuple[int, ...], Any] = field(default_factory=dict)


@dataclass(frozen=True, order=True)
class MembershipEpoch:
    """Step-local membership shared by every bucket collective in one sync epoch."""

    epoch_id: int
    step: int
    active_ranks: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.epoch_id < 0:
            raise ValueError(f"epoch_id must be non-negative, got {self.epoch_id}")
        if self.step < 0:
            raise ValueError(f"step must be non-negative, got {self.step}")
        if not self.active_ranks:
            raise ValueError("active_ranks cannot be empty")
        if any(not isinstance(rank, int) for rank in self.active_ranks):
            raise ValueError("active_ranks must contain only integers")
        if len(set(self.active_ranks)) != len(self.active_ranks):
            raise ValueError("active_ranks cannot contain duplicates")


class RecoveryStepRole(str, Enum):
    """One rank's contribution during a step-local elastic recovery step."""

    NORMAL = "normal"
    HEALTHY_CONTRIBUTOR = "healthy_contributor"
    ZERO_GRADIENT_PARTICIPANT = "zero_gradient_participant"


@dataclass(frozen=True)
class RecoveryStepState:
    """Ephemeral rank-local control state for exactly one recovery step."""

    iteration: int
    membership_epoch: MembershipEpoch
    role: RecoveryStepRole
    rebuild_target_replica_ids: frozenset[int]
    normal_microbatch_plan: ReplicaMicrobatchPlan
    recovery_microbatch_plan: ReplicaMicrobatchPlan | None
    timings_ns: dict[str, int] | None = None

    def __post_init__(self) -> None:
        if self.iteration != self.membership_epoch.step:
            raise ValueError("recovery step iteration must match MembershipEpoch.step")
        object.__setattr__(
            self, "rebuild_target_replica_ids", frozenset(self.rebuild_target_replica_ids)
        )
        if any(replica_id < 0 for replica_id in self.rebuild_target_replica_ids):
            raise ValueError("rebuild_target_replica_ids must contain only non-negative IDs")
        if self.role is RecoveryStepRole.NORMAL:
            if self.rebuild_target_replica_ids:
                raise ValueError("normal recovery step state cannot name rebuild target replicas")
            if self.recovery_microbatch_plan is not None:
                raise ValueError("normal recovery step state cannot carry a recovery plan")
        elif self.role is RecoveryStepRole.HEALTHY_CONTRIBUTOR:
            if not self.rebuild_target_replica_ids:
                raise ValueError("healthy recovery contributors require rebuild target replica IDs")
            if self.recovery_microbatch_plan is None:
                raise ValueError("healthy recovery contributors require a recovery microbatch plan")
            if (
                self.recovery_microbatch_plan.global_num_samples
                != self.normal_microbatch_plan.global_num_samples
            ):
                raise ValueError(
                    "recovery and normal plans must cover the same global sample window"
                )
        elif self.role is RecoveryStepRole.ZERO_GRADIENT_PARTICIPANT:
            if not self.rebuild_target_replica_ids:
                raise ValueError("zero-gradient participants require rebuild target replica IDs")
            if self.recovery_microbatch_plan is not None:
                raise ValueError(
                    "zero-gradient participants cannot carry a recovery microbatch plan"
                )
        else:
            raise ValueError(f"unknown recovery step role: {self.role!r}")


@dataclass(frozen=True)
class IntervalShardPlan:
    """Static gradient synchronization metadata for one local parameter."""

    semantic_id: ParameterSemanticId
    interval_idx: int
    logical_shape: tuple[int, ...]
    dtype: torch.dtype
    partition_dim: int | None
    partition_stride: int
    comp_tp_size: int
    sync_degree: int
    sync_rank: int | None
    bucket_id: int | None = None
    pack_offset: int | None = None
    unpack_offset: int | None = None
    # Sequence-parallel (activation-sharded) parameters are replicated across
    # the TP group but each rank's gradient is a partial sum over its sequence
    # slice. Sum the aux region within TP before the family reduction and
    # broadcast that synchronize the replicated parameter across all replicas.
    activation_sharded: bool = False


@dataclass
class _PlanDispatchState:
    """Per-plan bucket dispatch bookkeeping for exactly one sync epoch."""

    ready_event: Any = None
    ready_seq: int = -1
    post_done_event: Any = None


@dataclass(frozen=True)
class ShardExchangePiece:
    """One static tensor slice used by nonuniform parallel shard exchange."""

    peer_rank: int
    src_start: int
    dst_start: int
    length: int


@dataclass
class FusedShardExchangePiece:
    """One copy slice between a tensor view and a pooled exchange slot region."""

    plan: IntervalShardPlan
    buffer_offset: int
    tensor_start: int
    length: int


# Chunking and slot-pool budget for the gradient exchange schedule. Both the
# logical chunk cap and the per-window slot budget use the same byte figure so
# the pooled slot memory stays bounded by depth * cap * (number of dtypes).
_GRAD_EXCHANGE_CHUNK_CAP_BYTES = 512 * 1024 * 1024
_GRAD_EXCHANGE_SLOT_DEPTH = 2


class GradExchangeMode(str, Enum):
    """Rank-local routing mode for one gradient exchange chunk.

    The mode is a per-rank decision: the all-to-all process group is this
    replica's TP group, so one replica may take DIRECT while a sibling with a
    reordered group takes STAGED. AR stays per chunk on the family sync groups,
    so mixed modes across replicas cannot skew collective geometry.
    """

    DIRECT = "direct"
    STAGED = "staged"
    NO_EXCHANGE = "no_exchange"
    REPLICATED = "replicated"


@dataclass(frozen=True)
class GradExchangeChunk:
    """One (plan, logical-axis subinterval) unit of the gradient exchange DAG.

    Chunk boundaries derive only from logical shapes, the byte cap and the
    floor-division range formula, so every rank computes identical boundaries.
    For ``partition_stride > 1`` plans the chunk grid cuts at stride-group
    granularity: ``axis_start``/``axis_length`` then count stride groups and
    each group keeps its full piece axis (covered exactly once).
    """

    plan: IntervalShardPlan
    chunk_idx: int
    axis_start: int
    axis_length: int
    mode: GradExchangeMode

    @property
    def axis_end(self) -> int:
        return self.axis_start + self.axis_length


@dataclass
class _DirectChunkLayout:
    """Static a2a split tables for one DIRECT chunk.

    ``send_splits``/``recv_splits`` are indexed by TP-group peer position; the
    DIRECT predicate guarantees peer position equals logical TP rank, so both
    the pre a2a (main_grad -> slot recv region) and the post a2a (slot recv
    region -> main_grad) are zero-copy with mirrored splits. The chunk's recv
    region sits at ``recv_region_prefix`` inside the plan's contiguous sync
    region, so the plan-level AR reads the concatenation of all its chunks.
    """

    main_grad_offset: int
    main_grad_numel: int
    recv_numel: int
    send_splits: tuple[int, ...]
    recv_splits: tuple[int, ...]
    recv_region_prefix: int = 0
    recv_slot_offset: int = -1


@dataclass
class _StagedChunkLayout:
    """Static five-region pack/a2a/unpack tables for one STAGED chunk.

    The five regions exist at plan granularity (the plan's AR reads its
    contiguous sync region); this chunk carves a prefix slice
    (``region_prefixes``) out of each plan region. ``buffer_offset`` inside
    pieces stays chunk-region-local and is resolved against the absolute
    region offset at dispatch time. Region order keeps ``sync`` LAST so a
    plan's AR operand abuts the next plan's inside one fused AR run (A2).
    """

    region_kinds = ("pre_send", "pre_recv", "post_send", "post_recv", "sync")

    region_numels: dict[str, int]
    splits: dict[str, tuple[int, ...]]
    pieces: dict[str, tuple[FusedShardExchangePiece, ...]]
    region_prefixes: dict[str, int] = field(default_factory=dict)
    region_offsets: dict[str, int] = field(default_factory=dict)
    # Plan-level sync region: one contiguous owned slice shared by all chunks
    # (the plan AR operand must match a no-exchange member's local shard).
    plan_sync_offset: int = -1
    plan_sync_owned_len: int = 0
    plan_sync_numel: int = 0


@dataclass
class _PlanExchangeLayout:
    """Pooled slot layout of one plan: its chunk grid and region carve-out."""

    plan: IntervalShardPlan
    mode: GradExchangeMode
    chunks: tuple[GradExchangeChunk, ...]
    chunk_layouts: dict[GradExchangeChunk, Any] = field(default_factory=dict)
    region_numels: dict[str, int] = field(default_factory=dict)
    region_offsets: dict[str, int] = field(default_factory=dict)
    # Position/length of the plan's AR operand inside the window's contiguous
    # sync section (DIRECT: its recv region; STAGED/NO_EXCHANGE: its sync
    # region; unpartitioned plans carry none).
    sync_operand_offset: int = -1
    sync_operand_numel: int = 0

    @property
    def slot_numel(self) -> int:
        return sum(self.region_numels.values())


@dataclass
class _FusedARRun:
    """One fused all-reduce over consecutive same-group partitioned plans (A2).

    Every member plan's AR operand is slot-resident and the plans are laid out
    consecutively with their AR region last, so the run reduces one contiguous
    slot range on one family sync group. Run identity derives only from
    logical facts (interval, sync rank, window boundaries), so every member
    of the group computes identical runs and enters identical AR counts.
    """

    interval_idx: int
    sync_rank: int
    slot_offset: int
    numel: int
    plan_count: int


@dataclass
class GradExchangeWindow:
    """One rank-local dispatch batch over a same-dtype run of whole plans.

    Windows exist only to drive slot assignment and dispatch batching; chunk
    a2as stay per chunk inside each TP group, fused ARs run once per run on
    the family sync groups, and window composition never crosses rank
    visibility. The aux tail stages activation-sharded (sequence-parallel
    partial-sum) gradients for one fused TP-group all-reduce per window.
    """

    window_id: int
    dtype: torch.dtype
    chunks: tuple[GradExchangeChunk, ...]
    plans: tuple[IntervalShardPlan, ...] = ()
    slot_numel: int = 0
    plan_layouts: dict[IntervalShardPlan, Any] = field(default_factory=dict)
    ar_runs: tuple[_FusedARRun, ...] = ()
    aux_offset: int = 0
    aux_numel: int = 0
    aux_plans: tuple[IntervalShardPlan, ...] = ()


class _GradExchangeSlotPool:
    """Ring of lazily allocated per-(dtype, window %% depth) slot buffers."""

    def __init__(self, *, device: torch.device, depth: int) -> None:
        if depth < 1:
            raise ValueError(f"grad exchange slot depth must be positive, got {depth}")
        self.device = device
        self.depth = depth
        self._slot_numels: dict[torch.dtype, list[int]] = {}
        self._buffers: dict[torch.dtype, list[torch.Tensor | None]] = {}
        self._empty_views: dict[torch.dtype, torch.Tensor] = {}
        self.last_post_events: dict[tuple[torch.dtype, int], Any] = {}

    def empty_for(self, dtype: torch.dtype) -> torch.Tensor:
        """Return the shared zero-length view used by zero-footprint chunks.

        Zero-footprint chunks (their interval misses both this rank's shard and
        sync range) still enter the chunk a2a for collective geometry; their
        send/recv regions are zero-length views of this anchor.
        """

        view = self._empty_views.get(dtype)
        if view is None:
            view = torch.empty(0, dtype=dtype, device=self.device)
            self._empty_views[dtype] = view
        return view

    def register_window(self, dtype: torch.dtype, residue: int, slot_numel: int) -> None:
        slot_numels = self._slot_numels.setdefault(dtype, [0] * self.depth)
        buffers = self._buffers.setdefault(dtype, [None] * self.depth)
        if slot_numels[residue] < slot_numel:
            if buffers[residue] is not None:
                raise RuntimeError(
                    "nonuniform parallel grad exchange slot grew after allocation"
                )
            slot_numels[residue] = slot_numel

    def buffer_for(self, dtype: torch.dtype, residue: int) -> torch.Tensor:
        buffers = self._buffers.setdefault(dtype, [None] * self.depth)
        buffer = buffers[residue]
        if buffer is None:
            numel = self._slot_numels.setdefault(dtype, [0] * self.depth)[residue]
            if numel <= 0:
                raise RuntimeError(
                    "nonuniform parallel grad exchange slot registered with non-positive size"
                )
            buffer = torch.empty(numel, dtype=dtype, device=self.device)
            buffers[residue] = buffer
        return buffer

    def total_allocated_numel(self) -> int:
        return sum(
            buffer.numel()
            for buffers in self._buffers.values()
            for buffer in buffers
            if buffer is not None
        )


class _NonuniformParallelBucketWorkHandle:
    """Work-handle adapter for an eagerly enqueued nonuniform parallel bucket DAG."""

    def __init__(self, post_done_events: Any | tuple[Any, ...], works: tuple[Any, ...], finalize):
        if isinstance(post_done_events, tuple):
            self._post_done_events = post_done_events
        else:
            self._post_done_events = (post_done_events,)
        self._works = works
        self._finalize = finalize
        self._done = False

    def wait(self):
        """Wait for enqueued bucket work and finalize it once."""

        if self._done:
            return
        current_stream = torch.cuda.current_stream() if torch.cuda.is_available() else None
        for event in self._post_done_events:
            if event is not None and current_stream is not None:
                current_stream.wait_event(event)
        self._finalize()
        self._done = True


def nonuniform_parallel_boundary_logical_shape(args: Any, config: Any) -> tuple[int, ...]:
    """Replicated logical pipeline-boundary shape ``[seq/cp, mb, hidden]``.

    The boundary resharder owns per-side slicing (sequence-parallel widths
    differ across heterogeneous stages), so callers hand it the one logical
    shape rather than the schedule's uniform-division tensor shape.
    """

    cp = int(getattr(args, "context_parallel_size", 1) or 1)
    seq_length = int(getattr(args, "seq_length", 0) or 0)
    micro_batch_size = int(
        getattr(args, "micro_batch_size", getattr(config, "micro_batch_size", 1)) or 1
    )
    hidden_size = int(getattr(args, "hidden_size", getattr(config, "hidden_size", 0)) or 0)
    if seq_length <= 0 or hidden_size <= 0:
        raise ValueError(
            "nonuniform parallel boundary shape requires seq_length and hidden_size"
        )
    return (seq_length // cp, micro_batch_size, hidden_size)


def nonuniform_split_disabled() -> bool:
    """Check that c10d cannot split implicitly before bootstrap or subgroup creation."""
    if not _env_flag("NU_DISABLE_SPLIT_GROUP"):
        return False
    c10d = dist.distributed_c10d
    parent = c10d._world.default_pg
    if (parent is not None and parent.bound_device_id is not None) or c10d._use_torchcomms_enabled():
        raise RuntimeError("NU_DISABLE_SPLIT_GROUP requires an unbound default group and TorchComms disabled")
    return True


def _default_world_device_kwargs(local_rank: int) -> dict:
    if nonuniform_split_disabled():
        return {}
    return {"device_id": torch.device(f"cuda:{local_rank}")}


def initialize_nonuniform_distributed(
    local_rank: int | None = None, store: Any | None = None
) -> None:
    """Bring up torch.distributed without MPU model-parallel initialization."""

    global _NONUNIFORM_PARALLEL_RANK_MAPPING
    global _NONUNIFORM_PARALLEL_RENDEZVOUS_STORE

    resolved_local_rank = local_rank
    if resolved_local_rank is None:
        resolved_local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(resolved_local_rank)
    if not dist.is_initialized():
        init_kwargs = {"backend": "nccl", **_default_world_device_kwargs(resolved_local_rank)}
        if store is not None:
            init_kwargs.update(
                {
                    "store": store,
                    "rank": int(os.environ["RANK"]),
                    "world_size": int(os.environ["WORLD_SIZE"]),
                }
            )
        dist.init_process_group(**init_kwargs)
    if dist.is_initialized():
        initial_world_size = (
            int(os.environ["WORLD_SIZE"]) if "WORLD_SIZE" in os.environ else dist.get_world_size()
        )
        _NONUNIFORM_PARALLEL_RANK_MAPPING = NonuniformParallelRankMapping(
            tuple(range(initial_world_size))
        )
    else:
        _NONUNIFORM_PARALLEL_RANK_MAPPING = None
    if store is not None and dist.is_initialized():
        _NONUNIFORM_PARALLEL_RENDEZVOUS_STORE = store
    elif dist.is_initialized():
        try:
            _NONUNIFORM_PARALLEL_RENDEZVOUS_STORE = dist.distributed_c10d._get_default_store()
        except (AttributeError, RuntimeError) as exc:
            raise RuntimeError(
                "nonuniform parallel elastic recovery requires access to the default c10d store"
            ) from exc
    try:
        parallel_state.get_global_memory_buffer()
    except AssertionError:
        parallel_state._set_global_memory_buffer()


def reinitialize_nonuniform_distributed_world(
    active_logical_ranks: tuple[int, ...],
    *,
    rendezvous_id: str,
    logical_rank: int | None = None,
    local_rank: int | None = None,
    store: Any | None = None,
) -> NonuniformParallelRankMapping:
    """Replace a failed default world with a contiguous survivor-only world.

    Every still-running member of the old world must call this function. Ranks
    absent from ``active_logical_ranks`` tear down the old world but do not join
    the replacement world.

    Destroy-and-rebuild is the only recovery path here. Upstream soft_v0.2
    later added an ncclCommShrink/warmup-gated armed-recovery path that refuses
    destroy+reinit; the DCU port intentionally removes it (RCCL 2.22 lacks
    ncclCommShrink) — do not re-introduce a gate that rejects this path when
    syncing from upstream.
    """

    global _NONUNIFORM_PARALLEL_RANK_MAPPING
    global _NONUNIFORM_PARALLEL_RENDEZVOUS_STORE

    mapping = NonuniformParallelRankMapping(tuple(active_logical_ranks))
    if not rendezvous_id:
        raise ValueError("nonuniform parallel recovery rendezvous_id must not be empty")
    if logical_rank is None:
        logical_rank = get_nonuniform_parallel_logical_rank()
    if local_rank is None:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    rendezvous_store = store or _NONUNIFORM_PARALLEL_RENDEZVOUS_STORE
    if rendezvous_store is None and dist.is_initialized():
        try:
            rendezvous_store = dist.distributed_c10d._get_default_store()
        except (AttributeError, RuntimeError):
            rendezvous_store = None
    if rendezvous_store is None:
        raise RuntimeError(
            "nonuniform parallel default-world recovery requires a persistent c10d store"
        )
    _NONUNIFORM_PARALLEL_RENDEZVOUS_STORE = rendezvous_store

    # E3: a previous recovery generation's aborts may still be in flight; they
    # must not overlap this generation's world replacement (SIGSEGV class).
    wait_for_retired_process_group_aborts()
    with _NONUNIFORM_PARALLEL_RETIRED_ABORT_LOCK:
        if any(t.is_alive() for t in _NONUNIFORM_PARALLEL_RETIRED_ABORT_THREADS):
            raise RuntimeError("previous recovery abort still running at world replacement")

    # Detach failed-generation subgroups while replacing WORLD. The subgroup
    # rebuild drains the retired list before allocating any replacement group.
    _REUSABLE_GROUPS.clear()
    if _env_flag("NU_RECOVERY_REUSE_GROUPS") and logical_rank in mapping.logical_ranks:
        world = dist.distributed_c10d._world
        for key, handle in _NONUNIFORM_PARALLEL_PROCESS_GROUP_CACHE.items():
            if set(key[1]).issubset(mapping.logical_ranks):
                snapshot = (world.pg_map[handle], world.pg_backend_config[handle]) if logical_rank in key[1] else None
                _REUSABLE_GROUPS[key] = handle, snapshot
    retired = _detach_all_process_groups_from_registry()
    with _NONUNIFORM_PARALLEL_RETIRED_ABORT_LOCK:
        _NONUNIFORM_PARALLEL_RETIRED_PROCESS_GROUPS.extend(retired)
    _NONUNIFORM_PARALLEL_PROCESS_GROUP_CACHE.clear()

    _NONUNIFORM_PARALLEL_RANK_MAPPING = mapping
    if logical_rank not in mapping.logical_ranks:
        # Teardown-only exit: nothing new is built on this rank, so abort the
        # retired set right away (bounded, background) and destroy the default.
        _abort_retired_process_groups_async()
        if dist.is_initialized():
            dist.destroy_process_group()
        return mapping

    if dist.is_initialized():
        # Aborts the default world's comm only; every other old comm is now
        # unregistered and handled by the retired-abort pass.
        dist.destroy_process_group()

    torch.cuda.set_device(local_rank)
    recovery_store = dist.PrefixStore(
        f"nonuniform-parallel-recovery/{rendezvous_id}", rendezvous_store
    )
    options = dist.ProcessGroupNCCL.Options(is_high_priority_stream=False)
    dist.init_process_group(
        backend="nccl",
        store=recovery_store,
        rank=mapping.distributed_rank(logical_rank),
        world_size=mapping.world_size,
        pg_options=options,
        **_default_world_device_kwargs(local_rank),
    )
    # c10d overwrites the ranks of WORLD with [] during initialization. The NCCL
    # backend retains these options; populate them before any subgroup can split.
    options.global_ranks_in_group = list(range(mapping.world_size))
    return mapping


def _dedupe_rank_groups(rank_groups: tuple[tuple[int, ...], ...]) -> tuple[tuple[int, ...], ...]:
    """Return rank groups in first-seen order with duplicates removed."""

    seen: set[tuple[int, ...]] = set()
    deduped: list[tuple[int, ...]] = []
    for ranks in rank_groups:
        ranks = tuple(ranks)
        if ranks in seen:
            continue
        seen.add(ranks)
        deduped.append(ranks)
    return tuple(deduped)


def _align_torch_process_group_name_counter() -> None:
    """Equalize the per-rank ``new_group`` name counter across the world.

    torch names globally-created groups after a per-process call counter, and
    pairs the store rendezvous of the same group across ranks by that name.
    Megatron's parallel-state setup creates a rank-dependent number of groups
    before the nonuniform runtime (embedding/moe/hierarchical groups gated by
    pipeline position), so the counters — and therefore the group names — drift
    between ranks. A drifted pair never completes the lazy-NCCL
    ``broadcastUniqueNCCLID`` handshake: one rank spins inside
    ``ncclCommInitRank`` while its peer blocks forever in ``FileStore::get``
    (E2-1). Raising every rank's counter to the world max before an ordered
    creation round keeps the names paired.
    """

    world = dist.distributed_c10d._world
    # c10d's local-sync names are 40-character SHA-1 digests, including all-digit digests.
    counters = (int(n) for n in world.pg_names.values() if len(n) != 40 and n.isdecimal())
    next_name = max(world.group_count, max(counters, default=-1) + 1)
    device = "cuda" if dist.get_backend() == "nccl" else "cpu"
    counter = torch.tensor([next_name], dtype=torch.long, device=device)
    dist.all_reduce(counter, op=dist.ReduceOp.MAX)
    world.group_count = int(counter.item())


def _create_ordered_groups(
    rank_groups: tuple[tuple[int, ...], ...],
    *,
    namespace: str,
    batch_disjoint_groups: bool = False,
    lazy_init: bool = False,
) -> dict[tuple[int, ...], Any]:
    """Create process groups in deterministic globally synchronized rounds.

    ``batch_disjoint_groups`` batches disjoint rank groups of one round into a
    single ``dist.split_group`` call on a bound NCCL world. With split disabled,
    every rank instead consumes the same numeric group names on an unbound world.
    """

    if not dist.is_initialized():
        return {}
    deduped_rank_groups = _dedupe_rank_groups(rank_groups)
    cache = _NONUNIFORM_PARALLEL_PROCESS_GROUP_CACHE
    pending = [ranks for ranks in deduped_rank_groups if (namespace, ranks) not in cache]
    if not pending:
        return {ranks: cache[namespace, ranks] for ranks in deduped_rank_groups}

    default_pg = dist.distributed_c10d._world.default_pg
    bound = getattr(default_pg, "bound_device_id", None) is not None
    disable_split = nonuniform_split_disabled()
    group_kwargs = {}
    if disable_split:
        group_kwargs["use_local_synchronization"] = False
        if not lazy_init and dist.get_backend() == "nccl":
            # Eagerly init the child without supplying a parent for ncclCommSplit.
            group_kwargs["device_id"] = torch.device("cuda", torch.cuda.current_device())

    _align_torch_process_group_name_counter()
    if batch_disjoint_groups and bound and not disable_split:
        while pending:
            batch: list[tuple[int, ...]] = []
            occupied_ranks: set[int] = set()
            deferred: list[tuple[int, ...]] = []
            for ranks in pending:
                if occupied_ranks.isdisjoint(ranks):
                    batch.append(ranks)
                    occupied_ranks.update(ranks)
                else:
                    deferred.append(ranks)
            local_rank = get_nonuniform_parallel_logical_rank()
            local_group = dist.split_group(
                split_ranks=[list(nonuniform_parallel_distributed_ranks(ranks)) for ranks in batch]
            )
            for ranks in batch:
                cache[namespace, ranks] = (
                    local_group if local_rank in ranks else dist.GroupMember.NON_GROUP_MEMBER
                )
            pending = deferred
    for ranks in pending:
        cache[namespace, ranks] = dist.new_group(
            ranks=list(nonuniform_parallel_distributed_ranks(ranks)), **group_kwargs
        )
    return {ranks: cache[namespace, ranks] for ranks in deduped_rank_groups}


def get_or_create_nonuniform_parallel_group(
    ranks: tuple[int, ...], *, namespace: str
) -> Any:
    """Return an auxiliary process group, creating it in deterministic order if needed."""

    return _create_ordered_groups(
        (tuple(ranks),), namespace=namespace
    ).get(tuple(ranks))


def gather_partitioned_tensor(
    shards: tuple[torch.Tensor, ...], *, partition_dim: int, partition_stride: int = 1
) -> torch.Tensor:
    """Gather TP partitioned shards into one full logical tensor."""

    if not shards:
        raise ValueError("shards cannot be empty")
    if partition_stride <= 0:
        raise ValueError(f"partition_stride must be positive, got {partition_stride}")

    shard_size = shards[0].size(partition_dim)
    if any(shard.size(partition_dim) != shard_size for shard in shards):
        raise ValueError("all shards must have the same local size along the partition dimension")

    if partition_stride == 1:
        return torch.cat(list(shards), dim=partition_dim)

    world_size = len(shards)
    pieces_per_shard = partition_stride
    piece_size = shard_size // pieces_per_shard
    if shard_size % pieces_per_shard != 0:
        raise ValueError(
            f"local shard size {shard_size} along dim {partition_dim} is not divisible by "
            f"partition_stride {partition_stride}"
        )

    split_shards = [torch.split(shard, piece_size, dim=partition_dim) for shard in shards]
    ordered_pieces: list[torch.Tensor] = []
    for stride_idx in range(partition_stride):
        for rank_idx in range(world_size):
            ordered_pieces.append(split_shards[rank_idx][stride_idx])
    return torch.cat(ordered_pieces, dim=partition_dim)


def split_partitioned_tensor(
    full_tensor: torch.Tensor,
    *,
    local_tp_size: int,
    tp_rank: int,
    partition_dim: int,
    partition_stride: int = 1,
) -> torch.Tensor:
    """Extract one TP shard from a full logical tensor."""

    if local_tp_size <= 0:
        raise ValueError(f"local_tp_size must be positive, got {local_tp_size}")
    if not 0 <= tp_rank < local_tp_size:
        raise ValueError(f"tp_rank must be in [0, {local_tp_size}), got {tp_rank}")
    if partition_stride <= 0:
        raise ValueError(f"partition_stride must be positive, got {partition_stride}")

    full_dim_size = full_tensor.size(partition_dim)
    if full_dim_size % (local_tp_size * partition_stride) != 0:
        raise ValueError(
            f"tensor size {full_dim_size} along dim {partition_dim} is not divisible by "
            f"local_tp_size * partition_stride ({local_tp_size * partition_stride})"
        )

    piece_size = full_dim_size // (local_tp_size * partition_stride)
    pieces = torch.split(full_tensor, piece_size, dim=partition_dim)
    selected = [
        pieces[stride_idx * local_tp_size + tp_rank] for stride_idx in range(partition_stride)
    ]
    return torch.cat(selected, dim=partition_dim)


@dataclass
class NonuniformParallelRuntime:
    """Runtime metadata and collectives for dense GPT nonuniform parallel."""

    topology: NonuniformParallelTopology
    metadata: RankTopologyMetadata
    pp_group: LogicalPipelineGroup
    process_groups: NonuniformParallelProcessGroups
    pg_collection: ProcessGroupCollection

    def __post_init__(self) -> None:
        self._param_to_shard_plan: dict[torch.nn.Parameter, IntervalShardPlan] = {}
        self._param_to_name: dict[torch.nn.Parameter, str] = {}
        self._plan_to_param: dict[IntervalShardPlan, torch.nn.Parameter] = {}
        self._ordered_sync_plans: tuple[IntervalShardPlan, ...] = ()
        self._bucket_group_to_plans: dict[int, tuple[IntervalShardPlan, ...]] = {}
        self._grad_exchange_windows: tuple[GradExchangeWindow, ...] = ()
        self._grad_exchange_slot_pool: _GradExchangeSlotPool | None = None
        self._plan_dispatch: dict[IntervalShardPlan, _PlanDispatchState] = {}
        self._plan_to_ar_run_id: dict[IntervalShardPlan, int] = {}
        self._bucket_ready_seq_counter = 0
        self._next_grad_exchange_window_idx = 0
        self._dispatched_sync_plan_count = 0
        self._exchange_window_cap_bytes: int = _GRAD_EXCHANGE_CHUNK_CAP_BYTES
        self._exchange_ring_depth: int = _GRAD_EXCHANGE_SLOT_DEPTH
        # A3: parse debug environment once at construction, never per dispatch.
        self._exchange_debug = _env_flag("NU_EXCHANGE_DEBUG")
        self._exchange_paranoid = _env_flag("NU_EXCHANGE_PARANOID")
        # B2: the full-tensor canonical checksum verification (CPU sha256 plus
        # two all-reduces per parameter) is opt-in debug tooling.
        self._verify_canonical_checksums = _env_flag("NU_VERIFY_CANONICAL_CHECKSUMS")
        self._membership_epoch = MembershipEpoch(
            epoch_id=0, step=0, active_ranks=tuple(self.topology.layout.active_ranks)
        )
        self._bucket_sync_epoch: MembershipEpoch | None = None
        self._bucket_sync_started = False
        self._defer_grad_sync_until_finalize = False
        self._pending_recovery_sequence_hash = False
        self._recovery_grad_sync_enter_callback = None
        if torch.cuda.is_available():
            self._nonuniform_parallel_pre_reshard_stream = torch.cuda.Stream()
            self._nonuniform_parallel_grad_sync_stream = torch.cuda.Stream()
            self._nonuniform_parallel_post_reshard_stream = torch.cuda.Stream()
        else:
            self._nonuniform_parallel_pre_reshard_stream = None
            self._nonuniform_parallel_grad_sync_stream = None
            self._nonuniform_parallel_post_reshard_stream = None

    @classmethod
    def from_args(cls, args) -> "NonuniformParallelRuntime":
        """Build a runtime from validated nonuniform parallel arguments."""

        if args.nonuniform_parallel_topology is None or args.nonuniform_parallel_rank is None:
            raise ValueError(
                "nonuniform parallel runtime requires parsed args with "
                "nonuniform parallel topology metadata"
            )
        # Cold start runs after initialize_nonuniform_distributed, so the live
        # logical rank is authoritative. A mismatch means the topology metadata
        # stamped onto args (nonuniform_parallel_rank, microbatch plan, pp
        # layout) was derived for a different rank — usually a poisoned
        # args.rank — and would silently hand every rank another rank's groups
        # (NON_GROUP_MEMBER) downstream.
        if dist.is_initialized() and args.rank != get_nonuniform_parallel_logical_rank():
            raise ValueError(
                f"args.rank ({args.rank}) disagrees with the live logical rank "
                f"({get_nonuniform_parallel_logical_rank()}); nonuniform parallel "
                "topology metadata on args was derived for a different rank"
            )
        cls.validate_activation_boundary_invariant(args)

        topology = args.nonuniform_parallel_topology
        return cls.from_topology(
            topology,
            rank=args.rank,
            sequence_parallel=getattr(args, "sequence_parallel", None),
            exchange_window_cap_bytes=(
                getattr(args, "nonuniform_parallel_exchange_window_cap_mb", None)
            ),
            exchange_ring_depth=getattr(args, "nonuniform_parallel_exchange_ring_depth", None),
        )

    @classmethod
    def from_topology(
        cls,
        topology: NonuniformParallelTopology,
        *,
        rank: int | None = None,
        active_group: Any | None = None,
        sequence_parallel: bool | None = None,
        exchange_window_cap_bytes: int | None = None,
        exchange_ring_depth: int | None = None,
    ) -> "NonuniformParallelRuntime":
        """Build a runtime for one rank from already-derived nonuniform parallel topology.

        ``exchange_window_cap_bytes`` accepts the CLI value in MiB (int) or an
        exact byte count; ``exchange_ring_depth`` the slot ring depth K. Both
        default to the module constants, and recovery rebuilds thread the same
        knobs so a rebuild keeps the operator's exchange configuration.
        """

        if rank is None:
            if dist.is_initialized():
                rank = get_nonuniform_parallel_logical_rank()
            else:
                rank = 0
        metadata = topology.metadata_for_rank(rank)
        pp_group = LogicalPipelineGroup(
            pipeline_rank=metadata.stage_rank.stage_id,
            pipeline_size=metadata.stage_rank.local_pp_size,
            pipeline_ranks=nonuniform_parallel_distributed_ranks(
                tuple(metadata.stage_leader_ranks)
            ),
        )
        # B1: batch disjoint specs through dist.split_group rounds — the
        # per-rank singleton partition and the disjoint TP groups build in one
        # round each instead of one ordered new_group per spec. All ranks pass
        # topology-derived specs, so the split collectives stay paired; specs
        # already cached (recovery rebuild after reconfigure) skip uniformly.
        group_specs = cls._process_group_specs(topology)
        groups = _create_ordered_groups(
            group_specs,
            namespace=_RUNTIME_PROCESS_GROUP_NAMESPACE,
            batch_disjoint_groups=True,
        )
        nonuniform_parallel_reshard_pre_groups = _create_ordered_groups(
            topology.tp_groups,
            namespace=_RESHARD_PRE_PROCESS_GROUP_NAMESPACE,
            batch_disjoint_groups=True,
        )
        nonuniform_parallel_reshard_post_groups = _create_ordered_groups(
            topology.tp_groups,
            namespace=_RESHARD_POST_PROCESS_GROUP_NAMESPACE,
            batch_disjoint_groups=True,
        )
        boundary_groups = _create_ordered_groups(
            cls._boundary_group_specs(topology, sequence_parallel),
            namespace=_BOUNDARY_PROCESS_GROUP_NAMESPACE,
            batch_disjoint_groups=True,
        )
        singleton_ranks = (rank,)
        stage_interval_idx = topology.layout.interval_index_for_stage(
            metadata.stage_rank.replica_id, metadata.stage_rank.stage_id
        )
        active_process_group = active_group
        if active_process_group is None:
            active_process_group = get_or_create_nonuniform_parallel_group(
                tuple(topology.layout.active_ranks),
                namespace=_ACTIVE_PROCESS_GROUP_NAMESPACE,
            )
        process_groups = NonuniformParallelProcessGroups(
            tp=groups.get(metadata.tp_group),
            cp=groups.get(singleton_ranks),
            dp=groups.get(singleton_ranks),
            mp=groups.get(metadata.replica_ranks),
            stage_leaders=groups.get(topology.stage_tp_zero_groups[stage_interval_idx]),
            last_stage_leaders=groups.get(topology.stage_tp_zero_groups[-1]),
            pipeline_leaders=groups.get(tuple(metadata.stage_leader_ranks)),
            singleton=groups.get(singleton_ranks),
            active=active_process_group,
            boundary_groups=boundary_groups,
            nonuniform_parallel_reshard_pre=nonuniform_parallel_reshard_pre_groups.get(
                metadata.tp_group
            ),
            nonuniform_parallel_reshard_post=nonuniform_parallel_reshard_post_groups.get(
                metadata.tp_group
            ),
            sync_interval_leaders=tuple(
                groups.get(stage_leader_ranks)
                for stage_leader_ranks in topology.stage_tp_zero_groups
            ),
            sync_interval_groups=tuple(
                tuple(groups.get(sync_group) for sync_group in interval_groups)
                for interval_groups in topology.sync_interval_rank_groups
            ),
        )
        pg_collection = cls._build_pg_collection(pp_group, process_groups)
        runtime = cls(
            topology=topology,
            metadata=metadata,
            pp_group=pp_group,
            process_groups=process_groups,
            pg_collection=pg_collection,
        )
        if exchange_window_cap_bytes is not None:
            cap_mib = int(exchange_window_cap_bytes)
            runtime._exchange_window_cap_bytes = (
                cap_mib * 1024 * 1024 if cap_mib < (1 << 20) else cap_mib
            )
        if exchange_ring_depth is not None:
            runtime._exchange_ring_depth = int(exchange_ring_depth)
        return runtime

    @staticmethod
    def validate_activation_boundary_invariant(args) -> None:
        """Assert the dense GPT invariant used by the boundary tensor resharder.

        Pipeline boundaries move activations as a C5 reshard between the two
        adjacent stages' rank partitions: replicated boundaries keep the
        leader single-send + TP broadcast, sequence-sharded boundaries
        (``--sequence-parallel``, and context-parallel slices by extension)
        exchange sequence slices pairwise. What the resharder still requires
        of the model itself: the local dense Transformer (no TE), no MoE, and
        fixed boundary shapes (no variable sequence lengths).
        """

        assert getattr(args, "transformer_impl", None) == "local", (
            "--nonuniform-parallel-layout P2P assumes dense GPT local Transformer "
            "layer-boundary activations"
        )
        assert getattr(args, "num_experts", None) is None, (
            "--nonuniform-parallel-layout P2P assumes dense GPT layer-boundary "
            "activations; MoE is unsupported"
        )

    @staticmethod
    def _process_group_specs(topology: NonuniformParallelTopology) -> tuple[tuple[int, ...], ...]:
        groups: list[tuple[int, ...]] = []
        groups.extend(topology.tp_groups)
        groups.extend(tuple((rank,) for rank in topology.layout.active_ranks))
        groups.extend(
            tuple(tuple(rank for stage in chain for rank in stage) for chain in topology.pp_chains)
        )
        groups.extend(
            tuple(tuple(stage_group[0] for stage_group in chain) for chain in topology.pp_chains)
        )
        groups.extend(topology.stage_tp_zero_groups)
        groups.extend(
            tuple(
                sync_group
                for interval_groups in topology.sync_interval_rank_groups
                for sync_group in interval_groups
            )
        )
        # B1 dead-rebuild removal: stage_family groups have no ProcessGroups
        # consumer (only len(stage_family_groups) metadata indexing), and the
        # embedding/position_embedding specs are never installed as groups
        # (configure_parallel_state_overrides injects None; only their
        # GLOBAL_RANKS lists are consumed). Rebuilding them as communicators
        # on every recovery wasted ~40-90 specs per event.
        return _dedupe_rank_groups(tuple(groups))

    @staticmethod
    def _boundary_group_specs(
        topology: NonuniformParallelTopology, sequence_parallel: bool | None = None,
    ) -> tuple[tuple[int, ...], ...]:
        """Omit full TP boundaries only on the validated non-SP path."""
        groups = set()
        for link in topology.stage_boundary_links:
            groups.add(tuple(sorted((link.sender_rank, link.receiver_rank))))
            if sequence_parallel is not False:
                groups.add(tuple(sorted((*link.sender_tp_group, *link.receiver_tp_group))))
        return tuple(sorted(groups))

    @staticmethod
    def _process_group_specs_by_namespace(
        topology: NonuniformParallelTopology, sequence_parallel: bool | None = None,
    ) -> dict[str, tuple[tuple[int, ...], ...]]:
        """Return every cached process-group specification required by a topology."""

        return {
            _RUNTIME_PROCESS_GROUP_NAMESPACE: NonuniformParallelRuntime._process_group_specs(
                topology
            ),
            _RESHARD_PRE_PROCESS_GROUP_NAMESPACE: topology.tp_groups,
            _RESHARD_POST_PROCESS_GROUP_NAMESPACE: topology.tp_groups,
            _BOUNDARY_PROCESS_GROUP_NAMESPACE: NonuniformParallelRuntime._boundary_group_specs(
                topology, sequence_parallel
            ),
            _ACTIVE_PROCESS_GROUP_NAMESPACE: (tuple(topology.layout.active_ranks),),
        }

    @staticmethod
    def _build_pg_collection(
        pp_group: LogicalPipelineGroup, process_groups: NonuniformParallelProcessGroups
    ) -> ProcessGroupCollection:
        return ProcessGroupCollection(
            tp=process_groups.tp,
            pp=pp_group,
            ep=process_groups.singleton,
            dp=process_groups.singleton,
            dp_cp=process_groups.singleton,
            expt_dp=process_groups.singleton,
            intra_dp_cp=process_groups.singleton,
            intra_expt_dp=process_groups.singleton,
            inter_dist_opt=None,
            intra_dist_opt=None,
            expt_tp=process_groups.singleton,
            tp_ep=process_groups.singleton,
            tp_ep_pp=process_groups.singleton,
            cp=process_groups.cp,
            tp_cp=process_groups.tp,
            hcp=[],
            mp=process_groups.mp,
            embd=None,
            pos_embd=None,
            dp_cp_ag=None,
            expt_dp_ag=None,
            tp_dp_cp=process_groups.tp,
        )

    @property
    def tp_group(self):
        """Return this rank's tensor-parallel process group."""

        return self.process_groups.tp

    @property
    def stage_family_leader_group(self):
        """Return the process group for equivalent-stage leaders."""

        return self.process_groups.stage_leaders

    @property
    def membership_epoch(self) -> MembershipEpoch:
        """Return the current step-local nonuniform parallel membership epoch."""

        return self._membership_epoch

    def set_membership_epoch(self, membership_epoch: MembershipEpoch) -> None:
        """Install a new membership epoch before any bucket in the current step starts."""

        self._assert_bucket_membership_mutable()
        if tuple(membership_epoch.active_ranks) != tuple(self.topology.layout.active_ranks):
            raise ValueError(
                "MembershipEpoch active_ranks must match the runtime layout active ranks"
            )
        self._membership_epoch = membership_epoch

    def advance_membership_epoch(self, *, step: int | None = None) -> MembershipEpoch:
        """Create and install the next epoch before bucket synchronization starts."""

        next_epoch = MembershipEpoch(
            epoch_id=self._membership_epoch.epoch_id + 1,
            step=self._membership_epoch.step + 1 if step is None else step,
            active_ranks=self._membership_epoch.active_ranks,
        )
        self.set_membership_epoch(next_epoch)
        return next_epoch

    def complete_grad_sync_epoch(self) -> None:
        """End the current bucket-sync epoch after all bucket handles have completed."""

        if self._bucket_sync_started:
            self._finish_ready_sync_plans()
        self._bucket_sync_epoch = None
        self._bucket_sync_started = False
        self._plan_dispatch = {}
        self._bucket_ready_seq_counter = 0
        self._next_grad_exchange_window_idx = 0
        self._dispatched_sync_plan_count = 0

    def _has_pending_bucket_dispatch_state(self) -> bool:
        """Return whether bucket synchronization still owns unfinished dispatch state."""

        return bool(self._plan_dispatch or self._next_grad_exchange_window_idx)

    def begin_deferred_grad_sync(self) -> None:
        """Defer canonical gradient collectives until model-gradient finalization."""

        if self._defer_grad_sync_until_finalize:
            raise RuntimeError("nonuniform parallel deferred gradient sync cannot be nested")
        if self._bucket_sync_started or self._bucket_sync_epoch is not None:
            raise RuntimeError("cannot defer gradient sync after a bucket sync epoch has started")
        if self._has_pending_bucket_dispatch_state():
            raise RuntimeError("cannot defer gradient sync with uncleared bucket dispatch state")
        self._defer_grad_sync_until_finalize = True

    def end_deferred_grad_sync(self) -> None:
        """End deferred mode after the shared optimizer/scheduler decision completes."""

        if not self._defer_grad_sync_until_finalize:
            raise RuntimeError("nonuniform parallel deferred gradient sync is not active")
        if self._bucket_sync_started or self._bucket_sync_epoch is not None:
            raise RuntimeError("cannot end deferred gradient sync with an active bucket epoch")
        if self._has_pending_bucket_dispatch_state():
            raise RuntimeError(
                "cannot end deferred gradient sync with uncleared bucket dispatch state"
            )
        self._defer_grad_sync_until_finalize = False

    def _assert_bucket_membership_mutable(self) -> None:
        if self._bucket_sync_started:
            raise RuntimeError(
                "nonuniform parallel membership/epoch cannot change after the first bucket "
                "collective "
                "has started in the current step"
            )

    def _enter_bucket_sync_epoch(
        self, membership_epoch: MembershipEpoch | None = None
    ) -> MembershipEpoch:
        epoch = self._membership_epoch if membership_epoch is None else membership_epoch
        if self._bucket_sync_epoch is None:
            self._bucket_sync_epoch = epoch
            self._bucket_sync_started = True
            return epoch
        if epoch != self._bucket_sync_epoch:
            raise RuntimeError(
                "nonuniform parallel bucket MembershipEpoch mismatch: first bucket used "
                f"{self._bucket_sync_epoch}, current bucket requested {epoch}"
            )
        return epoch

    def rebuild_grad_sync_plan_after_recovery(
        self, model: list[torch.nn.Module], *, defer_sequence_hash: bool = False
    ) -> None:
        """Rebuild bucket plans and hooks after installing a recovered DDP wrapper."""

        self._assert_bucket_membership_mutable()
        if defer_sequence_hash:
            self.begin_deferred_grad_sync()
            self._pending_recovery_sequence_hash = True
        self.attach_grad_sync_hooks(model, defer_sequence_hash=defer_sequence_hash)

    def configure_parallel_state_overrides(self, data_parallel_size: int) -> None:
        """Install rank/size and process group overrides used by legacy mpu helpers."""

        # Keep this bootstrap compatibility point in sync with every legacy MPU group
        # read used by the nonuniform parallel training path.
        parallel_state.set_tensor_model_parallel_world_size(self.metadata.stage_rank.local_tp_size)
        parallel_state.set_tensor_model_parallel_rank(self.metadata.stage_rank.tp_rank)
        parallel_state.set_pipeline_model_parallel_world_size(
            self.metadata.stage_rank.local_pp_size
        )
        parallel_state.set_pipeline_model_parallel_rank(self.metadata.stage_rank.stage_id)
        parallel_state.set_data_parallel_world_size(data_parallel_size)
        parallel_state.set_data_parallel_rank(
            self.topology.layout.replica_index(self.metadata.stage_rank.replica_id)
        )
        parallel_state.set_expert_model_parallel_world_size(1)
        parallel_state.set_expert_model_parallel_rank(0)
        parallel_state.set_expert_tensor_parallel_world_size(1)
        parallel_state.set_expert_tensor_parallel_rank(0)

        parallel_state._TENSOR_MODEL_PARALLEL_GROUP = self.process_groups.tp
        parallel_state._TENSOR_MODEL_PARALLEL_GLOBAL_RANKS = list(
            nonuniform_parallel_distributed_ranks(self.metadata.tp_group)
        )
        parallel_state._PIPELINE_MODEL_PARALLEL_GROUP = self.pp_group
        parallel_state._PIPELINE_GLOBAL_RANKS = list(
            nonuniform_parallel_distributed_ranks(self.metadata.stage_leader_ranks)
        )
        parallel_state._DATA_PARALLEL_GROUP = self.process_groups.singleton
        parallel_state._DATA_PARALLEL_GROUP_WITH_CP = self.process_groups.singleton
        # Vanilla DDP setup requests the intra-partial DP group unconditionally;
        # with a single DistOpt instance vanilla aliases it to the DP-with-CP
        # group, and the executor bans distributed optimizer outright.
        parallel_state._INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP = (
            self.process_groups.singleton
        )
        parallel_state._DATA_PARALLEL_GLOBAL_RANKS = [
            nonuniform_parallel_distributed_rank(self.metadata.stage_rank.global_rank)
        ]
        parallel_state._DATA_PARALLEL_GLOBAL_RANKS_WITH_CP = [
            nonuniform_parallel_distributed_rank(self.metadata.stage_rank.global_rank)
        ]
        parallel_state._MODEL_PARALLEL_GROUP = self.process_groups.mp
        parallel_state._MODEL_PARALLEL_GLOBAL_RANKS = list(
            nonuniform_parallel_distributed_ranks(self.metadata.replica_ranks)
        )
        parallel_state._CONTEXT_PARALLEL_GROUP = self.process_groups.cp
        parallel_state._CONTEXT_PARALLEL_GLOBAL_RANKS = [
            nonuniform_parallel_distributed_rank(self.metadata.stage_rank.global_rank)
        ]
        parallel_state._TENSOR_AND_CONTEXT_PARALLEL_GROUP = self.process_groups.tp
        parallel_state._TENSOR_AND_DATA_PARALLEL_GROUP = self.process_groups.tp
        parallel_state._TENSOR_AND_DATA_PARALLEL_GROUP_WITH_CP = self.process_groups.tp
        parallel_state._EXPERT_MODEL_PARALLEL_GROUP = self.process_groups.singleton
        parallel_state._EXPERT_TENSOR_PARALLEL_GROUP = self.process_groups.singleton
        parallel_state._EXPERT_TENSOR_AND_MODEL_PARALLEL_GROUP = self.process_groups.singleton
        parallel_state._EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP = self.process_groups.singleton
        parallel_state._EXPERT_DATA_PARALLEL_GROUP = self.process_groups.singleton
        parallel_state._INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP = self.process_groups.singleton
        parallel_state._EMBEDDING_GROUP = None
        parallel_state._POSITION_EMBEDDING_GROUP = None
        parallel_state._EMBEDDING_GLOBAL_RANKS = list(
            nonuniform_parallel_distributed_ranks(self.metadata.embedding_group)
        )
        parallel_state._POSITION_EMBEDDING_GLOBAL_RANKS = list(
            nonuniform_parallel_distributed_ranks(self.metadata.position_embedding_group)
        )

    def is_pipeline_first_stage(self) -> bool:
        """Return whether this rank belongs to the first pipeline stage."""

        return self.metadata.stage_rank.stage_id == 0

    def is_pipeline_last_stage(self) -> bool:
        """Return whether this rank belongs to the last pipeline stage."""

        return self.metadata.stage_rank.stage_id == (self.metadata.stage_rank.local_pp_size - 1)

    def is_tp_leader(self) -> bool:
        """Return whether this rank leads its local TP group."""

        return self.metadata.stage_rank.tp_rank == 0

    def tp_broadcast_src_rank(self) -> int:
        """Return the distributed rank used as this TP group's broadcast source."""

        return nonuniform_parallel_distributed_rank(self.metadata.tp_group[0])

    def prev_stage_leader_rank(self) -> int:
        """Return the distributed leader rank for the previous pipeline stage."""

        if self.is_pipeline_first_stage():
            raise RuntimeError("first nonuniform parallel pipeline stage has no previous stage")
        return nonuniform_parallel_distributed_rank(
            self.metadata.stage_leader_ranks[self.metadata.stage_rank.stage_id - 1]
        )

    def next_stage_leader_rank(self) -> int:
        """Return the distributed leader rank for the next pipeline stage."""

        if self.is_pipeline_last_stage():
            raise RuntimeError("last nonuniform parallel pipeline stage has no next stage")
        return nonuniform_parallel_distributed_rank(
            self.metadata.stage_leader_ranks[self.metadata.stage_rank.stage_id + 1]
        )

    def broadcast_tensor_in_tp_group(self, tensor: torch.Tensor) -> torch.Tensor:
        """Broadcast a tensor from this stage's TP leader (blocking)."""

        work = self.broadcast_tensor_in_tp_group_async(tensor)
        if work is not None:
            work.wait()
        return tensor

    def broadcast_tensor_in_tp_group_async(self, tensor: torch.Tensor) -> Any:
        """Broadcast a tensor from this stage's TP leader, returning the async work."""

        if self.tp_group is not None and self.metadata.stage_rank.local_tp_size > 1:
            return dist.broadcast(
                tensor,
                src=self.tp_broadcast_src_rank(),
                group=self.tp_group,
                async_op=True,
            )
        return None

    def build_p2p_communicator(
        self, config: Any, *, boundary_logical_shape: tuple[int, ...] | None = None
    ) -> NonuniformPipelineCommunicator:
        """Build the boundary-resharding pipeline communicator.

        ``boundary_logical_shape`` is the REPLICATED logical boundary shape
        ``[seq / context_parallel_size, micro_batch_size, hidden_size]``; the
        communicator derives each side's sequence slice from the per-stage TP
        widths, so heterogeneous boundaries reshard instead of assuming one
        global shape.
        """

        return NonuniformPipelineCommunicator(
            self, config, boundary_logical_shape=boundary_logical_shape
        )

    def canonicalize_model_parameters_after_build(
        self, model: list[torch.nn.Module], *, base_seed: int
    ) -> None:
        """Initialize every semantic parameter from a stable full-tensor source.

        Standard Megatron initialization consumes RNG in stage-local module construction
        order. That order changes when PP/TP cuts differ across nonuniform parallel
        replicas. This pass
        replaces the local construction result with a canonical value derived from
        ``(base_seed, semantic_id)`` and then verifies that all semantic owners agree.
        """

        with torch.no_grad():
            for semantic_id, param in self._iter_semantic_parameters(model):
                self._canonicalize_one_parameter(semantic_id, param, base_seed=base_seed)
                self._verify_parameter_checksum(semantic_id, param)

    def attach_grad_sync_hooks(
        self, model: list[torch.nn.Module], *, defer_sequence_hash: bool = False
    ) -> None:
        """Build static shard plans and register DDP bucket-ready hooks."""

        self._build_static_interval_shard_plan(model, verify_sequence_hash=not defer_sequence_hash)
        for model_chunk in model:
            register_hooks = getattr(model_chunk, "register_grad_sync_hooks", None)
            if register_hooks is not None:
                register_hooks(
                    self._nonuniform_parallel_presync_bucket_group,
                    self._nonuniform_parallel_postsync_bucket_group,
                )

    def release_grad_sync_plan(self) -> None:
        """Drop parameter, slot and bucket references only at a quiescent boundary."""
        self._assert_bucket_membership_mutable()
        if self._bucket_sync_epoch is not None or self._has_pending_bucket_dispatch_state():
            raise RuntimeError("cannot release gradient plans with unfinished bucket work")
        self._param_to_shard_plan = {}
        self._param_to_name = {}
        self._plan_to_param = {}
        self._ordered_sync_plans = ()
        self._bucket_group_to_plans = {}
        self._grad_exchange_windows = ()
        self._grad_exchange_slot_pool = None
        self._plan_dispatch = {}
        self._plan_to_ar_run_id: dict[IntervalShardPlan, int] = {}
        self._bucket_ready_seq_counter = 0
        self._next_grad_exchange_window_idx = 0
        self._dispatched_sync_plan_count = 0

    def _build_static_interval_shard_plan(
        self, model: list[torch.nn.Module], *, verify_sequence_hash: bool = True
    ) -> None:
        self.release_grad_sync_plan()
        for model_chunk in model:
            named_parameters = get_attr_wrapped_model(model_chunk, "named_parameters")
            for name, param in named_parameters():
                if not getattr(param, "requires_grad", False):
                    continue
                semantic_id = self._semantic_id_for_param_name(name)
                if semantic_id is None:
                    raise RuntimeError(
                        "nonuniform parallel could not map trainable parameter "
                        f"'{name}' to a semantic id"
                    )
                partition_dim = int(getattr(param, "partition_dim", -1))
                partition_stride = int(getattr(param, "partition_stride", 1))
                is_tensor_parallel = (
                    getattr(param, "tensor_model_parallel", False) and partition_dim >= 0
                )
                interval_idx = self._sync_interval_idx_for_semantic_id(semantic_id)
                sync_degree = len(self.topology.sync_interval_rank_groups[interval_idx])
                sync_rank = (
                    self.metadata.stage_rank.tp_rank
                    if self.metadata.stage_rank.tp_rank < sync_degree
                    else None
                )
                logical_shape = tuple(param.data.shape)
                if is_tensor_parallel:
                    logical_dim = (
                        logical_shape[partition_dim] * self.metadata.stage_rank.local_tp_size
                    )
                    logical_shape = (
                        logical_shape[:partition_dim]
                        + (logical_dim,)
                        + logical_shape[partition_dim + 1 :]
                    )
                plan = IntervalShardPlan(
                    semantic_id=semantic_id,
                    interval_idx=interval_idx,
                    logical_shape=logical_shape,
                    dtype=self._param_grad_dtype(param),
                    partition_dim=partition_dim if is_tensor_parallel else None,
                    partition_stride=partition_stride,
                    comp_tp_size=self.metadata.stage_rank.local_tp_size,
                    sync_degree=sync_degree,
                    sync_rank=sync_rank,
                    activation_sharded=bool(getattr(param, "sequence_parallel", False)),
                )
                self._param_to_shard_plan[param] = plan
                self._param_to_name[param] = name

        for model_chunk in model:
            bucket_groups = list(getattr(model_chunk, "bucket_groups", ()))
            for bucket_group in bucket_groups:
                plans = []
                for bucket in bucket_group.buckets:
                    for param in bucket.params_list:
                        if param not in self._param_to_shard_plan:
                            raise RuntimeError(
                                "nonuniform parallel DDP bucket contains an unmapped "
                                "trainable parameter: "
                                f"{self._param_to_name.get(param, '<unknown>')}"
                            )
                        original_plan = self._param_to_shard_plan[param]
                        param_start, bucket_id = self._bucket_param_start_and_id(bucket, param)
                        plan = IntervalShardPlan(
                            semantic_id=original_plan.semantic_id,
                            interval_idx=original_plan.interval_idx,
                            logical_shape=original_plan.logical_shape,
                            dtype=original_plan.dtype,
                            partition_dim=original_plan.partition_dim,
                            partition_stride=original_plan.partition_stride,
                            comp_tp_size=original_plan.comp_tp_size,
                            sync_degree=original_plan.sync_degree,
                            sync_rank=original_plan.sync_rank,
                            bucket_id=bucket_id,
                            pack_offset=bucket.offset,
                            unpack_offset=param_start - bucket.offset,
                            activation_sharded=original_plan.activation_sharded,
                        )
                        self._param_to_shard_plan[param] = plan
                        self._plan_to_param[plan] = param
                        plans.append(plan)
                self._bucket_group_to_plans[id(bucket_group)] = tuple(plans)
        self._ordered_sync_plans = tuple(
            sorted(self._plan_to_param, key=self._collective_order_key)
        )
        self._build_grad_exchange_schedule()
        if verify_sequence_hash:
            self._verify_static_plan_sequence_hash()

    @staticmethod
    def _bucket_param_start_and_id(
        bucket: Any, param: torch.nn.Parameter
    ) -> tuple[int, int | None]:
        param_index = bucket.param_to_index[param]
        if len(param_index) == 2:
            param_start, _ = param_index
            bucket_id = getattr(bucket, "bucket_id", None)
        elif len(param_index) == 3:
            param_start, _, bucket_id = param_index
        else:
            raise RuntimeError(
                "nonuniform parallel expected DDP bucket param_to_index entries to be "
                f"(start, end) or (start, end, bucket_id), got {param_index}"
            )
        return param_start, bucket_id

    @staticmethod
    def _param_grad_dtype(param: torch.nn.Parameter) -> torch.dtype:
        main_grad = getattr(param, "main_grad", None)
        if main_grad is not None:
            return main_grad.dtype
        if param.grad is not None:
            return param.grad.dtype
        return param.dtype

    def _collective_order_key(self, plan: IntervalShardPlan) -> tuple[int, tuple[int, int, str]]:
        return (-plan.interval_idx, self._semantic_collective_order_key(plan.semantic_id))

    def _build_grad_exchange_schedule(self) -> None:
        """Build the static chunk/window/slot-pool gradient exchange schedule.

        The chunk grid cuts each plan's logical axis at rank-invariant
        floor-division boundaries; every TP-group member computes the same grid
        for its copy of the plan, so the per-chunk a2a sequence is uniform
        inside each TP group.

        Windows are (dtype, interval)-pure and budget-bounded WITHIN one
        (dtype, interval) group: family sync-group members hold different full
        plan lists (heterogeneous stage boundaries), so a budget cut over the
        whole rank-local list could land between two interval plans on one
        member but not another — their fused AR counts would diverge (the F1
        deadlock class). Every member's view of one interval's plan sequence
        is semantically identical, so cutting inside the group keeps runs
        family-uniform by construction.

        Window slot layout (A2): [payload regions of every STAGED plan in plan
        order][sync operands of every staging plan in plan order][aux region].
        Keeping every AR operand in one contiguous sync section is what makes
        fused AR runs possible: a run is one narrow() over consecutive plans'
        operands on one family sync group. Staging plans are DIRECT (recv
        region), STAGED (sync region), NO_EXCHANGE (whole local shard), and
        REPLICATED (whole local grad). Activation-sharded plans first stage
        into the aux tail for a fused TP sum, then copy into the sync section
        and participate in the same family reduction as replicated plans.
        """

        cap = self._exchange_window_cap_bytes
        plan_layouts: dict[IntervalShardPlan, _PlanExchangeLayout] = {}
        for plan in self._ordered_sync_plans:
            plan_layouts[plan] = self._build_plan_exchange_layout(plan, cap)
        # Packing uses the LOGICAL byte budget: rank-invariant (logical shapes
        # are identical everywhere), so window composition keeps every
        # TP-group collective sequence uniform across members.
        window_plans: list[list[IntervalShardPlan]] = []
        current: list[IntervalShardPlan] = []
        current_dtype: torch.dtype | None = None
        current_interval: int | None = None
        current_logical_bytes = 0
        for plan in self._ordered_sync_plans:
            plan_logical_bytes = self._shape_numel(plan.logical_shape) * plan.dtype.itemsize
            if current and (
                plan.dtype != current_dtype
                or plan.interval_idx != current_interval
                or current_logical_bytes + plan_logical_bytes > cap
            ):
                window_plans.append(current)
                current = []
                current_logical_bytes = 0
            current.append(plan)
            current_dtype = plan.dtype
            current_interval = plan.interval_idx
            current_logical_bytes += plan_logical_bytes
        if current:
            window_plans.append(current)
        if self._ordered_sync_plans:
            device = next(
                (
                    param.device
                    for param in (
                        self._plan_to_param.get(plan) for plan in self._ordered_sync_plans
                    )
                    if param is not None
                ),
                torch.device("cpu"),
            )
        else:
            device = torch.device("cpu")
        pool = _GradExchangeSlotPool(device=device, depth=self._exchange_ring_depth)
        grad_windows: list[GradExchangeWindow] = []
        for window_id, plans_in_window in enumerate(window_plans):
            window = GradExchangeWindow(
                window_id=window_id,
                dtype=plans_in_window[0].dtype,
                chunks=tuple(
                    chunk for plan in plans_in_window for chunk in plan_layouts[plan].chunks
                ),
                plans=tuple(plans_in_window),
            )
            payload_offset = 0
            for plan in plans_in_window:
                layout = plan_layouts[plan]
                window.plan_layouts[plan] = layout
                if layout.mode is GradExchangeMode.STAGED:
                    for kind in ("pre_send", "pre_recv", "post_send", "post_recv"):
                        layout.region_offsets[kind] = payload_offset
                        for chunk_layout in layout.chunk_layouts.values():
                            chunk_layout.region_offsets[kind] = (
                                payload_offset + chunk_layout.region_prefixes[kind]
                            )
                        payload_offset += layout.region_numels[kind]
            sync_offset = payload_offset
            ar_runs: list[_FusedARRun] = []
            run_members: list[list[IntervalShardPlan]] = []
            current_run: _FusedARRun | None = None
            for plan in plans_in_window:
                layout = plan_layouts[plan]
                if layout.mode is GradExchangeMode.DIRECT:
                    sync_numel = layout.region_numels["recv"]
                    layout.region_offsets["recv"] = sync_offset
                    for chunk_layout in layout.chunk_layouts.values():
                        chunk_layout.recv_slot_offset = (
                            sync_offset + chunk_layout.recv_region_prefix
                        )
                else:
                    sync_numel = layout.region_numels.get("sync", 0)
                    layout.region_offsets["sync"] = sync_offset
                    if layout.mode is GradExchangeMode.STAGED:
                        for chunk_layout in layout.chunk_layouts.values():
                            chunk_layout.plan_sync_offset = sync_offset
                            chunk_layout.region_offsets["sync"] = sync_offset
                layout.sync_operand_offset = sync_offset
                layout.sync_operand_numel = sync_numel
                sync_offset += sync_numel
                if plan.partition_dim is not None:
                    run_selector = plan.sync_rank
                else:
                    run_selector = 0 if plan.sync_rank == 0 else None
                if run_selector is None:
                    current_run = None
                    continue
                if (
                    current_run is not None
                    and current_run.interval_idx == plan.interval_idx
                    and current_run.sync_rank == run_selector
                ):
                    current_run.numel += sync_numel
                    current_run.plan_count += 1
                    run_members[-1].append(plan)
                else:
                    current_run = _FusedARRun(
                        interval_idx=plan.interval_idx,
                        sync_rank=run_selector,
                        slot_offset=layout.sync_operand_offset,
                        numel=sync_numel,
                        plan_count=1,
                    )
                    ar_runs.append(current_run)
                    run_members.append([plan])
            aux_offset = sync_offset
            aux_plans = []
            for plan in plans_in_window:
                layout = plan_layouts[plan]
                if not plan.activation_sharded:
                    continue
                layout.region_offsets["aux"] = aux_offset
                aux_offset += layout.region_numels.get("aux", 0)
                aux_plans.append(plan)
            window.ar_runs = tuple(ar_runs)
            window.aux_offset = sync_offset
            window.aux_numel = aux_offset - sync_offset
            window.aux_plans = tuple(aux_plans)
            window.slot_numel = aux_offset
            for run_id, members in enumerate(run_members):
                for plan in members:
                    self._plan_to_ar_run_id[plan] = run_id
            pool.register_window(window.dtype, window.window_id % pool.depth, window.slot_numel)
            grad_windows.append(window)
        self._grad_exchange_windows = tuple(grad_windows)
        self._grad_exchange_slot_pool = pool

    def _build_plan_exchange_layout(
        self, plan: IntervalShardPlan, cap: int
    ) -> "_PlanExchangeLayout":
        """Cut one plan into chunks and lay out its pooled slot regions."""

        if plan.partition_dim is None:
            # Unpartitioned plans never enter the a2a. Plain replicated plans
            # stage into the sync section and join fused AR runs on the
            # interval's sync-0 group (their family partial-sum, A2); the TP
            # broadcast afterwards stays. Activation-sharded (sequence-
            # parallel partial-sum) plans first sum the window aux region on TP,
            # then join the family reduction and TP broadcast.
            chunk = GradExchangeChunk(plan, 0, 0, 0, GradExchangeMode.REPLICATED)
            param = self._plan_to_param.get(plan)
            grad_numel = (
                self._shape_numel(tuple(param.data.shape)) if param is not None else 0
            )
            if plan.activation_sharded:
                layout = _PlanExchangeLayout(
                    plan=plan, mode=GradExchangeMode.REPLICATED, chunks=(chunk,),
                    region_numels={"sync": grad_numel},
                )
                layout.region_numels["aux"] = grad_numel
                return layout
            if grad_numel == 0:
                return _PlanExchangeLayout(
                    plan=plan, mode=GradExchangeMode.REPLICATED, chunks=(chunk,)
                )
            return _PlanExchangeLayout(
                plan=plan,
                mode=GradExchangeMode.REPLICATED,
                chunks=(chunk,),
                region_numels={"sync": grad_numel},
            )
        logical_axis = plan.logical_shape[plan.partition_dim]
        if not self._plan_requires_reshard(plan):
            # NO_EXCHANGE members still join fused AR runs: stage the whole
            # local shard into a slot "sync" region (the plan's only region,
            # so consecutive plans' operands abut inside a run).
            chunk = GradExchangeChunk(plan, 0, 0, logical_axis, GradExchangeMode.NO_EXCHANGE)
            grad_numel = self._shape_numel(tuple(self._param_for_plan(plan).data.shape))
            return _PlanExchangeLayout(
                plan=plan,
                mode=GradExchangeMode.NO_EXCHANGE,
                chunks=(chunk,),
                region_numels={"sync": grad_numel},
            )
        mode = (
            GradExchangeMode.DIRECT
            if self._plan_supports_direct_exchange(plan)
            else GradExchangeMode.STAGED
        )
        param = self._param_for_plan(plan)
        local_shape = tuple(param.data.shape)
        tail_numel = self._slice_tail_numel(local_shape, plan.partition_dim)
        itemsize = plan.dtype.itemsize
        stride = plan.partition_stride
        if local_shape[plan.partition_dim] % stride != 0:
            raise RuntimeError(
                f"nonuniform parallel parameter {plan.semantic_id} local partition axis "
                f"{local_shape[plan.partition_dim]} "
                f"is not divisible by partition_stride {stride}"
            )
        chunks: list[GradExchangeChunk] = []
        if stride == 1:
            max_axis = max(1, cap // (tail_numel * itemsize))
            chunk_count = max(1, -(-logical_axis // max_axis))
            for chunk_idx in range(chunk_count):
                start, end = self._rank_logical_range(logical_axis, chunk_count, chunk_idx)
                chunks.append(GradExchangeChunk(plan, chunk_idx, start, end - start, mode))
        else:
            piece_axis = logical_axis // stride
            max_groups = max(1, cap // (piece_axis * tail_numel * itemsize))
            chunk_count = max(1, -(-stride // max_groups))
            for chunk_idx in range(chunk_count):
                start, end = self._rank_logical_range(stride, chunk_count, chunk_idx)
                chunks.append(GradExchangeChunk(plan, chunk_idx, start, end - start, mode))
        if mode is GradExchangeMode.DIRECT:
            chunk_layouts = [self._build_direct_chunk_layout(chunk) for chunk in chunks]
            # The plan's single AR input is the contiguous concatenation of its
            # chunks' recv regions (ascending logical order by construction).
            sync_numel = sum(layout.recv_numel for layout in chunk_layouts)
            recv_prefix = 0
            for layout in chunk_layouts:
                layout.recv_region_prefix = recv_prefix
                recv_prefix += layout.recv_numel
            return _PlanExchangeLayout(
                plan=plan,
                mode=mode,
                chunks=tuple(chunks),
                chunk_layouts=dict(zip(chunks, chunk_layouts)),
                region_numels={"recv": sync_numel},
            )
        chunk_layouts = [self._build_staged_chunk_layout(chunk) for chunk in chunks]
        region_numels = {kind: 0 for kind in _StagedChunkLayout.region_kinds}
        region_numels["sync"] = 0
        owned_total = self._plan_owned_axis_length(plan)
        for layout in chunk_layouts:
            # sync accumulates LAST so the plan's AR operand abuts the next
            # plan's inside one fused AR run (A2).
            for kind in ("pre_send", "pre_recv", "post_send", "post_recv"):
                layout.region_prefixes[kind] = region_numels[kind]
                region_numels[kind] += layout.region_numels[kind]
            layout.region_prefixes["sync"] = region_numels["sync"]
            region_numels["sync"] += layout.region_numels["sync"]
            layout.plan_sync_owned_len = owned_total
            layout.plan_sync_numel = owned_total * self._slice_tail_numel(
                tuple(self._param_for_plan(plan).data.shape), plan.partition_dim
            )
        return _PlanExchangeLayout(
            plan=plan,
            mode=mode,
            chunks=tuple(chunks),
            chunk_layouts=dict(zip(chunks, chunk_layouts)),
            region_numels=region_numels,
        )

    def _plan_owned_axis_length(self, plan: IntervalShardPlan) -> int:
        """Owned axis length of the whole plan in local-shard memory order."""

        assert plan.partition_dim is not None
        logical_axis = plan.logical_shape[plan.partition_dim]
        if plan.sync_rank is None:
            return 0
        if plan.partition_stride == 1:
            owned_start, owned_end = owner_range(
                logical_axis, sync_degree=plan.sync_degree, sync_rank=plan.sync_rank
            )
            return owned_end - owned_start
        piece_axis = logical_axis // plan.partition_stride
        owned_piece = owner_range(
            piece_axis, sync_degree=plan.sync_degree, sync_rank=plan.sync_rank
        )
        return plan.partition_stride * (owned_piece[1] - owned_piece[0])

    def _plan_supports_direct_exchange(self, plan: IntervalShardPlan) -> bool:
        """Return whether a reshard plan supports zero-copy a2a on main_grad.

        DIRECT a2a input/output are flat slices of main_grad, so the partition
        axis must be the flat-major axis (all leading local dims trivial) and
        the TP-group peer order must equal ascending logical TP rank.
        """

        if plan.partition_stride != 1:
            return False
        tp_size = self.metadata.stage_rank.local_tp_size
        if self._tp_group_rank_order() != tuple(range(tp_size)):
            return False
        local_shape = tuple(self._param_for_plan(plan).data.shape)
        return self._shape_numel(local_shape[: plan.partition_dim]) == 1

    def _build_direct_chunk_layout(self, chunk: GradExchangeChunk) -> _DirectChunkLayout:
        plan = chunk.plan
        assert plan.partition_dim is not None
        tp_size = self.metadata.stage_rank.local_tp_size
        tp_rank = self.metadata.stage_rank.tp_rank
        local_shape = tuple(self._param_for_plan(plan).data.shape)
        tail_numel = self._slice_tail_numel(local_shape, plan.partition_dim)
        logical_axis = plan.logical_shape[plan.partition_dim]
        shard_start, shard_end = self._rank_logical_range(logical_axis, tp_size, tp_rank)
        chunk_start = max(chunk.axis_start, shard_start)
        chunk_end = min(chunk.axis_end, shard_end)
        overlap = max(0, chunk_end - chunk_start)
        send_splits: list[int] = []
        for peer_rank in range(tp_size):
            peer_start, peer_end = self._rank_logical_range(
                logical_axis, plan.sync_degree, peer_rank
            )
            send_splits.append(
                max(0, min(chunk_end, peer_end) - max(chunk_start, peer_start)) * tail_numel
            )
        # Always a full peer-vector of splits (zeros for non-owners): the
        # a2a split tables describe every peer position, never a shorter list.
        recv_splits = [0] * tp_size
        if plan.sync_rank is not None:
            owned_start, owned_end = self._rank_logical_range(
                logical_axis, plan.sync_degree, plan.sync_rank
            )
            owned_start = max(owned_start, chunk.axis_start)
            owned_end = min(owned_end, chunk.axis_end)
            for peer_rank in range(tp_size):
                peer_start, peer_end = self._rank_logical_range(
                    logical_axis, tp_size, peer_rank
                )
                recv_splits[peer_rank] = (
                    max(0, min(owned_end, peer_end) - max(owned_start, peer_start))
                    * tail_numel
                )
        return _DirectChunkLayout(
            main_grad_offset=(chunk_start - shard_start) * tail_numel if overlap else 0,
            main_grad_numel=overlap * tail_numel,
            recv_numel=sum(recv_splits),
            send_splits=tuple(send_splits),
            recv_splits=tuple(recv_splits),
        )

    def _build_staged_chunk_layout(self, chunk: GradExchangeChunk) -> _StagedChunkLayout:
        plan = chunk.plan
        pieces_by_kind = self._chunk_exchange_pieces(chunk)
        group_peer_order = self._tp_group_rank_order()
        tensor_start_attrs = {
            "pre_send": "src_start",
            "pre_recv": "dst_start",
            "post_send": "src_start",
            "post_recv": "dst_start",
        }
        splits: dict[str, tuple[int, ...]] = {}
        fused_pieces: dict[str, tuple[FusedShardExchangePiece, ...]] = {}
        numels: dict[str, int] = {}
        for kind in ("pre_send", "pre_recv", "post_send", "post_recv"):
            kind_pieces, kind_splits = self._build_fused_pieces_by_peer(
                pieces_by_kind[kind],
                group_peer_order=group_peer_order,
                tensor_start_attr=tensor_start_attrs[kind],
            )
            fused_pieces[kind] = kind_pieces
            splits[kind] = tuple(kind_splits)
            numels[kind] = sum(kind_splits)
        # The sync region holds the owner's reduced shard slice for this chunk:
        # byte-for-byte the pre_recv content, laid out in sync-shard order. It
        # has no a2a splits or pieces of its own.
        numels["sync"] = numels["pre_recv"]
        return _StagedChunkLayout(
            region_numels=numels,
            splits=splits,
            pieces=fused_pieces,
        )

    def _chunk_exchange_pieces(
        self, chunk: GradExchangeChunk
    ) -> dict[str, list[tuple[IntervalShardPlan, ShardExchangePiece]]]:
        """Compute the static staged exchange pieces of one chunk, per region kind."""

        plan = chunk.plan
        assert plan.partition_dim is not None
        tp_size = self.metadata.stage_rank.local_tp_size
        tp_rank = self.metadata.stage_rank.tp_rank
        sync_degree = plan.sync_degree
        pieces = {kind: [] for kind in _StagedChunkLayout.region_kinds}

        def add_pair(kind_send, kind_recv, piece):
            pieces[kind_send].append((plan, piece))
            pieces[kind_recv].append(
                (
                    plan,
                    ShardExchangePiece(
                        peer_rank=piece.peer_rank,
                        src_start=piece.dst_start,
                        dst_start=piece.src_start,
                        length=piece.length,
                    ),
                )
            )

        if plan.partition_stride == 1:
            logical_axis = plan.logical_shape[plan.partition_dim]
            shard = shard_range(logical_axis, tp_size=tp_size, tp_rank=tp_rank)
            owned = (
                owner_range(logical_axis, sync_degree=sync_degree, sync_rank=plan.sync_rank)
                if plan.sync_rank is not None
                else None
            )
            for peer_rank in range(sync_degree):
                peer = owner_range(logical_axis, sync_degree=sync_degree, sync_rank=peer_rank)
                for piece in self._clipped_exchange_pieces(
                    chunk.axis_start, chunk.axis_end, src=shard, dst=peer
                ):
                    add_pair(
                        "pre_send",
                        "post_recv",
                        ShardExchangePiece(
                            peer_rank=peer_rank,
                            src_start=piece.src_start,
                            dst_start=piece.dst_start,
                            length=piece.length,
                        ),
                    )
            if owned is not None:
                for peer_rank in range(tp_size):
                    peer = shard_range(logical_axis, tp_size=tp_size, tp_rank=peer_rank)
                    for piece in self._clipped_exchange_pieces(
                        chunk.axis_start, chunk.axis_end, src=peer, dst=owned
                    ):
                        add_pair(
                            "pre_recv",
                            "post_send",
                            ShardExchangePiece(
                                peer_rank=peer_rank,
                                src_start=piece.src_start,
                                dst_start=piece.dst_start,
                                length=piece.length,
                            ),
                        )
        else:
            stride = plan.partition_stride
            logical_axis = plan.logical_shape[plan.partition_dim]
            piece_axis = logical_axis // stride
            shard_piece = shard_range(piece_axis, tp_size=tp_size, tp_rank=tp_rank)
            owned_piece = (
                owner_range(piece_axis, sync_degree=sync_degree, sync_rank=plan.sync_rank)
                if plan.sync_rank is not None
                else None
            )
            groups = range(chunk.axis_start, chunk.axis_end)
            for peer_rank in range(sync_degree):
                peer_piece = owner_range(
                    piece_axis, sync_degree=sync_degree, sync_rank=peer_rank
                )
                for piece in self._strided_group_pieces(
                    groups, src=shard_piece, dst=peer_piece
                ):
                    add_pair(
                        "pre_send",
                        "post_recv",
                        ShardExchangePiece(
                            peer_rank=peer_rank,
                            src_start=piece.src_start,
                            dst_start=piece.dst_start,
                            length=piece.length,
                        ),
                    )
            if owned_piece is not None:
                for peer_rank in range(tp_size):
                    peer_piece = shard_range(piece_axis, tp_size=tp_size, tp_rank=peer_rank)
                    for piece in self._strided_group_pieces(
                        groups, src=peer_piece, dst=owned_piece
                    ):
                        add_pair(
                            "pre_recv",
                            "post_send",
                            ShardExchangePiece(
                                peer_rank=peer_rank,
                                src_start=piece.src_start,
                                dst_start=piece.dst_start,
                                length=piece.length,
                            ),
                        )
        return pieces

    @staticmethod
    def _clipped_exchange_pieces(
        clip_start: int, clip_end: int, *, src: tuple[int, int], dst: tuple[int, int]
    ) -> tuple[ShardExchangePiece, ...]:
        start = max(clip_start, src[0], dst[0])
        end = min(clip_end, src[1], dst[1])
        if end <= start:
            return ()
        return (
            ShardExchangePiece(
                peer_rank=-1,
                src_start=start - src[0],
                dst_start=start - dst[0],
                length=end - start,
            ),
        )

    @staticmethod
    def _strided_group_pieces(
        groups: range, *, src: tuple[int, int], dst: tuple[int, int]
    ) -> tuple[ShardExchangePiece, ...]:
        start = max(src[0], dst[0])
        end = min(src[1], dst[1])
        if end <= start:
            return ()
        src_span = src[1] - src[0]
        dst_span = dst[1] - dst[0]
        return tuple(
            ShardExchangePiece(
                peer_rank=-1,
                src_start=group * src_span + start - src[0],
                dst_start=group * dst_span + start - dst[0],
                length=end - start,
            )
            for group in groups
        )

    def _build_fused_pieces_by_peer(
        self,
        pieces: list[tuple[IntervalShardPlan, ShardExchangePiece]],
        *,
        group_peer_order: tuple[int, ...],
        tensor_start_attr: str,
    ) -> tuple[tuple[FusedShardExchangePiece, ...], list[int]]:
        fused_pieces: list[FusedShardExchangePiece] = []
        splits = [0] * len(group_peer_order)
        cursor = 0
        for group_peer_index, peer_rank in enumerate(group_peer_order):
            for plan, piece in pieces:
                if piece.peer_rank != peer_rank:
                    continue
                param = self._param_for_plan(plan)
                assert plan.partition_dim is not None
                tail_numel = self._slice_tail_numel(tuple(param.data.shape), plan.partition_dim)
                size = piece.length * tail_numel
                fused_pieces.append(
                    FusedShardExchangePiece(
                        plan=plan,
                        buffer_offset=cursor,
                        tensor_start=getattr(piece, tensor_start_attr),
                        length=piece.length,
                    )
                )
                splits[group_peer_index] += size
                cursor += size
        return tuple(fused_pieces), splits

    def _tp_group_rank_order(self) -> tuple[int, ...]:
        """Return logical TP ranks in the process group's peer-index order."""

        tp_size = self.metadata.stage_rank.local_tp_size
        if self.process_groups.nonuniform_parallel_reshard_pre is None or tp_size <= 1:
            return tuple(range(tp_size))
        try:
            group_global_ranks = tuple(
                dist.get_process_group_ranks(self.process_groups.nonuniform_parallel_reshard_pre)
            )
        except Exception:
            group_global_ranks = nonuniform_parallel_distributed_ranks(self.metadata.tp_group)
        global_to_logical_rank = {
            nonuniform_parallel_distributed_rank(global_rank): logical_rank
            for logical_rank, global_rank in enumerate(self.metadata.tp_group)
        }
        try:
            return tuple(global_to_logical_rank[global_rank] for global_rank in group_global_ranks)
        except KeyError as exc:
            raise RuntimeError(
                "nonuniform parallel TP process group contains a rank outside the "
                "runtime metadata TP group: "
                f"group_ranks={group_global_ranks}, tp_group={self.metadata.tp_group}"
            ) from exc

    @staticmethod
    def _shape_numel(shape: tuple[int, ...]) -> int:
        numel = 1
        for dim in shape:
            numel *= dim
        return numel

    @staticmethod
    def _slice_tail_numel(shape: tuple[int, ...], axis: int) -> int:
        numel = 1
        for idx, dim in enumerate(shape):
            if idx != axis:
                numel *= dim
        return numel

    @staticmethod
    def _rank_logical_range(length: int, degree: int, rank: int) -> tuple[int, int]:
        return ((rank * length) // degree, ((rank + 1) * length) // degree)

    def _iter_semantic_parameters(
        self, model: list[torch.nn.Module]
    ) -> list[tuple[ParameterSemanticId, torch.nn.Parameter]]:
        items: list[tuple[ParameterSemanticId, torch.nn.Parameter]] = []
        for model_chunk in model:
            named_parameters = get_attr_wrapped_model(model_chunk, "named_parameters")
            for name, param in named_parameters():
                semantic_id = self._semantic_id_for_param_name(name)
                if semantic_id is None:
                    continue
                items.append((semantic_id, param))
        return sorted(items, key=lambda item: item[0])

    def _canonicalize_one_parameter(
        self, semantic_id: ParameterSemanticId, param: torch.nn.Parameter, *, base_seed: int
    ) -> None:
        partition_dim = int(getattr(param, "partition_dim", -1))
        partition_stride = int(getattr(param, "partition_stride", 1))
        is_tensor_parallel = getattr(param, "tensor_model_parallel", False) and partition_dim >= 0
        if is_tensor_parallel:
            canonical_full = self._make_canonical_full_parameter(
                semantic_id,
                param,
                base_seed=base_seed,
                partition_dim=partition_dim,
                partition_stride=partition_stride,
            )
            local_value = split_partitioned_tensor(
                canonical_full,
                local_tp_size=self.metadata.stage_rank.local_tp_size,
                tp_rank=self.metadata.stage_rank.tp_rank,
                partition_dim=partition_dim,
                partition_stride=partition_stride,
            )
            param.data.copy_(local_value)
            return

        canonical_value = self._make_canonical_replicated_parameter(
            semantic_id, param, base_seed=base_seed
        )
        param.data.copy_(canonical_value)

    def _make_canonical_full_parameter(
        self,
        semantic_id: ParameterSemanticId,
        param: torch.nn.Parameter,
        *,
        base_seed: int,
        partition_dim: int,
        partition_stride: int,
    ) -> torch.Tensor:
        local_tp_size = self.metadata.stage_rank.local_tp_size
        gathered_shards = [torch.empty_like(param.data) for _ in range(local_tp_size)]
        if self.tp_group is not None and local_tp_size > 1:
            dist.all_gather(gathered_shards, param.data, group=self.tp_group)
        else:
            gathered_shards[0].copy_(param.data)
        full_param = gather_partitioned_tensor(
            tuple(gathered_shards), partition_dim=partition_dim, partition_stride=partition_stride
        )
        if self.is_tp_leader():
            self._initialize_canonical_tensor(semantic_id, param, full_param, base_seed=base_seed)
        if self.tp_group is not None and local_tp_size > 1:
            dist.broadcast(full_param, src=self.tp_broadcast_src_rank(), group=self.tp_group)
        return full_param

    def _make_canonical_replicated_parameter(
        self, semantic_id: ParameterSemanticId, param: torch.nn.Parameter, *, base_seed: int
    ) -> torch.Tensor:
        canonical_value = torch.empty_like(param.data)
        if self.is_tp_leader():
            self._initialize_canonical_tensor(
                semantic_id, param, canonical_value, base_seed=base_seed
            )
        self.broadcast_tensor_in_tp_group(canonical_value)
        return canonical_value

    def _initialize_canonical_tensor(
        self,
        semantic_id: ParameterSemanticId,
        param: torch.nn.Parameter,
        tensor: torch.Tensor,
        *,
        base_seed: int,
    ) -> None:
        init_method = getattr(param, "_nonuniform_parallel_init_method", None)
        init_fill = getattr(param, "_nonuniform_parallel_init_fill", None)
        if init_method is not None:
            devices = [torch.cuda.current_device()] if tensor.is_cuda else []
            with torch.random.fork_rng(devices=devices, enabled=True):
                seed = self._seed_for_semantic_id(base_seed, semantic_id)
                torch.manual_seed(seed)
                if tensor.is_cuda:
                    torch.cuda.manual_seed(seed)
                init_method(tensor)
            return
        if (
            init_fill == "zeros"
            or semantic_id.parameter_path == "bias"
            or semantic_id.parameter_path.endswith(".bias")
        ):
            tensor.zero_()
            return
        if (
            semantic_id.parameter_path == "weight" or semantic_id.parameter_path.endswith(".weight")
        ) and (
            semantic_id.component == "final_norm"
            or "layernorm" in semantic_id.parameter_path.lower()
            or "norm" in semantic_id.parameter_path.lower()
        ):
            tensor.fill_(1.0)
            return
        raise RuntimeError(
            "nonuniform parallel canonical initialization could not determine init method for "
            f"{semantic_id}"
        )

    @staticmethod
    def _seed_for_semantic_id(base_seed: int, semantic_id: ParameterSemanticId) -> int:
        digest = sha256(f"{base_seed}:{semantic_id!r}".encode("utf-8")).digest()
        # Keep the seed in PyTorch's accepted signed 64-bit range.
        return int.from_bytes(digest[:8], byteorder="little", signed=False) % (2**63 - 1)

    def _verify_parameter_checksum(
        self, semantic_id: ParameterSemanticId, param: torch.nn.Parameter
    ) -> None:
        if not self._verify_canonical_checksums:
            return
        checksum = self._canonical_parameter_checksum(param)
        interval_idx = self._sync_interval_idx_for_semantic_id(semantic_id)
        if self.is_tp_leader():
            checksum_min = checksum.clone()
            checksum_max = checksum.clone()
            group = self.process_groups.sync_interval_leaders[interval_idx]
            if group is not None and group.size() > 1:
                dist.all_reduce(checksum_min, op=dist.ReduceOp.MIN, group=group)
                dist.all_reduce(checksum_max, op=dist.ReduceOp.MAX, group=group)
            if not torch.equal(checksum_min, checksum_max):
                raise RuntimeError(
                    f"nonuniform parallel canonical checksum mismatch for {semantic_id}: "
                    f"min={checksum_min.item()} max={checksum_max.item()}"
                )

    def _canonical_parameter_checksum(self, param: torch.nn.Parameter) -> torch.Tensor:
        partition_dim = int(getattr(param, "partition_dim", -1))
        partition_stride = int(getattr(param, "partition_stride", 1))
        is_tensor_parallel = getattr(param, "tensor_model_parallel", False) and partition_dim >= 0
        if is_tensor_parallel:
            local_tp_size = self.metadata.stage_rank.local_tp_size
            gathered_shards = [torch.empty_like(param.data) for _ in range(local_tp_size)]
            if self.tp_group is not None and local_tp_size > 1:
                dist.all_gather(gathered_shards, param.data, group=self.tp_group)
            else:
                gathered_shards[0].copy_(param.data)
            checksum_tensor = gather_partitioned_tensor(
                tuple(gathered_shards),
                partition_dim=partition_dim,
                partition_stride=partition_stride,
            )
        else:
            checksum_tensor = param.data
        checksum_bytes = (
            checksum_tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        )
        digest = sha256(checksum_bytes).digest()
        checksum_value = int.from_bytes(digest[:8], byteorder="little", signed=False) % (2**62)
        return torch.tensor([checksum_value], dtype=torch.long, device=param.device)

    def finalize_model_grads(
        self,
        model: list[torch.nn.Module],
        num_tokens: torch.Tensor | None = None,
        pg_collection: ProcessGroupCollection | None = None,
        force_all_reduce: bool | None = False,
    ) -> None:
        """Finish singleton DDP sync, then synchronize gradients across replicas."""

        if self._recovery_grad_sync_enter_callback is not None:
            callback = self._recovery_grad_sync_enter_callback
            self._recovery_grad_sync_enter_callback = None
            callback()
        if self._pending_recovery_sequence_hash:
            self._verify_gradient_sync_sequence(self._ordered_sync_plans)
            self._pending_recovery_sequence_hash = False
            self._defer_grad_sync_until_finalize = False
        config = get_model_config(model[0])
        if config.timers is not None:
            config.timers('all-grads-sync', log_level=1).start(barrier=config.barrier_with_L1_time)
        for model_chunk in model:
            model_chunk.finish_grad_sync(force_all_reduce=force_all_reduce)
        if config.timers is not None:
            config.timers('all-grads-sync').stop()

        self._finish_ready_sync_plans()
        if not config.calculate_per_token_loss:
            scaling = 1.0 / self.topology.layout.total_num_microbatches
            for model_chunk in model:
                model_chunk.scale_gradients(scaling)
        self._scale_grads_by_num_tokens(model, num_tokens)
        self._reset_model_temporary_tensors(config, model)
        self.complete_grad_sync_epoch()

    def _verify_static_plan_sequence_hash(self) -> None:
        """Check static nonuniform parallel bucket sequence agreement at initialization."""

        self._verify_gradient_sync_sequence(self._ordered_sync_plans)

    def _verify_gradient_sync_sequence(self, plans: tuple[IntervalShardPlan, ...]) -> None:
        """Check that participating ranks agree on the gradient collective order.

        The sync engine progresses buckets in a single global order. Non-owner ranks
        are no-ops for intervals they do not own, but all ranks that enter a concrete
        TP group or interval-leader group must enter collectives in the same sequence.
        This hash check catches accidental local parameter-order drift before a mismatched
        all-gather/all-reduce can deadlock. Tokens carry the fused-AR run id (A2), so
        members of one sync group also prove they computed identical run boundaries.
        """

        def _plain_token(plan: IntervalShardPlan) -> str:
            # Semantic (rank-invariant) identity: heterogeneous family
            # members hold different plan lists, so nothing rank-local (the
            # plan's position in this rank's collective order, its bucket
            # offsets) may enter a cross-rank hash.
            return (
                f"{plan.interval_idx}:"
                f"{plan.semantic_id.component}:"
                f"{plan.semantic_id.layer_id}:"
                f"{plan.semantic_id.parameter_path}"
            )

        # Run ids are uniform per family sync group but NOT per TP group
        # (members beyond the sync degree solo their plans), so only the
        # interval-leader check carries the fused-run suffix (A2).
        def _run_token(plan: IntervalShardPlan) -> str:
            run_id = self._plan_to_ar_run_id.get(plan)
            suffix = f"|run={run_id}" if run_id is not None else "|solo"
            return f"{_plain_token(plan)}{suffix}"

        self._verify_sequence_hash(
            "local TP gradient sync",
            (_plain_token(plan) for plan in plans),
            group=self.tp_group,
        )
        if not self.is_tp_leader():
            return
        owned_interval_indices = sorted({plan.interval_idx for plan in plans})
        for interval_idx in owned_interval_indices:
            group = self.process_groups.sync_interval_leaders[interval_idx]
            self._verify_sequence_hash(
                f"interval {interval_idx} leader gradient sync",
                (_run_token(plan) for plan in plans if plan.interval_idx == interval_idx),
                group=group,
            )

    def _verify_sequence_hash(self, label: str, tokens, *, group: Any) -> None:
        checksum = self._sequence_hash_tensor(tuple(tokens))
        checksum_min = checksum.clone()
        checksum_max = checksum.clone()
        # Sentinel group handles (e.g. -100 for ranks outside a split group)
        # mean this rank has no partners on that group: nothing to agree on.
        if group is not None and hasattr(group, "size") and group.size() > 1:
            dist.all_reduce(checksum_min, op=dist.ReduceOp.MIN, group=group)
            dist.all_reduce(checksum_max, op=dist.ReduceOp.MAX, group=group)
        if not torch.equal(checksum_min, checksum_max):
            raise RuntimeError(
                f"nonuniform parallel {label} sequence hash mismatch: "
                f"min={checksum_min.item()} max={checksum_max.item()}"
            )

    def _sequence_hash_tensor(self, tokens: tuple[str, ...]) -> torch.Tensor:
        digest = sha256("\n".join(tokens).encode("utf-8")).digest()
        checksum_value = int.from_bytes(digest[:8], byteorder="little", signed=False) % (2**62)
        device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        return torch.tensor([checksum_value], dtype=torch.long, device=device)

    @staticmethod
    def _semantic_collective_order_key(semantic_id: ParameterSemanticId) -> tuple[int, int, str]:
        component_order = {"embedding": 0, "decoder": 1, "final_norm": 2, "output": 3}
        layer_id = -1 if semantic_id.layer_id is None else semantic_id.layer_id
        return (-component_order[semantic_id.component], -layer_id, semantic_id.parameter_path)

    @staticmethod
    def _param_grad_tensor(param: torch.nn.Parameter) -> torch.Tensor | None:
        main_grad = getattr(param, "main_grad", None)
        if main_grad is not None:
            return main_grad
        return param.grad

    def _semantic_id_for_param_name(self, name: str) -> ParameterSemanticId | None:
        normalized_name = name
        while normalized_name.startswith("module."):
            normalized_name = normalized_name.removeprefix("module.")
        if normalized_name.startswith("decoder.layers."):
            if self.metadata.layer_start is None:
                raise ValueError(
                    "nonuniform parallel decoder parameter mapping requires layer_start metadata"
                )
            return semantic_id_for_dense_gpt_parameter_name(
                name, decoder_layer_offset=self.metadata.layer_start
            )
        return semantic_id_for_dense_gpt_parameter_name(name)

    def _sync_interval_idx_for_semantic_id(self, semantic_id: ParameterSemanticId) -> int:
        if semantic_id.component == "embedding":
            return 0
        if semantic_id.component in {"final_norm", "output"}:
            return len(self.topology.stage_family_groups) - 1
        assert semantic_id.layer_id is not None
        return self.topology.layout.interval_index_for_layer(semantic_id.layer_id)

    def _nonuniform_parallel_presync_bucket_group(
        self,
        bucket_group: Any,
        *,
        async_op: bool,
        force_all_reduce: bool,
        membership_epoch: MembershipEpoch | None = None,
    ):
        # The nonuniform parallel grad-sync DAG fully owns this bucket group's collectives,
        # so the DDP-provided async_op / force_all_reduce are intentionally ignored: every
        # stage always runs async on its dedicated stream and never falls back to the default
        # DDP all-reduce.
        del async_op, force_all_reduce
        self._enter_bucket_sync_epoch(membership_epoch)
        bucket_key = id(bucket_group)
        plans = self._bucket_group_to_plans.get(bucket_key)
        if plans is None:
            raise RuntimeError(
                "nonuniform parallel bucket-ready hook received an unknown DDP bucket group"
            )
        _sink = nonuniform_parallel_profiling.get_sink()
        _timing = _sink is not None and _sink.recording
        if _timing:
            ready_event = self._record_current_stream_event(enable_timing=True)
        else:
            ready_event = self._record_current_stream_event()
        ready_seq = self._bucket_ready_seq_counter
        self._bucket_ready_seq_counter += 1
        for plan in plans:
            self._plan_dispatch[plan] = _PlanDispatchState(
                ready_event=ready_event, ready_seq=ready_seq
            )
        if self._defer_grad_sync_until_finalize:
            post_done_events, works = (), []
        else:
            post_done_events, works = self._progress_ready_sync_plans(async_op=True)
        return _NonuniformParallelBucketWorkHandle(
            post_done_events,
            tuple(work for work in works if work is not None),
            lambda: self._finalize_nonuniform_parallel_bucket_group(bucket_group),
        )

    def _nonuniform_parallel_postsync_bucket_group(self, bucket_group: Any, handle: Any) -> None:
        return None

    def _finalize_nonuniform_parallel_bucket_group(self, bucket_group: Any) -> None:
        return None

    def _progress_ready_sync_plans(self, *, async_op: bool) -> tuple[tuple[Any, ...], list[Any]]:
        """Dispatch ready windows in static order.

        A window dispatches only after every earlier window has dispatched and
        every plan owning one of its chunks is ready; within the window chunks
        dispatch in static order, so per-group collective sequences stay
        identical on every rank.
        """

        post_done_events: list[Any] = []
        works: list[Any] = []
        while self._next_grad_exchange_window_idx < len(self._grad_exchange_windows):
            window = self._grad_exchange_windows[self._next_grad_exchange_window_idx]
            gating_event = None
            gating_seq = -1
            for plan in window.plans:
                dispatch_state = self._plan_dispatch.get(plan)
                if dispatch_state is None:
                    return tuple(post_done_events), works
                if dispatch_state.ready_seq >= gating_seq:
                    gating_seq = dispatch_state.ready_seq
                    gating_event = dispatch_state.ready_event
            post_done_event, window_works = self._dispatch_grad_exchange_window(
                window, gating_event=gating_event, async_op=async_op
            )
            self._next_grad_exchange_window_idx += 1
            for plan in window.plans:
                self._plan_dispatch[plan].post_done_event = post_done_event
                self._dispatched_sync_plan_count += 1
            post_done_events.append(post_done_event)
            works.extend(window_works)
        return tuple(post_done_events), works

    def _finish_ready_sync_plans(self) -> None:
        self._progress_ready_sync_plans(async_op=True)
        if self._dispatched_sync_plan_count != len(self._ordered_sync_plans):
            missing_window = self._grad_exchange_windows[
                self._next_grad_exchange_window_idx
            ]
            missing_plan = missing_window.plans[0]
            raise RuntimeError(
                "nonuniform parallel gradient sync finalized before all canonical "
                f"plans were ready; first missing plan is {missing_plan.semantic_id}"
            )
        current_stream = torch.cuda.current_stream() if torch.cuda.is_available() else None
        if current_stream is not None:
            for dispatch_state in self._plan_dispatch.values():
                event = dispatch_state.post_done_event
                if event is not None:
                    current_stream.wait_event(event)

    def _dispatch_grad_exchange_window(
        self, window: GradExchangeWindow, *, gating_event: Any, async_op: bool
    ) -> tuple[Any, list[Any]]:
        """Run one window's pre/sync/post pipeline on the dedicated streams.

        Pre/post a2as run per chunk (TP-group-uniform grid). The family-sync
        AR runs once per FUSED RUN over the contiguous sync section (A2):
        consecutive staging plans on one sync group reduce in a single
        collective, so family members with different TP widths still enter
        identical group sequences (run identity is logical). Staging plans
        (DIRECT recv region, STAGED sync region, NO_EXCHANGE and plain
        REPLICATED whole-grad staging) write their operands on the pre stream;
        the post stream unstages them after the run ARs. Activation-sharded
        (sequence-parallel partial-sum) plans stage into the aux tail and
        reduce once per window on TP before staging into the family operands.
        All REPLICATED plans broadcast the family result after unstaging. Slot safety: the pre stream waits
        the residue ring event recorded by the previous window on this (dtype,
        window_id %% depth) slot before any a2a writes into it, and the post
        stream records one event per window that both plan completion and the
        next ring user chain from.
        """

        works: list[Any] = []
        pool = self._grad_exchange_slot_pool
        slot_flat = None
        residue = window.window_id % pool.depth
        _dbg = self._exchange_debug
        _paranoid = self._exchange_paranoid

        def _paranoid_sync(phase: str) -> None:
            if _paranoid:
                torch.cuda.synchronize()
                print(
                    f"[nu-paranoid] rank={self.metadata.stage_rank.global_rank} "
                    f"window={window.window_id} {phase} synced",
                    flush=True,
                )

        if _dbg:
            self._exchange_debug_seq = getattr(self, "_exchange_debug_seq", 0) + 1
            print(
                f"[nu-xchg] rank={self.metadata.stage_rank.global_rank} "
                f"seq={self._exchange_debug_seq} window={window.window_id} "
                f"slot_numel={window.slot_numel} residue={residue}",
                flush=True,
            )
        if window.slot_numel:
            slot_flat = pool.buffer_for(window.dtype, residue).view(-1)
        else:
            # Every plan in this window is zero-footprint for this rank; the
            # anchor still gives the per-chunk a2a geometry well-formed (empty)
            # send/recv regions.
            slot_flat = pool.empty_for(window.dtype)
        pre_stream = self._nonuniform_parallel_pre_reshard_stream
        sync_stream = self._nonuniform_parallel_grad_sync_stream
        post_stream = self._nonuniform_parallel_post_reshard_stream

        _sink = nonuniform_parallel_profiling.get_sink()
        _timing = _sink is not None and _sink.recording
        _dispatch_event = (
            self._record_current_stream_event(enable_timing=True) if _timing else None
        )

        def _stage_whole_grad(plan: IntervalShardPlan, plan_layout: "_PlanExchangeLayout") -> None:
            grad = self._param_grad_tensor(self._param_for_plan(plan))
            if grad is None:
                raise RuntimeError(
                    "nonuniform parallel grad exchange requires a materialized "
                    f"gradient for {plan.semantic_id}"
                )
            staged = slot_flat.narrow(
                0, plan_layout.sync_operand_offset, plan_layout.sync_operand_numel
            )
            staged.copy_(grad.view(-1))

        with self._stream_context(pre_stream):
            self._wait_event_on_stream(pre_stream, gating_event)
            if window.slot_numel:
                self._wait_event_on_stream(
                    pre_stream, pool.last_post_events.get((window.dtype, residue))
                )
            for plan in window.plans:
                plan_layout = window.plan_layouts[plan]
                if plan_layout.mode is GradExchangeMode.REPLICATED:
                    if not plan.activation_sharded and plan_layout.region_numels.get("sync"):
                        _stage_whole_grad(plan, plan_layout)
                    continue
                if plan_layout.mode is GradExchangeMode.NO_EXCHANGE:
                    _stage_whole_grad(plan, plan_layout)
                    continue
                for chunk in plan_layout.chunks:
                    if _dbg:
                        layout = plan_layout.chunk_layouts[chunk]
                        if isinstance(layout, _StagedChunkLayout):
                            detail = f"regions={layout.region_numels}"
                        else:
                            detail = f"grad={layout.main_grad_numel} recv={layout.recv_numel}"
                        print(
                            f"[nu-xchg] rank={self.metadata.stage_rank.global_rank} "
                            f"PRE window={window.window_id} plan={plan.semantic_id} "
                            f"chunk={chunk.chunk_idx} mode={plan_layout.mode.name} "
                            f"{detail}",
                            flush=True,
                        )
                    work = self._dispatch_chunk_pre_reshard(
                        chunk, plan_layout.chunk_layouts[chunk], slot_flat, async_op=async_op
                    )
                    if work is not None:
                        works.append(work)
            for plan in window.aux_plans:
                plan_layout = window.plan_layouts[plan]
                grad = self._param_grad_tensor(self._param_for_plan(plan))
                if grad is None:
                    raise RuntimeError(
                        "nonuniform parallel grad exchange requires a materialized "
                        f"gradient for {plan.semantic_id}"
                    )
                staged = slot_flat.narrow(
                    0,
                    plan_layout.region_offsets["aux"],
                    plan_layout.region_numels["aux"],
                )
                staged.copy_(grad.view(-1))
            pre_done_event = self._record_stream_event(pre_stream)
            _paranoid_sync("pre")

        with self._stream_context(sync_stream):
            self._wait_event_on_stream(sync_stream, pre_done_event)
            # Sequence slices contribute partial gradients. Close the TP sum
            # before the leader contributes this replica's sum to the family.
            if window.aux_numel:
                operand = slot_flat.narrow(0, window.aux_offset, window.aux_numel)
                # Keep gradient collectives off the compute TP communicator:
                # sequence-parallel backward can still be using that group.
                work = self._all_reduce_sync(
                    operand, group=self.process_groups.nonuniform_parallel_reshard_pre,
                    async_op=async_op,
                )
                self._synchronize_work_on_current_stream(work)
                if work is not None:
                    works.append(work)
                for plan in window.aux_plans:
                    layout = window.plan_layouts[plan]
                    slot_flat.narrow(0, layout.sync_operand_offset, layout.sync_operand_numel).copy_(
                        slot_flat.narrow(0, layout.region_offsets["aux"], layout.region_numels["aux"])
                    )
            for run in window.ar_runs:
                if run.numel == 0:
                    continue
                operand = slot_flat.narrow(0, run.slot_offset, run.numel)
                group = self.process_groups.sync_interval_groups[run.interval_idx][
                    run.sync_rank
                ]
                if _dbg:
                    print(
                        f"[nu-xchg] rank={self.metadata.stage_rank.global_rank} "
                        f"AR window={window.window_id} interval={run.interval_idx} "
                        f"sync_rank={run.sync_rank} plans={run.plan_count} "
                        f"numel={run.numel}",
                        flush=True,
                    )
                work = self._all_reduce_sync(operand, group=group, async_op=async_op)
                self._synchronize_work_on_current_stream(work)
                if work is not None:
                    works.append(work)
            sync_done_event = self._record_stream_event(sync_stream)
            _paranoid_sync("sync")

        with self._stream_context(post_stream):
            self._wait_event_on_stream(post_stream, sync_done_event)
            for plan in window.plans:
                plan_layout = window.plan_layouts[plan]
                if plan_layout.mode is GradExchangeMode.REPLICATED:
                    if plan_layout.region_numels.get("sync"):
                        grad = self._param_grad_tensor(self._param_for_plan(plan))
                        staged = slot_flat.narrow(
                            0,
                            plan_layout.sync_operand_offset,
                            plan_layout.sync_operand_numel,
                        )
                        grad.view(-1).copy_(staged)
                    grad = self._param_grad_tensor(self._param_for_plan(plan))
                    if grad is not None:
                        if _dbg:
                            print(
                                f"[nu-xchg] rank={self.metadata.stage_rank.global_rank} "
                                f"POST-BCAST window={window.window_id} "
                                f"plan={plan.semantic_id}",
                                flush=True,
                            )
                        work = self._dispatch_replicated_post_broadcast(
                            grad, async_op=async_op
                        )
                        if work is not None:
                            works.append(work)
                    continue
                if plan_layout.mode is GradExchangeMode.NO_EXCHANGE:
                    grad = self._param_grad_tensor(self._param_for_plan(plan))
                    staged = slot_flat.narrow(
                        0, plan_layout.sync_operand_offset, plan_layout.sync_operand_numel
                    )
                    grad.view(-1).copy_(staged)
                    continue
                for chunk in plan_layout.chunks:
                    if _dbg:
                        layout = plan_layout.chunk_layouts[chunk]
                        if isinstance(layout, _StagedChunkLayout):
                            detail = f"regions={layout.region_numels}"
                        else:
                            detail = f"grad={layout.main_grad_numel} recv={layout.recv_numel}"
                        print(
                            f"[nu-xchg] rank={self.metadata.stage_rank.global_rank} "
                            f"POST window={window.window_id} plan={plan.semantic_id} "
                            f"chunk={chunk.chunk_idx} mode={plan_layout.mode.name} "
                            f"{detail}",
                            flush=True,
                        )
                    work = self._dispatch_chunk_post_reshard(
                        chunk, plan_layout.chunk_layouts[chunk], slot_flat, async_op=async_op
                    )
                    if work is not None:
                        works.append(work)
            if _timing:
                post_done_event = self._record_stream_event(
                    post_stream, enable_timing=True
                )
            else:
                post_done_event = self._record_stream_event(post_stream)
            _paranoid_sync("post")

        if window.slot_numel:
            pool.last_post_events[(window.dtype, residue)] = post_done_event
        if (
            _sink is not None
            and _timing
            and post_done_event is not None
            and _dispatch_event is not None
        ):
            ready_events = tuple(
                self._plan_dispatch[plan].ready_event
                for plan in (*window.plans, *window.aux_plans)
                if plan in self._plan_dispatch
                and self._plan_dispatch[plan].ready_event is not None
            )
            _sink.note_sync_window(
                window.window_id,
                plan_count=len(window.plans) + len(window.aux_plans),
                ready_events=ready_events,
                dispatch_event=_dispatch_event,
                post_event=post_done_event,
            )
        return post_done_event, works

    def _record_current_stream_event(self, *, enable_timing: bool = False) -> Any:
        if not torch.cuda.is_available():
            return None
        event = torch.cuda.Event(enable_timing=enable_timing)
        event.record(torch.cuda.current_stream())
        return event

    def _record_stream_event(self, stream: Any, *, enable_timing: bool = False) -> Any:
        if not torch.cuda.is_available():
            return None
        event = torch.cuda.Event(enable_timing=enable_timing)
        event.record(stream if stream is not None else torch.cuda.current_stream())
        return event

    @staticmethod
    def _wait_event_on_stream(stream: Any, event: Any) -> None:
        if stream is not None and event is not None:
            stream.wait_event(event)

    @staticmethod
    def _stream_context(stream: Any):
        if stream is None:
            return nullcontext()
        return torch.cuda.stream(stream)

    def _chunk_grad_flat(self, chunk: GradExchangeChunk) -> torch.Tensor:
        """Return the chunk plan's flattened gradient (main_grad preferred)."""

        param = self._param_for_plan(chunk.plan)
        grad = self._param_grad_tensor(param)
        if grad is None:
            raise RuntimeError(
                "nonuniform parallel grad exchange requires a materialized gradient for "
                f"{chunk.plan.semantic_id}"
            )
        return grad.view(-1)

    def _dispatch_chunk_pre_reshard(
        self,
        chunk: GradExchangeChunk,
        layout: Any,
        slot_flat: torch.Tensor | None,
        *,
        async_op: bool,
    ) -> Any:
        if chunk.mode is GradExchangeMode.DIRECT:
            grad_flat = self._chunk_grad_flat(chunk)
            send_view = grad_flat.narrow(
                0, layout.main_grad_offset, layout.main_grad_numel
            )
            recv_view = slot_flat.narrow(0, layout.recv_slot_offset, layout.recv_numel)
            if self._use_reshard_process_group():
                work = dist.all_to_all_single(
                    recv_view,
                    send_view,
                    output_split_sizes=list(layout.recv_splits),
                    input_split_sizes=list(layout.send_splits),
                    group=self.process_groups.nonuniform_parallel_reshard_pre,
                    async_op=async_op,
                )
            else:
                recv_view.copy_(send_view)
                work = None
            self._synchronize_work_on_current_stream(work)
            return work
        if chunk.mode is GradExchangeMode.STAGED:
            grad = self._param_grad_tensor(self._param_for_plan(chunk.plan))
            if grad is not None:
                self._staged_copy_pairs(
                    chunk, layout, slot_flat, kind="pre_pack", tensor=grad
                )
            work = self._staged_chunk_all_to_all(
                chunk, layout, slot_flat, kind="pre", async_op=async_op
            )
            self._staged_copy_pairs(chunk, layout, slot_flat, kind="pre_unpack", tensor=None)
            return work
        return None

    def _dispatch_chunk_post_reshard(
        self,
        chunk: GradExchangeChunk,
        layout: Any,
        slot_flat: torch.Tensor | None,
        *,
        async_op: bool,
    ) -> Any:
        if chunk.mode is GradExchangeMode.DIRECT:
            grad_flat = self._chunk_grad_flat(chunk)
            recv_view = slot_flat.narrow(0, layout.recv_slot_offset, layout.recv_numel)
            output_view = grad_flat.narrow(
                0, layout.main_grad_offset, layout.main_grad_numel
            )
            if self._use_reshard_process_group():
                work = dist.all_to_all_single(
                    output_view,
                    recv_view,
                    output_split_sizes=list(layout.send_splits),
                    input_split_sizes=list(layout.recv_splits),
                    group=self.process_groups.nonuniform_parallel_reshard_post,
                    async_op=async_op,
                )
            else:
                output_view.copy_(recv_view)
                work = None
            self._synchronize_work_on_current_stream(work)
            return work
        if chunk.mode is GradExchangeMode.STAGED:
            self._staged_copy_pairs(chunk, layout, slot_flat, kind="post_pack", tensor=None)
            work = self._staged_chunk_all_to_all(
                chunk, layout, slot_flat, kind="post", async_op=async_op
            )
            grad = self._param_grad_tensor(self._param_for_plan(chunk.plan))
            if grad is not None:
                self._staged_copy_pairs(
                    chunk, layout, slot_flat, kind="post_unpack", tensor=grad
                )
            return work
        return None

    def _use_reshard_process_group(self) -> bool:
        return (
            self.process_groups.nonuniform_parallel_reshard_pre is not None
            and self.metadata.stage_rank.local_tp_size > 1
        )

    def _staged_chunk_all_to_all(
        self,
        chunk: GradExchangeChunk,
        layout: _StagedChunkLayout,
        slot_flat: torch.Tensor | None,
        *,
        kind: str,
        async_op: bool,
    ) -> Any:
        send_region = slot_flat.narrow(
            0, layout.region_offsets[f"{kind}_send"], layout.region_numels[f"{kind}_send"]
        )
        recv_region = slot_flat.narrow(
            0, layout.region_offsets[f"{kind}_recv"], layout.region_numels[f"{kind}_recv"]
        )
        if self._use_reshard_process_group():
            group = (
                self.process_groups.nonuniform_parallel_reshard_pre
                if kind == "pre"
                else self.process_groups.nonuniform_parallel_reshard_post
            )
            work = dist.all_to_all_single(
                recv_region,
                send_region,
                output_split_sizes=list(layout.splits[f"{kind}_recv"]),
                input_split_sizes=list(layout.splits[f"{kind}_send"]),
                group=group,
                async_op=async_op,
            )
        else:
            recv_region.copy_(send_region)
            work = None
        self._synchronize_work_on_current_stream(work)
        return work

    def _staged_copy_pairs(
        self,
        chunk: GradExchangeChunk,
        layout: _StagedChunkLayout,
        slot_flat: torch.Tensor | None,
        *,
        kind: str,
        tensor: torch.Tensor | None,
    ) -> None:
        """Run one staged copy table between main_grad and the pooled slot.

        ``pre_pack`` packs main_grad into the pre_send region; ``pre_unpack``
        lands the pre a2a result into the sync region; ``post_pack`` packs the
        reduced sync region into post_send; ``post_unpack`` writes the post a2a
        result back into main_grad. All piece copies of the table are issued as
        one foreach batch.
        """

        plan = chunk.plan
        assert plan.partition_dim is not None
        param = self._param_for_plan(plan)
        axis = plan.partition_dim
        local_shape = tuple(param.data.shape)
        tail_numel = self._slice_tail_numel(local_shape, axis)
        kind_regions = {
            "pre_pack": "pre_send",
            "pre_unpack": "pre_recv",
            "post_pack": "post_send",
            "post_unpack": "post_recv",
        }
        if kind not in kind_regions:
            raise ValueError(f"unknown staged copy kind: {kind}")
        region = kind_regions[kind]
        pieces = layout.pieces[region]
        region_offset = layout.region_offsets[region]
        sync_offset = layout.region_offsets["sync"]
        pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for piece in pieces:
            size = piece.length * tail_numel
            if size == 0:
                continue
            piece_shape = local_shape[:axis] + (piece.length,) + local_shape[axis + 1 :]
            buffer_view = slot_flat.narrow(0, region_offset + piece.buffer_offset, size).view(
                piece_shape
            )
            if kind == "pre_pack":
                pairs.append(
                    (buffer_view, tensor.narrow(axis, piece.tensor_start, piece.length))
                )
            elif kind == "post_unpack":
                pairs.append(
                    (tensor.narrow(axis, piece.tensor_start, piece.length), buffer_view)
                )
            else:
                # The sync region holds the chunk's owned slice in the SAME
                # memory order a no-exchange family member's local shard uses
                # (row-major narrow of the owned range for stride==1,
                # group-major blocks for strided layouts) — the plan AR reduces
                # this region elementwise against those members, so a
                # piece-block-concatenated layout would misalign every dim>0
                # exchange.
                sync_view = slot_flat.narrow(
                    0, layout.plan_sync_offset, layout.plan_sync_numel
                ).view(
                    local_shape[:axis]
                    + (layout.plan_sync_owned_len,)
                    + local_shape[axis + 1 :]
                ).narrow(axis, piece.tensor_start, piece.length)
                if kind == "pre_unpack":
                    pairs.append((sync_view, buffer_view))
                else:
                    pairs.append((buffer_view, sync_view))
        self._foreach_copy(pairs)

    @staticmethod
    def _foreach_copy(pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        if not pairs:
            return
        if len(pairs) == 1:
            pairs[0][0].copy_(pairs[0][1])
            return
        torch._foreach_copy_([dst for dst, _ in pairs], [src for _, src in pairs])

    def _dispatch_replicated_post_broadcast(self, grad: torch.Tensor, *, async_op: bool) -> Any:
        if (
            self.process_groups.nonuniform_parallel_reshard_post is not None
            and self.metadata.stage_rank.local_tp_size > 1
        ):
            work = dist.broadcast(
                grad,
                src=self.tp_broadcast_src_rank(),
                group=self.process_groups.nonuniform_parallel_reshard_post,
                async_op=async_op,
            )
            self._synchronize_work_on_current_stream(work)
            return work
        return None

    @staticmethod
    def _synchronize_work_on_current_stream(work: Any) -> None:
        wait = getattr(work, "wait", None)
        if wait is not None:
            wait()

    def _param_for_plan(self, plan: IntervalShardPlan) -> torch.nn.Parameter:
        param = self._plan_to_param.get(plan)
        if param is None:
            raise RuntimeError(
                f"nonuniform parallel static shard plan has no parameter for {plan.semantic_id}"
            )
        return param

    def _plan_requires_reshard(self, plan: IntervalShardPlan) -> bool:
        return (
            plan.partition_dim is not None
            and plan.sync_degree != self.metadata.stage_rank.local_tp_size
        )

    @staticmethod
    def _all_reduce_sync(tensor: torch.Tensor, *, group: Any, async_op: bool = False) -> Any:
        if group is None or group.size() <= 1:
            return None
        return dist.all_reduce(tensor, group=group, async_op=async_op)

    def _scale_grads_by_num_tokens(
        self, model: list[torch.nn.Module], num_tokens: torch.Tensor | None
    ) -> None:
        if num_tokens is None:
            return
        if self.is_pipeline_last_stage() and self.is_tp_leader():
            dist.all_reduce(num_tokens, group=self.process_groups.last_stage_leaders)
        if self.is_tp_leader():
            dist.broadcast(
                num_tokens,
                src=nonuniform_parallel_distributed_rank(self.metadata.stage_leader_ranks[-1]),
                group=self.process_groups.pipeline_leaders,
            )
        self.broadcast_tensor_in_tp_group(num_tokens)
        scaling = 1.0 / torch.clamp(num_tokens, min=1)
        for model_chunk in model:
            model_chunk.scale_gradients(scaling)

    @staticmethod
    def _reset_model_temporary_tensors(config: Any, model: list[torch.nn.Module]) -> None:
        for model_chunk in model:
            for module in get_attr_wrapped_model(model_chunk, 'modules')():
                if config.moe_router_enable_expert_bias and hasattr(module, 'expert_bias'):
                    module.local_tokens_per_expert.zero_()
                if (
                    config.moe_router_load_balancing_type == "global_aux_loss"
                    or "global_aux_loss" in config.moe_router_load_balancing_type
                ) and hasattr(module, 'reset_global_aux_loss_tracker'):
                    module.reset_global_aux_loss_tracker()

    def reduce_loss_report(
        self,
        loss_dicts: list[dict[str, torch.Tensor]],
        *,
        sft: bool = False,
        return_token_totals: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Reduce loss reports over last-stage leaders without double-counting TP ranks."""

        if not self.is_pipeline_last_stage() or not loss_dicts:
            return {}
        loss_reduced: dict[str, torch.Tensor] = {}
        for key in loss_dicts[0].keys():
            val = [loss_dict[key].view(-1) for loss_dict in loss_dicts]
            if val[0].numel() == 2:
                if self.is_tp_leader():
                    reduced = torch.vstack(val).sum(dim=0)
                    dist.all_reduce(reduced, group=self.process_groups.last_stage_leaders)
                else:
                    reduced = torch.empty_like(val[0])
                self.broadcast_tensor_in_tp_group(reduced)
                if sft:
                    loss_reduced[key] = reduced[0] / reduced[1].clamp(min=1)
                else:
                    loss_reduced[key] = reduced if return_token_totals else reduced[0] / reduced[1]
            elif val[0].numel() == 1:
                if self.is_tp_leader():
                    reduced = torch.stack(
                        (
                            torch.cat(val).sum(),
                            torch.tensor(float(len(val)), dtype=val[0].dtype, device=val[0].device),
                        )
                    )
                    dist.all_reduce(reduced, group=self.process_groups.last_stage_leaders)
                else:
                    reduced = torch.empty(2, dtype=val[0].dtype, device=val[0].device)
                self.broadcast_tensor_in_tp_group(reduced)
                loss_reduced[key] = reduced[0] / reduced[1].clamp(min=1)
            else:
                raise ValueError(f"Invalid value shape: {val[0].shape} for key {key}")
        return loss_reduced
