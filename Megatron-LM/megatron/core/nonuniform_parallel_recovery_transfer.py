# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Tensor transfer protocol for nonuniform parallel recovery.

This module owns migration contexts, transfer handles, tensor segment packing,
asynchronous P2P launch/wait ordering, and target coverage validation. It does
not inspect or rebuild model, optimizer, or DDP objects.
"""

from __future__ import annotations

import json
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import timedelta
from enum import Enum
from typing import Any, Collection, Mapping, Sequence

import torch
import torch.distributed as dist

from megatron.core.nonuniform_parallel import nonuniform_parallel_distributed_rank
from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout, ParameterSemanticId
from megatron.core.nonuniform_parallel_migration import (
    DONOR,
    INTRA_REPLICA,
    SELF,
    MigrationPlan,
    OwnershipEntry,
    ParameterSpec,
    ShardSegment,
    SourceClass,
    build_migration_plan,
    build_ownership_index,
    layout_digest,
    param_schema_digest,
)
from megatron.core.nonuniform_parallel_recovery_policy import (
    RecoveryAction,
    RecoveryDecision,
    unavailable_source_ranks,
)

__all__ = [
    "RECOVERY_CHUNK_NUMEL",
    "RECOVERY_WAVE_MAX_OPS",
    "RecoveryContext",
    "RecoveryReport",
    "RecoveryStateKey",
    "RecoveryStateKind",
    "RecoveryTransferHandle",
    "TopologyReconfigurationPlan",
    "build_recovery_transfer_handle",
    "connect_recovery_peers",
    "launch_async_segments",
    "local_shard_shape",
    "prepare_topology_reconfiguration_plan",
    "recover_state_tensors_from_plan",
    "validate_recovery_context",
]


class RecoveryStateKind(str, Enum):
    """State tensors migrated by nonuniform parallel recovery."""

    MODEL = "model"
    MASTER = "master"
    EXP_AVG = "exp_avg"
    EXP_AVG_SQ = "exp_avg_sq"


RECOVERY_CHUNK_NUMEL = 16 * 1024 * 1024
# One wave is one batch_isend_irecv. RCCL 2.27.7 never completed a whole-replica
# intra transfer submitted as one group (64 cards: up to 1380 ops / 15 GB per
# rank, mixed intra/inter-node peers), while 60-80-op donor groups on the
# same communicator did. Waves are cut on global (plan-derived) boundaries so
# every rank agrees on them; each chunk is one send/recv pair, i.e. at most
# one op on any rank, so the global chunk cap also caps every rank's wave.
RECOVERY_WAVE_MAX_OPS = 64
_DEFAULT_RECOVERY_WAVE_MB = 64


@dataclass(frozen=True)
class RecoveryStateKey:
    """Unique identity for one recovered optimizer/model state shard."""

    semantic_id: ParameterSemanticId
    state_kind: RecoveryStateKind | str
    dtype: torch.dtype
    state_name: str | None = None

    def _order_key(self) -> tuple[ParameterSemanticId, str, str, str]:
        state_kind = (
            self.state_kind.value
            if isinstance(self.state_kind, RecoveryStateKind)
            else self.state_kind
        )
        return (self.semantic_id, state_kind, self.state_name or "", str(self.dtype))

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, RecoveryStateKey):
            return NotImplemented
        return self._order_key() < other._order_key()


@dataclass(frozen=True)
class RecoveryContext:
    """Inputs shared by all ranks during migration-plan based recovery."""

    old_layout: NonuniformParallelLayout
    new_layout: NonuniformParallelLayout
    plan: MigrationPlan
    failed_ranks: frozenset[int]
    epoch: int
    step: int
    recovery_group: Any | None = None

    def __post_init__(self) -> None:
        if self.epoch < 0:
            raise ValueError(f"epoch must be non-negative, got {self.epoch}")
        if self.step < 0:
            raise ValueError(f"step must be non-negative, got {self.step}")
        object.__setattr__(self, "failed_ranks", frozenset(self.failed_ranks))


@dataclass(frozen=True)
class RecoveryReport:
    """Summary returned after a recovery attempt completes."""

    bytes_moved: int
    chunks_moved: int
    rebuilt_params: int
    rebuilt_buckets: int
    rebuilt_optimizer_states: int


@dataclass
class RecoveryTransferHandle:
    """Rank-local lifetime owner for one asynchronous recovery transfer."""

    context: RecoveryContext
    param_schema: Mapping[ParameterSemanticId, ParameterSpec]
    state_keys: tuple[RecoveryStateKey, ...]
    local_source_tensors: dict[RecoveryStateKey, torch.Tensor]
    optimizer_state_metadata: dict[ParameterSemanticId, dict[str, Any]]
    rank: int
    device: torch.device
    old_ownership_index: Mapping[tuple[ParameterSemanticId, int], OwnershipEntry]
    new_ownership_index: Mapping[tuple[ParameterSemanticId, int], OwnershipEntry]
    local_targets: dict[RecoveryStateKey, torch.Tensor]
    report: RecoveryReport
    recovery_stream: Any | None
    requests: list[Any] = field(default_factory=list)
    send_buffers: list[torch.Tensor] = field(default_factory=list)
    # Only staged receives need a wait-time copy; direct receives own their
    # storage through local_targets.
    received_payloads: list[tuple[RecoveryStateKey, ShardSegment, OwnershipEntry, torch.Tensor]] = (
        field(default_factory=list)
    )
    launched_source_classes: set[SourceClass] = field(default_factory=set)
    # B3: segments pre-indexed by (semantic_id, source_class) once per handle.
    _segment_index: dict[tuple[ParameterSemanticId, SourceClass], tuple[ShardSegment, ...]] | None = (
        field(default_factory=lambda: None, repr=False, compare=False)
    )
    bounded_waves: bool = False
    retire_source: bool = False
    drained_waves: int = 0
    max_staging_bytes: int = 0
    reused_self_bytes: int = 0
    phase_has_local_work: bool = False
    _local_device_work: bool = False
    _wait_complete: bool = False
    _wait_error: BaseException | None = None

    def wait(self) -> None:
        """Block the host until every launched segment has landed in its target."""

        _wait_for_recovery_transfer(self)


@dataclass(frozen=True)
class TopologyReconfigurationPlan:
    """Migration plan used only by the topology-reconfiguration execution path."""

    decision: RecoveryDecision
    source_manifest: Mapping[ParameterSemanticId, ParameterSpec]
    migration_plan: MigrationPlan


def prepare_topology_reconfiguration_plan(
    decision: RecoveryDecision, source_manifest: Mapping[ParameterSemanticId, ParameterSpec]
) -> TopologyReconfigurationPlan:
    """Build state migration metadata for a previously selected reconfiguration."""

    if decision.action is not RecoveryAction.RECONFIGURE:
        raise ValueError("replica retirement must not build a migration plan")
    return TopologyReconfigurationPlan(
        decision=decision,
        source_manifest=source_manifest,
        migration_plan=build_migration_plan(
            decision.source_layout,
            decision.target_layout,
            source_manifest,
            failed_ranks=unavailable_source_ranks(decision),
        ),
    )


def recover_state_tensors_from_plan(
    context: RecoveryContext,
    param_schema: Mapping[ParameterSemanticId, ParameterSpec],
    source_tensors: Mapping[RecoveryStateKey, Mapping[int, torch.Tensor]],
) -> tuple[dict[RecoveryStateKey, dict[int, torch.Tensor]], RecoveryReport]:
    """Apply a migration plan to already-available state shards.

    This is the deterministic placement core used by tests and by future
    distributed transports: callers provide old-layout shards indexed by
    ``RecoveryStateKey`` and source rank, and this function writes the new-layout
    target shards by consuming ``ShardSegment`` reduced-axis coordinates.
    """

    validate_recovery_context(context, param_schema)
    old_index = build_ownership_index(context.old_layout, param_schema)
    new_index = build_ownership_index(context.new_layout, param_schema)
    state_keys = tuple(sorted(source_tensors.keys()))
    target_tensors: dict[RecoveryStateKey, dict[int, torch.Tensor]] = {
        key: {} for key in state_keys
    }
    bytes_moved = 0
    chunks_moved = 0

    for key in state_keys:
        spec = param_schema[key.semantic_id]
        for (semantic_id, rank), entry in new_index.items():
            if semantic_id != key.semantic_id:
                continue
            sample = _first_source_tensor(source_tensors[key])
            shape = local_shard_shape(spec, entry)
            target_tensors[key][rank] = torch.empty(shape, dtype=key.dtype, device=sample.device)

    for key in state_keys:
        for segment in context.plan.segments:
            if segment.semantic_id != key.semantic_id:
                continue
            source_entry = old_index[(segment.semantic_id, segment.source_rank)]
            target_entry = new_index[(segment.semantic_id, segment.target_rank)]
            source = source_tensors[key][segment.source_rank]
            target = target_tensors[key][segment.target_rank]
            moved = _copy_segment_slice(segment, source_entry, target_entry, source, target)
            if segment.source_rank != segment.target_rank:
                bytes_moved += moved * source.element_size()
                chunks_moved += _ceil_div(moved, RECOVERY_CHUNK_NUMEL)

    report = RecoveryReport(
        bytes_moved=bytes_moved,
        chunks_moved=chunks_moved,
        rebuilt_params=sum(1 for key in state_keys if key.state_kind == RecoveryStateKind.MODEL),
        rebuilt_buckets=0,
        rebuilt_optimizer_states=sum(
            1 for key in state_keys if key.state_kind != RecoveryStateKind.MODEL
        ),
    )
    return target_tensors, report


def build_recovery_transfer_handle(
    context: RecoveryContext,
    param_schema: Mapping[ParameterSemanticId, ParameterSpec],
    state_keys: tuple[RecoveryStateKey, ...],
    local_source_tensors: dict[RecoveryStateKey, torch.Tensor],
    optimizer_state_metadata: dict[ParameterSemanticId, dict[str, Any]],
    *,
    rank: int,
    device: torch.device | None,
    allocate_local_targets: bool,
    bounded_waves: bool = False,
    retire_source: bool = False,
) -> RecoveryTransferHandle:
    """Allocate target tensors and streams for a prepared recovery context."""

    if retire_source and not (bounded_waves and allocate_local_targets):
        raise ValueError("only rebuilding workers using bounded waves may retire source state")
    if device is None:
        device = _default_device(local_source_tensors)
    old_index = build_ownership_index(context.old_layout, param_schema)
    new_index = build_ownership_index(context.new_layout, param_schema)
    if allocate_local_targets and rank in context.new_layout.active_ranks:
        _validate_state_key_schedule(state_keys, rank, param_schema, new_index)
    local_targets = (
        _allocate_local_targets(state_keys, rank, device, param_schema, new_index)
        if not bounded_waves and allocate_local_targets and rank in context.new_layout.active_ranks
        else {}
    )
    if allocate_local_targets and rank in context.new_layout.active_ranks:
        _validate_target_coverage(context.plan, state_keys, rank, param_schema, new_index)

    if torch.cuda.is_available() and device.type == "cuda":
        recovery_stream = torch.cuda.Stream(device=device)
        recovery_stream.wait_stream(torch.cuda.current_stream(device=device))
    else:
        recovery_stream = None
    return RecoveryTransferHandle(
        context=context,
        param_schema=param_schema,
        state_keys=state_keys,
        local_source_tensors=local_source_tensors,
        optimizer_state_metadata=optimizer_state_metadata,
        rank=rank,
        device=device,
        old_ownership_index=old_index,
        new_ownership_index=new_index,
        local_targets=local_targets,
        report=_planned_recovery_report(
            context, state_keys, param_schema,
            wave_bytes=_recovery_wave_settings()[0] if bounded_waves else 0,
        ),
        recovery_stream=recovery_stream,
        bounded_waves=bounded_waves,
        retire_source=retire_source,
    )


def _peer_connection_rounds(segments):
    """Greedy edge coloring of the global directed peer graph in stable order."""
    pairs = sorted({(s.source_rank, s.target_rank) for s in segments if s.source_rank != s.target_rank})
    rounds = []
    occupied = []
    for source, target in pairs:
        for peers, used in zip(rounds, occupied):
            if source not in used and target not in used:
                break
        else:
            peers, used = [], set()
            rounds.append(peers)
            occupied.append(used)
        peers.append((source, target))
        used.update((source, target))
    return rounds


def connect_recovery_peers(handle: RecoveryTransferHandle, *, round_records=None) -> None:
    """Open disjoint edges in parallel before waves allocate or use another communicator.

    Each worker visits only its local edge of each color. Waiting at both ends
    orders incident edges; independent pairs need no global barriers.
    """
    rounds = _peer_connection_rounds(handle.context.plan.segments)
    local_pairs = [(number, pair) for number, edges in enumerate(rounds) for pair in edges if handle.rank in pair]
    if not local_pairs:
        return
    stream_context = (
        torch.cuda.stream(handle.recovery_stream)
        if handle.recovery_stream is not None
        else nullcontext()
    )
    with stream_context:
        probe = torch.empty(1, dtype=torch.uint8, device=handle.device)
        for number, (source_rank, target_rank) in local_pairs:
            if handle.rank == source_rank:
                op, peer = dist.isend, target_rank
            elif handle.rank == target_rank:
                op, peer = dist.irecv, source_rank
            else:
                continue
            p2p_op = dist.P2POp(
                op, probe, nonuniform_parallel_distributed_rank(peer), handle.context.recovery_group
            )
            if round_records is not None:
                start = time.perf_counter_ns()
                wall = time.time_ns()
            _wait_recovery_requests(dist.batch_isend_irecv([p2p_op]), handle.device)
            if round_records is not None:
                round_records.append(dict(round=number, source=source_rank, target=target_rank,
                                          start_ns=start, end_ns=time.perf_counter_ns(), start_wall_ns=wall))


def launch_async_segments(
    handle: RecoveryTransferHandle,
    source_classes: Collection[SourceClass],
    *,
    wave_sync_store: dist.Store | None = None,
    wave_sync_ranks: Collection[int] | None = None,
) -> None:
    """Enqueue one filtered segment class set on the recovery stream.

    The caller must ``wait()`` before it allocates device memory or uses
    another communicator (see ``connect_recovery_peers``).
    With ``NU_RECOVERY_SYNC_WAVES=1``, the caller also supplies a dedicated
    Store connection and all logical ranks entering this phase, including
    ranks with no local P2P operations. Other modes do not use these arguments.
    """

    handle.phase_has_local_work = False
    requested = frozenset(source_classes)
    valid = frozenset((SELF, INTRA_REPLICA, DONOR))
    unknown = requested - valid
    if unknown:
        raise ValueError(f"unknown recovery migration source classes: {sorted(unknown)}")
    duplicate = requested & handle.launched_source_classes
    if duplicate:
        raise RuntimeError(f"recovery source classes already launched: {sorted(duplicate)}")
    if not requested:
        return
    wave_max_bytes, sync_waves = _recovery_wave_settings()
    rank = handle.rank
    if sync_waves:
        if wave_sync_store is None or wave_sync_ranks is None:
            raise ValueError("synchronized recovery waves require wave_sync_store and wave_sync_ranks")
        wave_sync_ranks = tuple(sorted(set(wave_sync_ranks)))
        if rank not in wave_sync_ranks:
            raise ValueError(f"logical rank {rank} is not in wave_sync_ranks {wave_sync_ranks}")
    stream_context = (
        torch.cuda.stream(handle.recovery_stream)
        if handle.recovery_stream is not None
        else nullcontext()
    )
    if handle._segment_index is None:
        indexed: dict[tuple[ParameterSemanticId, SourceClass], list[ShardSegment]] = {}
        for segment in handle.context.plan.segments:
            indexed.setdefault((segment.semantic_id, segment.source_class), []).append(segment)
        handle._segment_index = {key_: tuple(value) for key_, value in indexed.items()}
    if handle.bounded_waves:
        if sync_waves:
            raise ValueError("bounded per-rank waves cannot also use legacy Store alignment")
        if handle._wait_error is not None:
            raise handle._wait_error
        handle._wait_complete = False
        try:
            with stream_context:
                _bounded_phase(handle, requested, wave_max_bytes)
        except BaseException as exc:
            handle._wait_error = exc
            raise
        handle.launched_source_classes.update(requested)
        return
    with stream_context:
        # Batched submission in waves (see RECOVERY_WAVE_MAX_OPS). Every rank
        # walks the same global (key, segment) order and accounts every
        # non-SELF segment, endpoint or not, so all ranks cut identical waves.
        ops_by_wave: dict[int, list[Any]] = {}
        descriptions_by_wave: dict[int, list[dict[str, Any]]] = {}
        segments_by_wave: dict[int, list[tuple[Any, Any, Any, Any]]] = {}
        wave = wave_bytes = wave_chunks = 0
        for key in handle.state_keys:
            element_size = torch.empty((), dtype=key.dtype).element_size()
            segments_here: list[ShardSegment] = []
            for source_class in sorted(requested):
                segments_here.extend(
                    handle._segment_index.get((key.semantic_id, source_class), ())
                )
            for segment in segments_here:
                if segment.source_rank != segment.target_rank:
                    numel = _shape_numel(_segment_payload_shape(segment))
                    nbytes = numel * element_size
                    chunks = _ceil_div(numel, RECOVERY_CHUNK_NUMEL)
                    if wave_chunks and (
                        wave_bytes + nbytes > wave_max_bytes
                        or wave_chunks + chunks > RECOVERY_WAVE_MAX_OPS
                    ):
                        wave, wave_bytes, wave_chunks = wave + 1, 0, 0
                    wave_bytes += nbytes
                    wave_chunks += chunks
                if rank != segment.source_rank and rank != segment.target_rank:
                    continue
                handle.phase_has_local_work = True
                source_entry = handle.old_ownership_index[
                    (segment.semantic_id, segment.source_rank)
                ]
                target_entry = handle.new_ownership_index[
                    (segment.semantic_id, segment.target_rank)
                ]
                if segment.source_rank == segment.target_rank:
                    if key not in handle.local_source_tensors or key not in handle.local_targets:
                        raise ValueError(f"missing local SELF source/target tensor for {key}")
                    handle._local_device_work = True
                    _copy_segment_slice(
                        segment,
                        source_entry,
                        target_entry,
                        handle.local_source_tensors[key],
                        handle.local_targets[key],
                    )
                    continue
                if handle.context.recovery_group is None or not dist.is_initialized():
                    raise RuntimeError(
                        "distributed recovery P2P requires an initialized recovery group"
                    )
                if sync_waves:
                    segments_by_wave.setdefault(wave, []).append(
                        (key, segment, source_entry, target_entry)
                    )
                    continue
                if rank == segment.source_rank:
                    source = handle.local_source_tensors.get(key)
                    if source is None:
                        raise ValueError(f"missing local source tensor for {key}")
                    payload = _extract_segment_payload(segment, source_entry, source)
                    handle.send_buffers.append(payload)
                    op, peer = dist.isend, segment.target_rank
                else:
                    if key not in handle.local_targets:
                        raise ValueError(f"missing local target tensor for {key}")
                    target = handle.local_targets[key]
                    payload = _direct_target_view(segment, target_entry, target)
                    if payload is None:
                        payload = torch.empty(
                            _segment_payload_shape(segment), dtype=key.dtype, device=handle.device
                        )
                        handle.received_payloads.append((key, segment, target_entry, payload))
                    op, peer = dist.irecv, segment.source_rank
                distributed_peer = nonuniform_parallel_distributed_rank(peer)
                for chunk_index, chunk in enumerate(_tensor_chunks(payload, RECOVERY_CHUNK_NUMEL)):
                    p2p_ops = ops_by_wave.setdefault(wave, [])
                    p2p_ops.append(dist.P2POp(op, chunk, distributed_peer, handle.context.recovery_group))
                    if sync_waves:
                        descriptions_by_wave.setdefault(wave, []).append(
                            {
                                "state_key": str(key),
                                "source_rank": segment.source_rank,
                                "target_rank": segment.target_rank,
                                "reduced_axis_offset": segment.reduced_axis_offset,
                                "reduced_axis_length": segment.reduced_axis_length,
                                "chunk_offset": chunk_index * RECOVERY_CHUNK_NUMEL,
                                "index": len(p2p_ops) - 1,
                                "op": op.__name__,
                                "logical_peer": peer,
                                "distributed_peer": distributed_peer,
                                "dtype": str(chunk.dtype),
                                "numel": chunk.numel(),
                                "nbytes": chunk.numel() * chunk.element_size(),
                            }
                        )
        if sync_waves:
            _launch_synchronized_recovery_waves(
                handle, requested, segments_by_wave, wave + 1, wave_sync_store, wave_sync_ranks
            )
        else:
            for p2p_ops in ops_by_wave.values():
                handle._local_device_work = True
                requests = dist.batch_isend_irecv(p2p_ops)
                handle.requests.extend(requests)
    handle.launched_source_classes.update(requested)
    handle._wait_complete = False


def _bounded_view(tensor, entry, segment, part, row, rows):
    """Select the same logical rectangle at either endpoint, without packing the shard."""
    axis = segment.partition_dim
    if axis is not None:
        offset = segment.reduced_axis_offset - entry.reduced_range()[0]
        start = _physical_axis_start(entry, offset, part)
        tensor = tensor.narrow(axis, start, segment.reduced_axis_length)
    return tensor.narrow(0, row, rows)


def _drain_local_wave(handle, pieces, release):
    """One local wave. No subsequent device allocation until transport is fenced."""
    ops, unpack = [], []
    staging = 0
    rank = handle.rank
    for key, segment, part, row, rows in pieces:
        sid = key.semantic_id
        src, dst = segment.source_rank, segment.target_rank
        if rank == src:
            source = handle.local_source_tensors[key]
            old = handle.old_ownership_index[sid, rank]
            view = _bounded_view(source, old, segment, part, row, rows)
        if rank == dst:
            entry = handle.new_ownership_index[sid, rank]
            if key not in handle.local_targets:
                shape = local_shard_shape(handle.param_schema[sid], entry)
                handle.local_targets[key] = torch.empty(shape, dtype=key.dtype, device=handle.device)
            target = _bounded_view(handle.local_targets[key], entry, segment, part, row, rows)
        if src == dst:
            target.copy_(view)
            continue
        if handle.context.recovery_group is None or not dist.is_initialized():
            raise RuntimeError("distributed recovery P2P requires an initialized recovery group")
        if rank == src:
            payload = view.contiguous()
            if not view.is_contiguous():
                staging += payload.numel() * payload.element_size()
            op, peer = dist.isend, dst
        else:
            if target.is_contiguous():
                payload = target
            else:
                payload = torch.empty(target.shape, dtype=key.dtype, device=handle.device)
                unpack.append((target, payload))
                staging += payload.numel() * payload.element_size()
            op, peer = dist.irecv, src
        ops.append(dist.P2POp(op, payload, nonuniform_parallel_distributed_rank(peer),
                             handle.context.recovery_group))
    # The function scope pins all views until the backend streams and unpack copies finish.
    if pieces:
        _wait_recovery_requests(dist.batch_isend_irecv(ops) if ops else [], handle.device)
        for target, payload in unpack:
            target.copy_(payload)
        if unpack and handle.recovery_stream is not None:
            handle.recovery_stream.synchronize()
        handle.drained_waves += 1
        handle.max_staging_bytes = max(handle.max_staging_bytes, staging)
    for key in release:
        del handle.local_source_tensors[key]


def _bounded_rows(seg, limit, itemsize):
    shape = list(seg.logical_shape)
    if seg.partition_dim is not None:
        shape[seg.partition_dim] = seg.reduced_axis_length
    width = _shape_numel(shape[1:])
    block = min(limit // itemsize, RECOVERY_CHUNK_NUMEL) // width
    if block < 1:
        raise ValueError("one recovery tensor row exceeds the wave budget")
    return shape[0], width, block


def _bounded_phase(handle, requested, limit):
    """Cut identical waves from the global schedule, charging BOTH endpoints per piece.

    Ranks skip disjoint waves. Each incident wave drains before the next one,
    without introducing a Store barrier across hundreds of unrelated ranks.
    """
    rank = handle.rank
    handle.drained_waves = handle.max_staging_bytes = handle.reused_self_bytes = 0
    future = set()
    if handle.retire_source:
        needed = set()
        for seg in handle.context.plan.segments:
            if seg.source_rank != rank or seg.source_class in handle.launched_source_classes:
                continue
            needed.add(seg.semantic_id)
            if seg.source_class not in requested:
                future.add(seg.semantic_id)
        for key in tuple(handle.local_source_tensors):
            if key.semantic_id not in needed:
                del handle.local_source_tensors[key]

    loads, pieces, release = {}, [], []
    count = 0
    for key in handle.state_keys:
        sid = key.semantic_id
        itemsize = key.dtype.itemsize
        for kind in sorted(requested):
            for seg in handle._segment_index.get((sid, kind), ()):
                src, dst = seg.source_rank, seg.target_rank
                local = rank == src or rank == dst
                if local:
                    handle.phase_has_local_work = True
                if src == dst:
                    if not local:
                        continue
                    old = handle.old_ownership_index[sid, rank]
                    new = handle.new_ownership_index[sid, rank]
                    if (handle.retire_source and old.reduced_range() == new.reduced_range()
                            and new.reduced_range() == (seg.reduced_axis_offset,
                                                        seg.reduced_axis_offset + seg.reduced_axis_length)):
                        handle.local_targets[key] = handle.local_source_tensors[key]
                        handle.reused_self_bytes += handle.local_targets[key].numel() * itemsize
                        continue
                    # Partial SELF is a direct strided copy; it does not affect wire order.
                    shape = _segment_payload_shape(seg)
                    rows = seg.reduced_axis_length if seg.partition_dim == 0 else shape[0]
                    for part in range(seg.partition_stride):
                        pieces.append((key, seg, part, 0, rows))
                    continue
                height, width, block = _bounded_rows(seg, limit, itemsize)
                for part in range(seg.partition_stride):
                    for row in range(0, height, block):
                        rows = min(block, height - row)
                        size = rows * width * itemsize
                        # Intra-replica shifts can form chains A -> B -> C. Do not
                        # coalesce B's receive and send on the same RCCL stream.
                        # All ranks cut from the same global schedule, so each
                        # endpoint sees the same single-op batch as its peer.
                        conflict = INTRA_REPLICA in requested and (src in loads or dst in loads)
                        if (conflict or count == RECOVERY_WAVE_MAX_OPS or loads.get(src, 0) + size > limit
                                or loads.get(dst, 0) + size > limit):
                            _drain_local_wave(handle, pieces, release)
                            loads, pieces, release = {}, [], []
                            count = 0
                        loads[src] = loads.get(src, 0) + size
                        loads[dst] = loads.get(dst, 0) + size
                        count += 1
                        if local:
                            pieces.append((key, seg, part, row, rows))
        # A shard can feed multiple peers and both phases. Drop it only after
        # its final reader has passed the device fence, never on submission.
        if handle.retire_source and sid not in future and key in handle.local_source_tensors:
            release.append(key)
    _drain_local_wave(handle, pieces, release)


def _log_recovery_wave(event: str, context: dict[str, Any], **fields: Any) -> None:
    print(json.dumps({"event": event, **context, **fields}, sort_keys=True), flush=True)


def _launch_synchronized_recovery_waves(
    handle: RecoveryTransferHandle,
    source_classes: Collection[SourceClass],
    segments_by_wave: Mapping[int, list[tuple[Any, Any, Any, Any]]],
    wave_count: int,
    store: dist.Store,
    ranks: tuple[int, ...],
) -> None:
    """Stream synchronized waves one at a time, releasing staging buffers per wave."""

    rank = handle.rank
    context = {
        "epoch": handle.context.epoch,
        "step": handle.context.step,
        "phase": "+".join(sorted(source_classes)),
        "logical_rank": handle.rank,
        "distributed_rank": nonuniform_parallel_distributed_rank(handle.rank),
        "wave": None,
    }
    prefix = f"nu-recovery-wave/{context['epoch']}/{context['step']}/{context['phase']}"
    _log_recovery_wave("WAVE_PHASE_START", context, participants=ranks, wave_count=wave_count)
    handle._wait_complete = False
    for wave in range(wave_count):
        context["wave"] = wave
        wave_segments = segments_by_wave.get(wave, ())
        p2p_ops: list[Any] = []
        descriptions: list[dict[str, Any]] = []
        wave_send_buffers: list[torch.Tensor] = []
        wave_received_payloads: list[tuple[Any, Any, Any, torch.Tensor]] = []
        stage = "prepare"
        try:
            for key, segment, source_entry, target_entry in wave_segments:
                if rank == segment.source_rank:
                    source = handle.local_source_tensors.get(key)
                    if source is None:
                        raise ValueError(f"missing local source tensor for {key}")
                    payload = _extract_segment_payload(segment, source_entry, source)
                    wave_send_buffers.append(payload)
                    op, peer = dist.isend, segment.target_rank
                else:
                    if key not in handle.local_targets:
                        raise ValueError(f"missing local target tensor for {key}")
                    target = handle.local_targets[key]
                    payload = _direct_target_view(segment, target_entry, target)
                    if payload is None:
                        payload = torch.empty(
                            _segment_payload_shape(segment), dtype=key.dtype, device=handle.device
                        )
                        wave_received_payloads.append((key, segment, target_entry, payload))
                    op, peer = dist.irecv, segment.source_rank
                distributed_peer = nonuniform_parallel_distributed_rank(peer)
                for chunk_index, chunk in enumerate(_tensor_chunks(payload, RECOVERY_CHUNK_NUMEL)):
                    p2p_ops.append(dist.P2POp(op, chunk, distributed_peer, handle.context.recovery_group))
                    descriptions.append(
                        {
                            "state_key": str(key),
                            "source_rank": segment.source_rank,
                            "target_rank": segment.target_rank,
                            "reduced_axis_offset": segment.reduced_axis_offset,
                            "reduced_axis_length": segment.reduced_axis_length,
                            "chunk_offset": chunk_index * RECOVERY_CHUNK_NUMEL,
                            "index": len(p2p_ops) - 1,
                            "op": op.__name__,
                            "logical_peer": peer,
                            "distributed_peer": distributed_peer,
                            "dtype": str(chunk.dtype),
                            "numel": chunk.numel(),
                            "nbytes": chunk.numel() * chunk.element_size(),
                        }
                    )
            stage = "submit"
            _log_recovery_wave("WAVE_START", context, ops=descriptions)
            requests = dist.batch_isend_irecv(p2p_ops) if p2p_ops else []
            _log_recovery_wave("WAVE_SUBMITTED", context, work_count=len(requests))
            stage = "complete"
            _wait_recovery_requests(requests, handle.device)
            for key, segment, target_entry, payload in wave_received_payloads:
                _write_segment_payload(segment, target_entry, payload, handle.local_targets[key])
            if wave_received_payloads and handle.recovery_stream is not None:
                handle.recovery_stream.synchronize()
            wave_send_buffers.clear()
            wave_received_payloads.clear()
            p2p_ops.clear()
            requests.clear()
            _log_recovery_wave("WAVE_DONE", context)
            stage = "align"
            store.set(f"{prefix}/{wave}/done/{handle.rank}", "1")
            store.wait([f"{prefix}/{wave}/done/{r}" for r in ranks], timedelta(seconds=600))
            _log_recovery_wave("WAVE_ALIGNED", context)
        except Exception as error:
            handle._wait_error = error
            _log_recovery_wave("WAVE_ERROR", context, stage=stage, error=repr(error), participants=ranks)
            raise


def _recovery_wave_settings() -> tuple[int, bool]:
    """``(max bytes per wave, host-wait after each wave)`` from the environment.

    ``NU_RECOVERY_WAVE_MB`` (positive int, default 64) caps a wave's global
    payload bytes; ``NU_RECOVERY_SYNC_WAVES=1`` drains each wave and aligns
    every phase participant through the supplied Store before the next wave.
    """

    raw_mb = os.environ.get("NU_RECOVERY_WAVE_MB", str(_DEFAULT_RECOVERY_WAVE_MB))
    try:
        wave_mb = int(raw_mb)
    except ValueError:
        wave_mb = 0
    if wave_mb <= 0:
        raise ValueError(f"NU_RECOVERY_WAVE_MB must be a positive integer, got {raw_mb!r}")
    raw_sync = os.environ.get("NU_RECOVERY_SYNC_WAVES", "0")
    if raw_sync not in ("0", "1"):
        raise ValueError(f"NU_RECOVERY_SYNC_WAVES must be 0 or 1, got {raw_sync!r}")
    return wave_mb * 1024 * 1024, raw_sync == "1"


def _direct_target_view(
    segment: ShardSegment, target_entry: OwnershipEntry, target: torch.Tensor
) -> torch.Tensor | None:
    """Contiguous in-place receive view for an aligned segment (B3).

    A stride-1 segment whose target slice narrows to a contiguous view is
    received directly into the destination tensor. A full contiguous shard
    can also be received in place regardless of its partition stride.
    """

    if segment.partition_dim is None:
        return target if target.is_contiguous() else None
    axis = segment.partition_dim
    target_offset = segment.target_local_offset(target_entry)
    # A full packed shard has exactly the wire order, including strided gate/up.
    if (target_offset == 0 and target.is_contiguous()
            and target.size(axis) == segment.reduced_axis_length * segment.partition_stride):
        return target
    if segment.partition_stride != 1:
        return None
    view = target.narrow(axis, target_offset, segment.reduced_axis_length)
    return view if view.is_contiguous() else None


def _wait_recovery_requests(requests: Sequence[Any], device: torch.device) -> None:
    """Drain transport work on the host before consuming or releasing buffers."""

    for request in requests:
        request.wait()
    if device.type == "cuda":
        # On DTK 26.10/RCCL 2.27.7 a recovery-stream event could complete
        # while COALESCED work was still pending. Fence the device, including
        # the backend's internal streams, before reading received payloads.
        # The caller must not launch unrelated communication during recovery.
        torch.cuda.synchronize(device)


def _wait_for_recovery_transfer(handle: RecoveryTransferHandle) -> None:
    if handle._wait_error is not None:
        raise handle._wait_error
    if not (handle.requests or handle.received_payloads or handle.send_buffers or handle._local_device_work):
        handle._wait_complete = True
        return
    stream_context = (
        torch.cuda.stream(handle.recovery_stream)
        if handle.recovery_stream is not None
        else nullcontext()
    )
    try:
        with stream_context:
            _wait_recovery_requests(handle.requests, handle.device)
            for key, segment, target_entry, payload in handle.received_payloads:
                _write_segment_payload(segment, target_entry, payload, handle.local_targets[key])
        if handle.received_payloads and handle.recovery_stream is not None:
            # These copies were submitted after the transport fence.
            handle.recovery_stream.synchronize()
        handle.requests.clear()
        handle.send_buffers.clear()
        handle._local_device_work = False
        handle.received_payloads.clear()
        handle._wait_complete = True
    except BaseException as exc:
        handle._wait_error = exc
        raise


def validate_recovery_context(
    context: RecoveryContext, param_schema: Mapping[ParameterSemanticId, ParameterSpec]
) -> None:
    """Validate plan/layout/schema consistency before state transfer starts."""

    if context.plan.old_layout_digest != layout_digest(context.old_layout):
        raise ValueError("recovery context old_layout digest does not match MigrationPlan")
    if context.plan.new_layout_digest != layout_digest(context.new_layout):
        raise ValueError("recovery context new_layout digest does not match MigrationPlan")
    if context.plan.param_schema_digest != param_schema_digest(param_schema):
        raise ValueError("recovery context param_schema digest does not match MigrationPlan")
    if context.failed_ranks & set(context.new_layout.active_ranks):
        raise ValueError("failed ranks must not appear in the recovery target layout")

    old_index = build_ownership_index(context.old_layout, param_schema)
    new_index = build_ownership_index(context.new_layout, param_schema)
    for segment in context.plan.segments:
        _validate_segment_endpoint(segment, old_index, source=True)
        _validate_segment_endpoint(segment, new_index, source=False)


def _validate_segment_endpoint(segment: ShardSegment, ownership_index, *, source: bool) -> None:
    rank = segment.source_rank if source else segment.target_rank
    entry = ownership_index.get((segment.semantic_id, rank))
    endpoint = "source" if source else "target"
    if entry is None:
        raise ValueError(
            f"migration segment {endpoint} rank {rank} does not own {segment.semantic_id}"
        )
    if entry.partition_dim != segment.partition_dim:
        raise ValueError(f"migration segment {endpoint} partition_dim mismatch")
    if entry.partition_stride != segment.partition_stride:
        raise ValueError(f"migration segment {endpoint} partition_stride mismatch")
    if entry.logical_shape != segment.logical_shape:
        raise ValueError(f"migration segment {endpoint} logical_shape mismatch")
    local_offset = (
        segment.source_local_offset(entry) if source else segment.target_local_offset(entry)
    )
    start, end = entry.reduced_range()
    if local_offset < 0 or local_offset + segment.reduced_axis_length > end - start:
        raise ValueError(
            f"migration segment {endpoint} local offset is outside owned reduced range"
        )


def _validate_state_key_schedule(
    state_keys: Sequence[RecoveryStateKey],
    rank: int,
    param_schema: Mapping[ParameterSemanticId, ParameterSpec],
    new_index: Mapping[tuple[ParameterSemanticId, int], OwnershipEntry],
) -> None:
    """Require a MODEL-kind state key for every semantic this rank targets.

    ``launch_async_segments`` and the landing path iterate ``state_keys``, not
    ``param_schema``.  A rank-local key set — only the shards the rank itself
    sourced in the old layout — silently drops the receive schedule of ranks
    whose stage ownership moved between layouts: their peers' sends stall or
    their targets land stale memory instead of the transfer failing loudly.
    ``prepare_recovery_transfer`` derives the global schedule (one MODEL key
    per schema semantic plus the gathered optimizer kinds); direct
    ``build_recovery_transfer_handle`` callers must pass the same contract.
    """

    scheduled = {
        key.semantic_id for key in state_keys if key.state_kind == RecoveryStateKind.MODEL
    }
    for semantic_id in param_schema:
        if (semantic_id, rank) not in new_index:
            continue
        if semantic_id not in scheduled:
            raise ValueError(
                f"recovery state_keys are missing the MODEL key for {semantic_id} "
                f"owned by target rank {rank}; pass the globally derived state "
                "schedule (cf. prepare_recovery_transfer), not a rank-local key set"
            )


def _validate_target_coverage(
    plan: MigrationPlan,
    state_keys: Sequence[RecoveryStateKey],
    rank: int,
    param_schema: Mapping[ParameterSemanticId, ParameterSpec],
    new_index: Mapping[tuple[ParameterSemanticId, int], OwnershipEntry],
) -> None:
    """Require every local target coordinate to be covered exactly once."""

    by_semantic = {}
    for segment in plan.segments:
        if segment.target_rank == rank:
            by_semantic.setdefault(segment.semantic_id, []).append(segment)
    for key in state_keys:
        entry = new_index.get((key.semantic_id, rank))
        if entry is None:
            continue
        spec = param_schema[key.semantic_id]
        expected_start, expected_end = entry.reduced_range()
        segments = sorted(by_semantic.get(key.semantic_id, ()), key=lambda s: s.reduced_axis_offset)
        cursor = expected_start
        for segment in segments:
            if segment.reduced_axis_offset != cursor:
                raise ValueError(
                    f"recovery target coverage gap or overlap for {key} on rank {rank} at {cursor}"
                )
            cursor += segment.reduced_axis_length
        if cursor != expected_end or (spec.partition_dim is None and len(segments) != 1):
            raise ValueError(f"incomplete recovery target coverage for {key} on rank {rank}")


def _first_source_tensor(tensors_by_rank: Mapping[int, torch.Tensor]) -> torch.Tensor:
    for tensor in tensors_by_rank.values():
        return tensor
    raise ValueError("source_tensors for a RecoveryStateKey cannot be empty")


def local_shard_shape(spec: ParameterSpec, entry: OwnershipEntry) -> tuple[int, ...]:
    """Return the physical tensor shape for one ownership entry."""

    if spec.partition_dim is None:
        return spec.logical_shape
    start, end = entry.reduced_range()
    local_axis = (end - start) * spec.partition_stride
    return (
        spec.logical_shape[: spec.partition_dim]
        + (local_axis,)
        + spec.logical_shape[spec.partition_dim + 1 :]
    )


def _copy_segment_slice(
    segment: ShardSegment,
    source_entry: OwnershipEntry,
    target_entry: OwnershipEntry,
    source: torch.Tensor,
    target: torch.Tensor,
) -> int:
    if segment.partition_dim is None:
        target.copy_(source)
        return source.numel()

    payload = _extract_segment_payload(segment, source_entry, source)
    _write_segment_payload(segment, target_entry, payload, target)
    return payload.numel()


def _extract_segment_payload(
    segment: ShardSegment, source_entry: OwnershipEntry, source: torch.Tensor
) -> torch.Tensor:
    if segment.partition_dim is None:
        return source.contiguous()
    axis = segment.partition_dim
    assert axis is not None
    local_offset = segment.source_local_offset(source_entry)
    # The handle pins the unmodified source until request completion and device sync.
    if (local_offset == 0 and source.is_contiguous()
            and source.size(axis) == segment.reduced_axis_length * segment.partition_stride):
        return source
    pieces = []
    for stride_idx in range(segment.partition_stride):
        start = _physical_axis_start(source_entry, local_offset, stride_idx)
        pieces.append(source.narrow(axis, start, segment.reduced_axis_length))
    return torch.cat(pieces, dim=axis).contiguous()


def _write_segment_payload(
    segment: ShardSegment, target_entry: OwnershipEntry, payload: torch.Tensor, target: torch.Tensor
) -> None:
    if segment.partition_dim is None:
        target.copy_(payload)
        return
    axis = segment.partition_dim
    assert axis is not None
    target_offset = segment.target_local_offset(target_entry)
    for stride_idx in range(segment.partition_stride):
        target_start = _physical_axis_start(target_entry, target_offset, stride_idx)
        payload_start = stride_idx * segment.reduced_axis_length
        target.narrow(axis, target_start, segment.reduced_axis_length).copy_(
            payload.narrow(axis, payload_start, segment.reduced_axis_length)
        )


def _segment_payload_shape(segment: ShardSegment) -> tuple[int, ...]:
    if segment.partition_dim is None:
        return segment.logical_shape
    axis = segment.partition_dim
    assert axis is not None
    return (
        segment.logical_shape[:axis]
        + (segment.reduced_axis_length * segment.partition_stride,)
        + segment.logical_shape[axis + 1 :]
    )


def _physical_axis_start(entry: OwnershipEntry, reduced_local_offset: int, stride_idx: int) -> int:
    start, end = entry.reduced_range()
    local_reduced_axis = end - start
    return stride_idx * local_reduced_axis + reduced_local_offset


def _ceil_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def _default_device(local_source_tensors: Mapping[RecoveryStateKey, torch.Tensor]) -> torch.device:
    for tensor in local_source_tensors.values():
        return tensor.device
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _allocate_local_targets(
    state_keys: tuple[RecoveryStateKey, ...],
    rank: int,
    device: torch.device,
    param_schema: Mapping[ParameterSemanticId, ParameterSpec],
    new_index: Mapping[tuple[ParameterSemanticId, int], OwnershipEntry],
) -> dict[RecoveryStateKey, torch.Tensor]:
    local_targets: dict[RecoveryStateKey, torch.Tensor] = {}
    for key in state_keys:
        entry = new_index.get((key.semantic_id, rank))
        if entry is None:
            continue
        local_targets[key] = torch.empty(
            local_shard_shape(param_schema[key.semantic_id], entry), dtype=key.dtype, device=device
        )
    return local_targets


def _tensor_chunks(payload: torch.Tensor, max_elements: int) -> tuple[torch.Tensor, ...]:
    flat = payload.view(-1)
    return tuple(
        flat.narrow(0, offset, min(max_elements, flat.numel() - offset))
        for offset in range(0, flat.numel(), max_elements)
    )


def _planned_recovery_report(
    context: RecoveryContext,
    state_keys: tuple[RecoveryStateKey, ...],
    param_schema: Mapping[ParameterSemanticId, ParameterSpec],
    *,
    wave_bytes: int = 0,
) -> RecoveryReport:
    bytes_moved = 0
    chunks_moved = 0
    by_semantic = {}
    for segment in context.plan.segments:
        if segment.source_rank != segment.target_rank:
            by_semantic.setdefault(segment.semantic_id, []).append(segment)
    for key in state_keys:
        spec = param_schema[key.semantic_id]
        tail_numel = _shape_numel(spec.logical_shape) // spec.reduced_axis_length
        dtype_size = torch.empty((), dtype=key.dtype).element_size()
        for segment in by_semantic.get(key.semantic_id, ()):
            moved = segment.reduced_axis_length * tail_numel
            bytes_moved += moved * dtype_size
            if wave_bytes:
                rows, _, block = _bounded_rows(segment, wave_bytes, dtype_size)
                chunks_moved += segment.partition_stride * _ceil_div(rows, block)
            else:
                chunks_moved += _ceil_div(moved, RECOVERY_CHUNK_NUMEL)
    return RecoveryReport(
        bytes_moved=bytes_moved,
        chunks_moved=chunks_moved,
        rebuilt_params=sum(1 for key in state_keys if key.state_kind == RecoveryStateKind.MODEL),
        rebuilt_buckets=0,
        rebuilt_optimizer_states=sum(
            1 for key in state_keys if key.state_kind != RecoveryStateKind.MODEL
        ),
    )


def _shape_numel(shape: tuple[int, ...]) -> int:
    numel = 1
    for dim in shape:
        numel *= dim
    return numel
