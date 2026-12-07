"""Pure-CPU ownership diff planner for dense GPT nonuniform parallel recovery (Part 1).

This module derives, without ``torch.distributed`` or any process group, the
parameter-byte routing needed to move from an ``old`` nonuniform parallel layout to a ``new``
(recovery) nonuniform parallel layout after one or more ranks fail. It emits, per surviving
target rank, the list of :class:`ShardSegment` that must be delivered to it.

Coordinate system
-----------------
Every segment is expressed in *reduced-axis logical* coordinates: for a
parameter partitioned along ``partition_dim`` with ``partition_stride`` pieces,
the reduced axis has length ``L // partition_stride`` and every rank owns a
single contiguous reduced range regardless of stride. This mirrors the
``_strided_exchange_piece_for_pair`` math already used by the runtime: a reduced
range is replicated across the ``partition_stride`` physical pieces downstream.
Replicated parameters use a degenerate reduced axis of length 1.

Because a single :class:`ShardSegment` is a shared global reduced range between
one source and one target, send/recv are symmetric by construction: each side
subtracts its own shard start to obtain local buffer offsets.

Scope: this file plans parameter-byte routing only. It creates no process
group, no pipeline metadata, and no PP topology. Building temporary transports
from ``source_pairs`` (Part 2) and reconnecting PP topology (Part 4) consume
this plan but live elsewhere.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Mapping

from megatron.core.nonuniform_parallel_layout import (
    NonuniformParallelLayout,
    ParameterSemanticId,
    ReplicaPlan,
    ReplicaStage,
)

SourceClass = str  # one of the constants below
SELF: SourceClass = "self"
INTRA_REPLICA: SourceClass = "intra_replica"
DONOR: SourceClass = "donor"
_SOURCE_CLASS_PRIORITY = {SELF: 0, INTRA_REPLICA: 1, DONOR: 2}


def _reduced_range(length: int, degree: int, rank: int) -> tuple[int, int]:
    """Half-open reduced range ``[lo, hi)`` owned by ``rank`` of ``degree``."""

    return ((rank * length) // degree, ((rank + 1) * length) // degree)


@dataclass(frozen=True)
class ParameterSpec:
    """Static per-semantic sharding metadata not derivable from a layout.

    A layout knows which ranks own which layers and their TP degree, but not the
    shape of each parameter nor which axis it is partitioned along. That comes
    from the built model and is passed in as a single schema shared by both the
    old and new layouts, which makes the "shape/dim/stride consistent across
    old/new" invariant hold by construction.
    """

    partition_dim: int | None
    partition_stride: int
    logical_shape: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.partition_stride <= 0:
            raise ValueError(f"partition_stride must be positive, got {self.partition_stride}")
        if not self.logical_shape:
            raise ValueError("logical_shape cannot be empty")
        if self.partition_dim is None:
            if self.partition_stride != 1:
                raise ValueError("replicated parameters must have partition_stride == 1")
            return
        if not 0 <= self.partition_dim < len(self.logical_shape):
            raise ValueError(
                f"partition_dim {self.partition_dim} out of range for shape {self.logical_shape}"
            )
        axis = self.logical_shape[self.partition_dim]
        if axis % self.partition_stride != 0:
            raise ValueError(
                f"axis length {axis} is not divisible by partition_stride {self.partition_stride}"
            )

    @property
    def reduced_axis_length(self) -> int:
        """Length of the reduced (per-stride-piece) partition axis."""

        if self.partition_dim is None:
            return 1
        return self.logical_shape[self.partition_dim] // self.partition_stride


@dataclass(frozen=True)
class OwnershipEntry:
    """One (semantic, rank) ownership record derived from a layout + schema."""

    semantic_id: ParameterSemanticId
    global_rank: int
    replica_id: int
    tp_size: int
    tp_rank: int
    partition_dim: int | None
    partition_stride: int
    logical_shape: tuple[int, ...]

    def reduced_range(self) -> tuple[int, int]:
        """Reduced-axis range ``[lo, hi)`` this rank owns for the semantic."""

        if self.partition_dim is None:
            return (0, 1)
        return _reduced_range(
            self.logical_shape[self.partition_dim] // self.partition_stride,
            self.tp_size,
            self.tp_rank,
        )


@dataclass(frozen=True)
class ShardSegment:
    """One reduced-axis logical slice that must move ``source`` -> ``target``.

    ``reduced_axis_offset`` and ``reduced_axis_length`` are global reduced-axis
    coordinates shared by both endpoints. ``source_local_offset`` /
    ``target_local_offset`` convert them to each side's local shard offsets.
    """

    semantic_id: ParameterSemanticId
    source_rank: int
    target_rank: int
    source_class: SourceClass
    logical_shape: tuple[int, ...]
    partition_dim: int | None
    partition_stride: int
    reduced_axis_offset: int
    reduced_axis_length: int

    def source_local_offset(self, source_entry: OwnershipEntry) -> int:
        """Local reduced offset on the source shard for this segment."""

        lo, _ = source_entry.reduced_range()
        return self.reduced_axis_offset - lo

    def target_local_offset(self, target_entry: OwnershipEntry) -> int:
        """Local reduced offset on the target shard for this segment."""

        lo, _ = target_entry.reduced_range()
        return self.reduced_axis_offset - lo


@dataclass
class MigrationPlan:
    """Parameter-byte routing from one nonuniform parallel layout to a recovery layout."""

    segments: tuple[ShardSegment, ...]
    source_pairs: frozenset[tuple[int, int]]
    old_layout_digest: str
    new_layout_digest: str
    param_schema_digest: str
    invariants_summary: dict[str, int] = field(default_factory=dict)

    @property
    def segments_by_rank(self) -> dict[int, tuple[ShardSegment, ...]]:
        """Segments grouped by the target rank that must receive them."""

        grouped: dict[int, list[ShardSegment]] = defaultdict(list)
        for segment in self.segments:
            grouped[segment.target_rank].append(segment)
        return {rank: tuple(segs) for rank, segs in grouped.items()}

    def segments_for_target(self, rank: int) -> tuple[ShardSegment, ...]:
        """Return segments received by one target rank."""

        return tuple(segment for segment in self.segments if segment.target_rank == rank)

    def segments_for_source(self, rank: int) -> tuple[ShardSegment, ...]:
        """Return segments sent by one source rank."""

        return tuple(segment for segment in self.segments if segment.source_rank == rank)


def _stage_for_semantic(replica: ReplicaPlan, semantic: ParameterSemanticId) -> ReplicaStage:
    """Return the replica-local stage that owns one semantic parameter."""

    if semantic.component == "embedding":
        return replica.stages[0]
    if semantic.component in ("final_norm", "output"):
        return replica.stages[-1]
    layer_id = semantic.layer_id
    for stage in replica.stages:
        if stage.layer_start <= layer_id < stage.layer_end:
            return stage
    raise ValueError(
        f"decoder layer {layer_id} is not covered by any stage in replica {replica.replica_id}"
    )


def _build_ownership(
    layout: NonuniformParallelLayout, param_schema: Mapping[ParameterSemanticId, ParameterSpec]
) -> dict[ParameterSemanticId, tuple[OwnershipEntry, ...]]:
    """Derive per-semantic ownership entries for every rank in ``layout``."""

    ownership: dict[ParameterSemanticId, tuple[OwnershipEntry, ...]] = {}
    for semantic, spec in param_schema.items():
        entries: list[OwnershipEntry] = []
        for replica in layout.replicas:
            stage = _stage_for_semantic(replica, semantic)
            for tp_rank, global_rank in enumerate(stage.tp_ranks):
                entries.append(
                    OwnershipEntry(
                        semantic_id=semantic,
                        global_rank=global_rank,
                        replica_id=replica.replica_id,
                        tp_size=stage.tp_size,
                        tp_rank=tp_rank,
                        partition_dim=spec.partition_dim,
                        partition_stride=spec.partition_stride,
                        logical_shape=spec.logical_shape,
                    )
                )
        ownership[semantic] = tuple(entries)
    return ownership


def build_ownership_index(
    layout: NonuniformParallelLayout, param_schema: Mapping[ParameterSemanticId, ParameterSpec]
) -> dict[tuple[ParameterSemanticId, int], OwnershipEntry]:
    """Derive a flat ``(semantic_id, rank) -> OwnershipEntry`` recovery index."""

    return {
        (semantic_id, entry.global_rank): entry
        for semantic_id, entries in _build_ownership(layout, param_schema).items()
        for entry in entries
    }


def _source_class(
    source: OwnershipEntry, target: OwnershipEntry, target_replica_ranks: frozenset[int]
) -> SourceClass:
    """Classify by rank geometry, never by replica-id equality.

    Target replica IDs are reassigned arbitrarily between layouts, so an id
    comparison spans two unrelated id spaces and can collide: a donor would be
    misrouted into the intra-replica launch phase, which only rebuilding ranks
    execute, deadlocking the transfer. ``target_replica_ranks`` is the target's
    replica rank set in the NEW layout; a source inside it is a replica-mate.
    """

    if source.global_rank == target.global_rank:
        return SELF
    if source.global_rank in target_replica_ranks:
        return INTRA_REPLICA
    return DONOR


def _select_source(
    covering: list[OwnershipEntry], target: OwnershipEntry, target_replica_ranks: frozenset[int]
) -> OwnershipEntry:
    """Pick the highest-priority source: self > intra-replica > donor, then rank."""

    return min(
        covering,
        key=lambda entry: (
            _SOURCE_CLASS_PRIORITY[_source_class(entry, target, target_replica_ranks)],
            entry.global_rank,
        ),
    )


def _plan_semantic_for_target(
    target: OwnershipEntry,
    old_owners: tuple[OwnershipEntry, ...],
    target_replica_ranks: frozenset[int],
    self_entry: OwnershipEntry | None = None,
) -> list[ShardSegment]:
    """Cover one target's reduced range exactly once from the best old owners.

    ``self_entry`` is the target rank's own surviving old entry, if any. When
    it covers the whole target range the result is a single SELF segment:
    SELF outranks every other source on each elementary interval, so the
    full scan would pick it everywhere and merge the runs into one segment.
    """

    target_lo, target_hi = target.reduced_range()
    if target_hi <= target_lo:
        return []

    if self_entry is not None:
        self_lo, self_hi = self_entry.reduced_range()
        if self_lo <= target_lo and target_hi <= self_hi:
            return [
                ShardSegment(
                    semantic_id=target.semantic_id,
                    source_rank=target.global_rank,
                    target_rank=target.global_rank,
                    source_class=SELF,
                    logical_shape=target.logical_shape,
                    partition_dim=target.partition_dim,
                    partition_stride=target.partition_stride,
                    reduced_axis_offset=target_lo,
                    reduced_axis_length=target_hi - target_lo,
                )
            ]

    overlaps: list[tuple[OwnershipEntry, int, int]] = []
    for source in old_owners:
        source_lo, source_hi = source.reduced_range()
        lo = max(target_lo, source_lo)
        hi = min(target_hi, source_hi)
        if hi > lo:
            overlaps.append((source, lo, hi))

    boundaries = sorted(
        {target_lo, target_hi} | {lo for _, lo, _ in overlaps} | {hi for _, _, hi in overlaps}
    )
    # Choose the best source for each elementary interval, then merge runs that
    # share a source rank into a single segment.
    chosen: list[tuple[OwnershipEntry, int, int]] = []
    for lo, hi in zip(boundaries, boundaries[1:]):
        covering = [source for source, s_lo, s_hi in overlaps if s_lo <= lo and hi <= s_hi]
        if not covering:
            raise ValueError(
                f"no surviving source or donor covers {target.semantic_id} reduced "
                f"range [{lo}, {hi}) for target rank {target.global_rank}"
            )
        best = _select_source(covering, target, target_replica_ranks)
        if chosen and chosen[-1][0].global_rank == best.global_rank:
            prev_source, prev_lo, _ = chosen[-1]
            chosen[-1] = (prev_source, prev_lo, hi)
        else:
            chosen.append((best, lo, hi))

    return [
        ShardSegment(
            semantic_id=target.semantic_id,
            source_rank=source.global_rank,
            target_rank=target.global_rank,
            source_class=_source_class(source, target, target_replica_ranks),
            logical_shape=target.logical_shape,
            partition_dim=target.partition_dim,
            partition_stride=target.partition_stride,
            reduced_axis_offset=lo,
            reduced_axis_length=hi - lo,
        )
        for source, lo, hi in chosen
    ]


def layout_digest(layout: NonuniformParallelLayout) -> str:
    """Stable digest for a layout."""

    parts = [f"replicas={layout.dp_size}", f"layers={layout.num_layers}"]
    for replica in layout.replicas:
        stages_str = ",".join(
            f"{stage.layer_start}:{stage.layer_end}x{stage.tp_size}@{stage.tp_ranks}"
            for stage in replica.stages
        )
        parts.append(f"r{replica.replica_id}:mb{replica.num_microbatches}[{stages_str}]")
    return sha256(";".join(parts).encode("utf-8")).hexdigest()[:16]


def param_schema_digest(schema: Mapping[ParameterSemanticId, ParameterSpec]) -> str:
    """Stable digest for a param schema."""

    items = sorted(schema.items(), key=lambda pair: pair[0])
    parts = [
        f"{semantic!r}:{spec.partition_dim}:{spec.partition_stride}:{spec.logical_shape}"
        for semantic, spec in items
    ]
    return sha256("\n".join(parts).encode("utf-8")).hexdigest()[:16]


def _alive_old_owners(
    old_layout: NonuniformParallelLayout,
    param_schema: Mapping[ParameterSemanticId, ParameterSpec],
    failed: frozenset[int],
) -> dict[ParameterSemanticId, tuple[tuple[OwnershipEntry, ...], dict[int, OwnershipEntry]]]:
    """Per semantic: the surviving old owners and the same entries keyed by rank."""

    alive = {}
    for semantic, entries in _build_ownership(old_layout, param_schema).items():
        owners = tuple(entry for entry in entries if entry.global_rank not in failed)
        alive[semantic] = (owners, {entry.global_rank: entry for entry in owners})
    return alive


def _plan_segments(
    alive_old: Mapping[
        ParameterSemanticId, tuple[tuple[OwnershipEntry, ...], dict[int, OwnershipEntry]]
    ],
    new_layout: NonuniformParallelLayout,
    param_schema: Mapping[ParameterSemanticId, ParameterSpec],
) -> list[ShardSegment]:
    """Sorted segments delivering every ``param_schema`` semantic of ``new_layout``."""

    new_ownership = _build_ownership(new_layout, param_schema)
    new_replica_ranks = {
        replica.replica_id: frozenset(replica.ranks) for replica in new_layout.replicas
    }

    segments: list[ShardSegment] = []
    for semantic, targets in new_ownership.items():
        old_owners, old_by_rank = alive_old[semantic]
        for target in targets:
            segments.extend(
                _plan_semantic_for_target(
                    target,
                    old_owners,
                    new_replica_ranks[target.replica_id],
                    self_entry=old_by_rank.get(target.global_rank),
                )
            )

    segments.sort(
        key=lambda segment: (
            segment.semantic_id,
            segment.target_rank,
            segment.reduced_axis_offset,
            segment.source_rank,
        )
    )
    return segments


def build_migration_plan(
    old_layout: NonuniformParallelLayout,
    new_layout: NonuniformParallelLayout,
    param_schema: Mapping[ParameterSemanticId, ParameterSpec],
    failed_ranks: frozenset[int] | set[int] | tuple[int, ...] = frozenset(),
) -> MigrationPlan:
    """Plan parameter-byte routing from ``old_layout`` to ``new_layout``.

    ``param_schema`` maps every semantic parameter to its static sharding spec
    and is shared by both layouts. ``failed_ranks`` are excluded from source
    selection and must not appear in ``new_layout``. Target replica IDs may be
    reassigned arbitrarily (the data-parallel degree may change); routing is
    computed purely from per-rank ownership overlap across all replicas.

    Preconditions:
    - old/new must have the same num_layers.
    - new_layout.active_ranks must not intersect failed_ranks.
    - new_layout.active_ranks must be a subset of old_layout.active_ranks.
    """

    failed = frozenset(failed_ranks)

    if old_layout.num_layers != new_layout.num_layers:
        raise ValueError(
            f"num_layers changed: old has {old_layout.num_layers}, "
            f"new has {new_layout.num_layers}"
        )

    old_ranks = frozenset(old_layout.active_ranks)
    new_ranks = frozenset(new_layout.active_ranks)
    new_only_ranks = new_ranks - old_ranks
    if new_only_ranks:
        raise ValueError(
            "target layout contains ranks absent from the old layout: " f"{sorted(new_only_ranks)}"
        )

    # Validate failed ranks not in new layout.
    resurrected = failed & new_ranks
    if resurrected:
        raise ValueError(
            f"failed ranks {sorted(resurrected)} must not appear as targets in the new layout"
        )

    ordered = tuple(
        _plan_segments(
            _alive_old_owners(old_layout, param_schema, failed), new_layout, param_schema
        )
    )
    source_pairs = frozenset(
        (segment.source_rank, segment.target_rank)
        for segment in ordered
        if segment.source_rank != segment.target_rank
    )
    summary = {
        "num_segments": len(ordered),
        "num_source_pairs": len(source_pairs),
        "num_donor_segments": sum(1 for s in ordered if s.source_class == DONOR),
        "num_semantics": len(param_schema),
    }
    return MigrationPlan(
        segments=ordered,
        source_pairs=source_pairs,
        old_layout_digest=layout_digest(old_layout),
        new_layout_digest=layout_digest(new_layout),
        param_schema_digest=param_schema_digest(param_schema),
        invariants_summary=summary,
    )
