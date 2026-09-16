# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Pure combinatorial enumeration of recovery target-layout shapes.

A shape is a multiset of per-replica profiles covering every surviving rank:
``ReplicaProfile(sizes, cut)`` gives one replica's ordered per-stage TP sizes and
per-stage layer counts. ``shapes`` enumerates every structurally feasible shape
over ``(num_ranks, num_layers, max_replicas)`` — nothing else. Donor relations,
layer balancing, and uniformity are not generation-layer concepts: they are
ordinary points in this space and live in downstream scoring.

``materialize`` binds a shape to placeholder rank ids ``0..N-1`` with
capacity-weighted microbatch counts; the physical rank-to-slot mapping is
re-decided by ``placement.place``.

Non-goals (by design): rank binding is decided by the three-phase lexicographic
``place()`` (exact over the node-mixture space, single- and multi-node alike);
microbatch counts are a deterministic capacity-derived rule, not searched;
partial-retire-plus-repool hybrids are outside the space. Full drainage at
production layer counts is infeasible and accepted — the lazy, canonically
ordered ``shapes`` iterator is the designated seam for the future smart search.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache, partial
from itertools import groupby
from math import floor
from typing import Callable, Iterator, Mapping, Sequence

from megatron.core.nonuniform_parallel_layout import (
    NonuniformParallelLayout,
    ReplicaPlan,
    ReplicaStage,
)

# The candidate-pool spec (real-model-search phase 2, owner ruling 2026-09-06):
# a stage's TP size is at most 8, a replica spans at most 8 pipeline stages,
# and a shape carries at least 2 replicas — the cardinality-1 instantiation
# of "a certified target must be recoverable after the next failure" (a
# dp >= 2 target survives any single-replica-destroying fault; RETIRE stays
# legal as the external, record-agnostic fallback). Module constants, not
# flags: there is no unconstrained path anywhere in the package. Mirrored by
# the walk_core kernel constants; the Rust differential harness pins the two
# faces together.
MAX_TP_SIZE = 8
MAX_STAGES = 8
MIN_REPLICAS = 2


@dataclass(frozen=True)
class ReplicaProfile:
    """One replica's pure structure: ordered per-stage TP sizes and layer counts."""

    sizes: tuple[int, ...]
    cut: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "sizes", tuple(self.sizes))
        object.__setattr__(self, "cut", tuple(self.cut))
        if not self.sizes or len(self.sizes) != len(self.cut):
            raise ValueError("sizes and cut must be non-empty and of equal length")
        if any(size < 1 for size in self.sizes) or any(count < 1 for count in self.cut):
            raise ValueError("every stage needs at least one rank and one layer")

    @property
    def num_ranks(self) -> int:
        """Return the replica's rank count (sum of per-stage TP sizes)."""

        return sum(self.sizes)

    @property
    def num_layers(self) -> int:
        """Return the replica's layer count (sum of per-stage layer counts)."""

        return sum(self.cut)

    @property
    def canonical_key(self) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
        """Total order used for multiset dedup; all sorting goes through this key."""

        return (len(self.sizes), self.sizes, self.cut)


@dataclass(frozen=True)
class Shape:
    """A full target-layout shape: per-replica profiles in canonical order.

    Canonical order: profiles sorted by ``num_ranks`` descending, then by
    ``canonical_key`` non-decreasing within equal rank counts. Exactly one
    ``Shape`` exists per multiset of profiles whose rank counts sum to
    ``num_ranks``.
    """

    profiles: tuple[ReplicaProfile, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "profiles", tuple(self.profiles))
        if not self.profiles:
            raise ValueError("a shape needs at least one replica profile")
        layer_counts = {profile.num_layers for profile in self.profiles}
        if len(layer_counts) != 1:
            raise ValueError("every replica profile must cover the same layer count")

    @property
    def num_ranks(self) -> int:
        """Return the total rank count covered by the shape."""

        return sum(profile.num_ranks for profile in self.profiles)

    @property
    def num_layers(self) -> int:
        """Return the layer count every replica profile covers."""

        return self.profiles[0].num_layers


def _compositions(total: int, parts: int, max_part: int | None = None) -> Iterator[tuple[int, ...]]:
    """All ordered positive-integer compositions of ``total`` into ``parts``, lexicographic.

    ``max_part`` bounds every part (the TP-size cap on ``sizes`` compositions;
    ``cut`` compositions pass ``None`` — layer counts are unbounded).
    """

    if parts == 1:
        if max_part is None or total <= max_part:
            yield (total,)
        return
    upper = total - parts + 1 if max_part is None else min(max_part, total - parts + 1)
    for first in range(1, upper + 1):
        for tail in _compositions(total - first, parts - 1, max_part):
            yield (first, *tail)


def partitions_desc(num_ranks: int, parts: int, min_part: int = 1) -> Iterator[tuple[int, ...]]:
    """Yield partitions of ``num_ranks`` into exactly ``parts`` non-increasing parts.

    Each part is at least ``min_part``; partitions arrive in descending
    lexicographic order, so each multiset of parts is produced exactly once.
    """

    def recurse(remaining: int, parts_left: int, upper: int) -> Iterator[tuple[int, ...]]:
        if parts_left == 1:
            if min_part <= remaining <= upper:
                yield (remaining,)
            return
        ceiling = min(upper, remaining - (parts_left - 1) * min_part)
        for first in range(ceiling, min_part - 1, -1):
            for tail in recurse(remaining - first, parts_left - 1, first):
                yield (first, *tail)

    yield from recurse(num_ranks, parts, num_ranks)


def replica_profiles(num_ranks: int, num_layers: int) -> Iterator[ReplicaProfile]:
    """Yield every ``(sizes, cut)`` profile of one replica, in canonical order.

    Generation order (pipeline stage count ascending, sizes lexicographic, cut
    lexicographic) equals ``canonical_key`` order. Pure function of its inputs.
    The pool spec caps the stage count (``MAX_STAGES``) and every stage's TP
    size (``MAX_TP_SIZE``); layer cuts are unbounded.
    """

    for pp in range(1, min(MAX_STAGES, num_ranks, num_layers) + 1):
        for sizes in _compositions(num_ranks, pp, MAX_TP_SIZE):
            for cut in _compositions(num_layers, pp):
                yield ReplicaProfile(sizes=sizes, cut=cut)


class _MemoList:
    """A sequence over a lazily-extended cache of an iterator.

    Indexed access pulls the underlying generator only as far as the highest
    index read; the cache is shared per rank value across partitions and
    replica choices, so consumers never touch the tail they don't need.
    """

    def __init__(self, iterator: Iterator) -> None:
        self._iterator = iterator
        self._cache: list = []

    def __getitem__(self, index: int):
        cache = self._cache
        while len(cache) <= index:
            try:
                cache.append(next(self._iterator))
            except StopIteration:
                raise IndexError(index)
        return cache[index]


def _combinations_with_replacement_lazy(
    pool: _MemoList, multiplicity: int, start: int = 0
) -> Iterator[tuple]:
    """``combinations_with_replacement(pool[start:], multiplicity)`` in the same
    lexicographic order, pulling ``pool`` lazily (itertools' version tuples its
    whole input on first step).
    """

    if multiplicity == 0:
        yield ()
        return
    index = start
    while True:
        try:
            first = pool[index]
        except IndexError:
            return
        for rest in _combinations_with_replacement_lazy(pool, multiplicity - 1, index):
            yield (first, *rest)
        index += 1


def _lazy_product(factories: Sequence[Callable[[], Iterator]]) -> Iterator[tuple]:
    """The cartesian product over per-choice factories (each call returns a
    fresh iterator), last choice advancing first — ``itertools.product``'s
    order without its eager ``tuple(pool)`` materialization.
    """

    def recurse(level: int, prefix: list) -> Iterator[tuple]:
        if level == len(factories):
            yield tuple(prefix)
            return
        for item in factories[level]():
            yield from recurse(level + 1, prefix + [item])

    yield from recurse(0, [])


def shapes(num_ranks: int, num_layers: int, max_replicas: int) -> Iterator[Shape]:
    """Yield every target shape over ``num_ranks`` survivors, canonically ordered.

    Replica-count ascending; partitions of ``num_ranks`` in descending
    lexicographic part order; equal-sized parts take profiles in non-decreasing
    canonical order (multiset dedup). Lazy and deterministic — ``max_replicas``
    bounds the replica count (each replica needs at least one microbatch). The
    per-value profile pools are lazily cached and pulled only as deep as the
    consumer reaches: at production scale a single pool is far too large to
    materialize, as are the combinations/product over it (the itertools
    versions tuple their whole input).
    """

    if num_ranks <= 0 or num_layers <= 0 or max_replicas <= 0:
        return
    if num_ranks < MIN_REPLICAS:
        return  # no dp>=2 partition exists: the space is empty (RETIRE territory)
    profiles_by_rank: dict[int, _MemoList] = {}
    for dp in range(MIN_REPLICAS, min(num_ranks, max_replicas) + 1):
        for part in partitions_desc(num_ranks, dp):
            factories = []
            for value, members in groupby(part):
                multiplicity = len(list(members))
                pool = profiles_by_rank.get(value)
                if pool is None:
                    pool = profiles_by_rank[value] = _MemoList(
                        replica_profiles(value, num_layers)
                    )
                factories.append(partial(_combinations_with_replacement_lazy, pool, multiplicity))
            for combo in _lazy_product(factories):
                yield Shape(tuple(profile for group in combo for profile in group))


def materialize(shape: Shape, total_microbatches: int) -> NonuniformParallelLayout:
    """Bind a shape to placeholder rank ids ``0..N-1`` with capacity-weighted microbatches.

    ``placement.place`` re-decides the physical rank-to-slot mapping, so only the
    logical structure and the derived microbatch split matter here.
    """

    replicas: list[ReplicaPlan] = []
    rank_id = 0
    for replica_index, profile in enumerate(shape.profiles):
        stages: list[ReplicaStage] = []
        layer_start = 0
        for stage_index, (tp_size, layer_count) in enumerate(zip(profile.sizes, profile.cut)):
            ranks = tuple(range(rank_id, rank_id + tp_size))
            rank_id += tp_size
            stages.append(
                ReplicaStage(
                    local_stage_id=stage_index,
                    layer_start=layer_start,
                    layer_end=layer_start + layer_count,
                    tp_size=tp_size,
                    tp_ranks=ranks,
                    leader_rank=ranks[0],
                )
            )
            layer_start += layer_count
        replicas.append(
            ReplicaPlan(
                replica_id=replica_index,
                stages=tuple(stages),
                num_microbatches=1,
                ranks=tuple(rank for stage in stages for rank in stage.tp_ranks),
                pipeline_leaders=tuple(stage.leader_rank for stage in stages),
            )
        )
    return NonuniformParallelLayout(_rebalance_for_capacity(tuple(replicas), total_microbatches))


def canonical_shape_string(shape: Shape) -> str:
    """Return the collision-free canonical name of a shape (biggest replica first)."""

    return ";".join(
        ",".join(str(size) for size in profile.sizes)
        + "|"
        + ",".join(str(count) for count in profile.cut)
        for profile in shape.profiles
    )


def largest_remainder_split(capacities: Sequence[float], total: int) -> list[int]:
    """Split ``total`` proportionally over ``capacities``, at least one each.

    The single definition of the microbatch split arithmetic: exact shares,
    floored with a floor of 1, the remainder by largest fractional part
    (index breaking ties), and decrements from the tail of that order when
    the floors overshot. Both ``materialize`` (via
    ``_rebalance_for_capacity``) and the utility bound
    (``bounds.microbatch_split``) compute through it, so the bound's split
    cannot drift from the layout's.
    """

    exact = tuple(total * capacity / sum(capacities) for capacity in capacities)
    counts = [max(1, floor(value)) for value in exact]
    remainder = total - sum(counts)
    order = sorted(
        range(len(counts)), key=lambda index: (-(exact[index] - floor(exact[index])), index)
    )
    if remainder >= 0:
        for index in order[:remainder]:
            counts[index] += 1
    else:
        for index in reversed(order):
            while remainder < 0 and counts[index] > 1:
                counts[index] -= 1
                remainder += 1
    return counts


def replica_capacity(layer_counts: Sequence[int], tp_sizes: Sequence[int]) -> float:
    """Microbatch capacity of one replica: the inverse of its slowest stage's cost.

    The stage cost is ``layers / tp_size``; the single definition shared by
    ``materialize`` (via ``_rebalance_for_capacity``) and the utility bound
    (``bounds.microbatch_split``), so the bound's capacity ratios cannot drift
    from the layout's.
    """

    return 1.0 / max(layer_count / size for layer_count, size in zip(layer_counts, tp_sizes))


def _rebalance_for_capacity(
    replicas: tuple[ReplicaPlan, ...], total_microbatches: int
) -> tuple[ReplicaPlan, ...]:
    """Allocate microbatches in proportion to each replica's slowest-stage capacity."""

    capacities = tuple(
        replica_capacity(
            (stage.num_layers for stage in replica.stages),
            (stage.tp_size for stage in replica.stages),
        )
        for replica in replicas
    )
    if total_microbatches < len(replicas):
        raise ValueError("global microbatch count is too small for active replicas")
    counts = largest_remainder_split(capacities, total_microbatches)
    return tuple(
        replace(replica, num_microbatches=count) for replica, count in zip(replicas, counts)
    )


def allowed_tp_sizes(model_dims: Mapping[str, int | None], num_ranks: int) -> frozenset[int]:
    """TP sizes every stage may use under the stage-local divisibility constraints.

    ``validate_stage_local_model_dims`` reads only each stage's ``tp_size``
    (a model dimension fails iff it is not divisible by it), so the filter
    reduces exactly to this set. ``None`` dimensions are skipped; ``1`` is
    always allowed. ``MAX_TP_SIZE`` caps the set outright (the pool spec) —
    for no-GQA models whose dimensions divide 16/32 this is the binding
    constraint, not a backstop.
    """

    values = [value for value in model_dims.values() if value is not None]
    return frozenset(
        size
        for size in range(1, min(num_ranks, MAX_TP_SIZE) + 1)
        if all(value % size == 0 for value in values)
    )


def shape_dims_ok(shape: Shape, allowed: frozenset[int]) -> bool:
    """Shape-level equivalent of the model-dimension filter on a materialized layout."""

    return all(size in allowed for profile in shape.profiles for size in profile.sizes)


@lru_cache(maxsize=None)
def _profile_dims_reachable(num_ranks: int, num_layers: int, allowed: frozenset[int]) -> bool:
    """A profile of ``num_ranks`` exists with every stage TP size in ``allowed``.

    Stage counts range up to ``min(MAX_STAGES, num_ranks, num_layers)`` (the
    pool spec caps the stage count; a stage needs at least one rank and one
    layer), so this is reachability of ``num_ranks`` within that many
    allowed-sized additions.
    """

    limit = min(MAX_STAGES, num_ranks, num_layers)
    reachable = {0}
    for _ in range(limit):
        reachable |= {
            total + size for total in reachable for size in allowed if total + size <= num_ranks
        }
    return num_ranks in reachable


@lru_cache(maxsize=None)
def any_dims_ok_shape(
    num_ranks: int, num_layers: int, max_replicas: int, allowed: frozenset[int]
) -> bool:
    """Exact existence test for a dims-ok shape over ``(N, L, max_replicas)``.

    Two exact cover DP stages: a replica profile of ``v`` ranks exists with
    all stage TP sizes allowed, and ``num_ranks`` partitions into at least
    ``MIN_REPLICAS`` and at most ``min(num_ranks, max_replicas)`` such
    replica values (the pool spec's dp >= 2 floor — a dp = 1 shape, however
    dims-ok, is not a pool member). The space CAN be empty — e.g.
    ``allowed == {1}`` with ``num_ranks > num_layers * max_replicas``, or
    any grid whose only dims-ok covers are single-replica — so emptiness
    must be decided, never assumed.
    """

    if num_ranks <= 0 or num_layers <= 0 or max_replicas <= 0 or not allowed:
        return False
    if num_ranks < MIN_REPLICAS or max_replicas < MIN_REPLICAS:
        return False
    ok_values = [
        value
        for value in range(1, num_ranks + 1)
        if _profile_dims_reachable(value, num_layers, allowed)
    ]
    if not ok_values:
        return False
    # Sums coverable with at least MIN_REPLICAS parts: seed with the exact
    # two-part sums, then close one part at a time within the part budget.
    multi = {a + b for a in ok_values for b in ok_values if a + b <= num_ranks}
    if num_ranks in multi:
        return True
    for _ in range(min(num_ranks, max_replicas) - MIN_REPLICAS):
        multi |= {
            total + value for total in multi for value in ok_values if total + value <= num_ranks
        }
        if num_ranks in multi:
            return True
    return False


def clear_compile_caches() -> None:
    """Drop the dims-reachability memos populated by one compile.

    Clears ``_profile_dims_reachable`` and ``any_dims_ok_shape`` — the
    latter is deliberately a public name whose cache is managed here,
    because its only unbounded-consumption caller is the compile's
    candidate filtering. Keys are small integer grids, so this is a
    predictability measure (no stale grid across recompiles), not a
    leak fix. Pure memoization: clearing is semantically neutral, and
    the compile's ``finally`` calls this exactly once at the end.
    Idempotent and harmless on ranks that never populated it.
    """

    _profile_dims_reachable.cache_clear()
    any_dims_ok_shape.cache_clear()


__all__ = [
    "ReplicaProfile",
    "Shape",
    "allowed_tp_sizes",
    "any_dims_ok_shape",
    "clear_compile_caches",
    "canonical_shape_string",
    "largest_remainder_split",
    "materialize",
    "partitions_desc",
    "replica_capacity",
    "replica_profiles",
    "shape_dims_ok",
    "shapes",
]
