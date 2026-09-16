# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Three-phase lexicographic rank placement for recovery skeletons.

``place`` binds surviving ranks onto a candidate skeleton's slots under the
strict lexicographic objective (TP communication, PP communication, migration
bytes): be as communication-optimal as possible first, then migrate as few
bytes as possible. RETIRE skeletons are exempt — their layout already binds
the survivors verbatim and the executor migrates nothing on that path, so
``place`` returns the identity binding for them (see ``place``). Each
physical quantity lives in exactly one place — the
placement search optimizes the one-time migration cost in bytes (the same
quantity ``r_hat`` charges to recovery time), while the persistent throughput
cost of a placement enters ``q_low_fidelity`` through per-stage link
overheads, never here.

Three phases:

* **P0** flattens the skeleton into its slot sequence (replica-major stage
  order — exactly ``layout.active_ranks`` order, which ``realize_skeleton``
  consumes positionally). Every slot of a stage shares the ownership class
  ``(layer_start, layer_end, tp_size)``; slot 0 is the leader slot.
* **P1** assigns each stage a node mixture (how many of its TP-group ranks
  come from each node) plus a leader node. Ranks are physically pinned to
  their nodes, so mixtures are constrained by each node's surviving-rank
  supply. This phase fixes the whole communication cost: within one node
  mixture no rebinding can change any link class. The assignment is the
  exact joint optimum over all stages' mixtures at once — a depth-first
  branch-and-bound over the mixture product space with two monotone bounds
  (partial TP/PP sums only grow; the migration closed form
  ``sum_c w_c * max(0, demand_c - supply_c)`` over accumulated demand only
  grows), with scaled integer weights ``w_c = layers_c * (lcm // tp_c)`` —
  order-isomorphic to migration bytes, so no float tie can arise inside this
  module. Every pattern attaining the joint optimum is kept, because
  different optimal patterns reify to different tuples.
* **P2** reifies concrete ranks slot by slot, always taking the smallest
  surviving rank that respects the node mixture, the leader constraint, and
  keeps the migration optimum achievable (a residual closed-form check).
  Reifying every optimal pattern and keeping the smallest tuple yields the
  lexicographically smallest optimal tuple — the same tie-break semantics
  the exhaustive predecessor guaranteed.

Optimality: the output is the exact lexicographic optimum over the node
mixture space, single- and multi-node alike (single-node domains have exactly
one mixture per stage, so the search degenerates to a single pattern). The
fault-cycle objective ``J = argmax Q * E[(C - R_hat)^+]`` remains an upgrade
slot — the lexicographic order is that objective's large-mean-time-to-failure
limit. Search cost grows with the mixture product (at most
``C(#nodes + tp - 1, tp)`` options per stage); the ``lru_cache`` on
``_optimal_patterns`` amortizes it across realizations sharing a canonical
supply view.

Invariant this module relies on: every stage carries at least one layer, so
every ownership class has strictly positive migration weight. A zero-layer
stage would make its class free to mismatch and break the closed form.
"""

from __future__ import annotations

import functools
import itertools
import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Collection

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout, rank_ownership_index
from megatron.core.recovery_decision.physical_topology import (
    LinkClass,
    PhysicalTopology,
    link_class_for_nodes,
)
from megatron.core.recovery_decision.skeleton_library import (
    OwnerClass,
    Skeleton,
    StageView,
    realize_skeleton,
)
from megatron.core.recovery_decision.static_identity import (
    PhysicalPlacementFeatures,
    physical_features,
)


@dataclass(frozen=True)
class PlacementContext:
    """Precomputed placement inputs shared by every skeleton on one (source, surviving) pair.

    Holds the source layout, the ordered surviving ranks, the topology, the
    canonical supply views, and the source ownership index — every invariant
    ``place`` and its helpers consume. The ownership index and supply views are
    computed exactly once here, so ``place`` never re-derives them per
    skeleton.
    """

    source: NonuniformParallelLayout
    surviving: tuple[int, ...]
    topology: PhysicalTopology
    views: SupplyViews
    source_owner: dict[int, OwnerClass]


@dataclass(frozen=True)
class RealizedPlacement:
    """One candidate realized on a placement: the skeleton, placement, and features."""

    realized: Skeleton
    placement: tuple[int, ...]
    features: PhysicalPlacementFeatures


def prepare_placement_context(
    source_layout: NonuniformParallelLayout,
    surviving_ranks: Collection[int],
    topology: PhysicalTopology,
) -> PlacementContext:
    """Validate one (source, surviving) pair and build its shared placement inputs."""

    surviving = tuple(sorted(surviving_ranks))
    if len(set(surviving)) != len(surviving):
        raise ValueError("surviving_ranks cannot contain duplicates")
    unknown = set(surviving) - set(source_layout.active_ranks)
    if unknown:
        raise ValueError(f"surviving ranks are absent from source layout: {sorted(unknown)}")
    topology.validate_against_layout(source_layout)
    source_owner = rank_ownership_index(source_layout)
    views = canonical_supply_view(surviving, source_owner, topology)
    return PlacementContext(
        source=source_layout,
        surviving=surviving,
        topology=topology,
        views=views,
        source_owner=source_owner,
    )


def place(context: PlacementContext, skeleton: Skeleton) -> tuple[int, ...]:
    """Return the lexicographically minimal optimal ordered target-rank placement.

    The placement tuple aligns positionally with ``skeleton.layout.active_ranks``.
    Placement is J-free by construction: the fault-cycle objective is an
    upgrade slot (see the module docstring), not an input here. All per-call
    validation and invariant derivation live in ``prepare_placement_context``;
    ``place`` only consumes the precomputed context.

    RETIRE is the one candidate exempt from the search: its layout already
    binds the surviving replicas verbatim, and the executor's RETIRE path
    performs NO state migration (no transfer, no rebuild set), so the only
    legal binding is the identity — every rank stays in its own slot. The
    topology-optimal rebinding this search would return for the same slot
    structure can move a rank onto ANOTHER replica's same-class slot, which
    the ownership invariant counts as a migration the executor never
    performs. ``realize_skeleton`` relabels slot-for-slot, so the identity
    tuple reproduces the retire layout bit-for-bit.
    """

    surviving = context.surviving
    if len(surviving) < skeleton.layout.num_active_ranks:
        raise ValueError("not enough surviving ranks for skeleton")
    if skeleton.is_retire:
        return tuple(skeleton.layout.active_ranks)
    views = context.views
    patterns = _transpose_patterns(
        _optimal_patterns(skeleton.stage_view, views.canonical_supply, views.canonical_racks), views
    )
    view = skeleton.stage_view
    if len(patterns) == 1:
        # Single-pattern domains (single-node always, most ties elsewhere) skip
        # the generator + min machinery.
        return _assign_ranks(
            view, patterns[0], views.real_supply, surviving, context.topology, context.source_owner
        )
    return min(
        _assign_ranks(
            view, pattern, views.real_supply, surviving, context.topology, context.source_owner
        )
        for pattern in patterns
    )


def realize_candidate(context: PlacementContext, candidate: Skeleton) -> RealizedPlacement:
    """Place ``candidate`` on the context's survivors and return the realized placement.

    The single ``place -> realize_skeleton -> features`` assembly shared by the
    online engine and the coverage compile (which wraps it in its statics
    memo); the frozen bit-exactness oracle transcribes its own copy by design.
    """

    placement = place(context, candidate)
    realized = Skeleton(
        layout=realize_skeleton(candidate, placement),
        is_retire=candidate.is_retire,
        retired_replica_ids=candidate.retired_replica_ids,
        name=candidate.name,
    )
    features = physical_features(realized.layout, context.topology, context.source_owner)
    return RealizedPlacement(realized=realized, placement=placement, features=features)


@dataclass(frozen=True)
class SupplyViews:
    """Real and canonical views of the surviving per-node class supply.

    ``real_supply`` is keyed by real node id (ascending). The canonical views
    relabel surviving nodes by ``(rack class, class supply, node id)`` so
    sigma-equivalent realizations — same per-node class multiset up to a
    class-preserving node bijection — share one ``_optimal_patterns`` cache
    entry. ``order[i]`` is the real node id at canonical position ``i``.
    """

    real_supply: tuple[tuple[int, tuple[tuple[OwnerClass, int], ...]], ...]
    canonical_supply: tuple[tuple[int, tuple[tuple[OwnerClass, int], ...]], ...]
    canonical_racks: tuple[int, ...]
    order: tuple[int, ...]
    surviving: tuple[int, ...]


def canonical_supply_view(
    surviving: tuple[int, ...], source_owner: dict[int, OwnerClass], topology: PhysicalTopology
) -> SupplyViews:
    """Return the per-node surviving-class supply and the rack partition, real and canonical.

    This is the single derivation of the supply invariant; every later phase
    (the pattern search and the rank reification) materializes mutable copies
    from these tuples instead of re-deriving them from ``surviving``. The
    sorted ``surviving`` tuple rides along so ``place`` can reject a caller's
    stale view at the seam.
    """

    per_node: dict[int, Counter] = {}
    for rank in surviving:
        node = topology.node_of(rank)
        per_node.setdefault(node, Counter())[source_owner[rank]] += 1
    entries = {node: tuple(sorted(per_node[node].items())) for node in per_node}
    real_supply = tuple((node, entries[node]) for node in sorted(per_node))
    real_racks = tuple(topology.node_to_rack[node] for node in range(topology.num_nodes))
    order = tuple(sorted(per_node, key=lambda node: (real_racks[node], entries[node], node)))
    canonical_supply = tuple((position, entries[node]) for position, node in enumerate(order))
    canonical_racks = tuple(real_racks[node] for node in order)
    return SupplyViews(
        real_supply=real_supply,
        canonical_supply=canonical_supply,
        canonical_racks=canonical_racks,
        order=order,
        surviving=tuple(surviving),
    )


def _transpose_patterns(
    patterns: tuple[tuple[tuple[tuple[int, ...], int], ...], ...], views: SupplyViews
) -> tuple[tuple[tuple[tuple[int, ...], int], ...], ...]:
    """Map canonical node-position patterns back onto real node ids.

    ``counts`` vectors arrive aligned with ``canonical_supply``'s positional
    node ids; ``_assign_ranks`` consumes them aligned with ``real_supply``'s
    ascending node ids, and the leader must name a real node. The relabeling
    is a bijection on the surviving-node set and the objective is
    label-invariant, so the transposed pattern set equals the real-keyed one.
    """

    position_of_node = {node: position for position, node in enumerate(views.order)}
    to_real = tuple(position_of_node[node] for node, _ in views.real_supply)
    return tuple(
        tuple(
            (tuple(counts[position] for position in to_real), views.order[leader])
            for counts, leader in pattern
        )
        for pattern in patterns
    )


def _node_pair_class(left: int, right: int, racks: tuple[int, ...]) -> int:
    """Return the link class between two distinct-or-equal nodes as an int."""

    return int(link_class_for_nodes(left, right, racks))


def _support_straddle(support: list[int], racks: tuple[int, ...]) -> int:
    """Return the worst link class spanned by a node support set."""

    worst = int(LinkClass.INTRA_NODE)
    for index, left in enumerate(support):
        for right in support[index + 1 :]:
            worst = max(worst, _node_pair_class(left, right, racks))
    return worst


@functools.lru_cache(maxsize=None)
def _optimal_patterns(
    view: StageView,
    supply: tuple[tuple[int, tuple[tuple[OwnerClass, int], ...]], ...],
    racks: tuple[int, ...],
) -> tuple[tuple[tuple[int, ...], int], ...]:
    """Exact joint node-mixture search: every optimal per-stage pattern.

    The memo key is exact: the skeleton's structural stage view plus the
    per-node surviving class supply plus the rack partition determine the
    output, and the count vectors align with ``supply``'s node order. The
    stage view is the pure function of the layout structure the search reads,
    so keying on it (rather than the full layout) lets sigma-equivalent
    realizations share one cache entry without re-deriving rank labels;
    ``_transpose_patterns`` maps the positional node ids back onto real ones.
    The objective is the joint lexicographic ``(sum of TP straddle terms,
    sum of PP hop classes, shortfall bytes)`` over all stages at once. Stages
    are visited in replica-major order (so each stage's PP hop to its
    predecessor is known when the stage is placed); a branch is cut as soon
    as its partial TP/PP sums lexicographically exceed the incumbent optimum,
    or — on an equal TP/PP prefix — its accumulated shortfall already
    exceeds the incumbent bytes. Every pattern attaining the optimum is
    returned because the caller breaks their tie by reified tuple.
    """

    nodes = tuple(node for node, _ in supply)
    available = {node: sum(count for _, count in classes) for node, classes in supply}
    node_supply = {node: dict(classes) for node, classes in supply}
    classes = {row[1] for row in view}
    lcm = math.lcm(*(row[0] for row in view))
    weights = {cls: (cls[1] - cls[0]) * (lcm // cls[2]) for cls in classes}
    demand = {node: Counter() for node in nodes}

    def shortfall_delta(node: int, cls: OwnerClass, count: int) -> int:
        """Marginal closed-form bytes of adding ``count`` slots of ``cls`` at ``node``."""

        weight = weights[cls]
        deficit = demand[node].get(cls, 0) - node_supply[node].get(cls, 0)
        return weight * (max(0, deficit + count) - max(0, deficit))

    # Per-stage candidate mixtures: counts aligned with ``nodes``, TP straddle
    # term, support as ``(node, count)`` pairs. Node-pure low-node mixtures
    # come first so strong incumbents are found early.
    stage_options: list[tuple[tuple[tuple[int, ...], int, tuple[tuple[int, int], ...]], ...]] = []
    for tp_size, _, _, _ in view:
        options = []
        for combination in itertools.combinations_with_replacement(nodes, tp_size):
            mixture = Counter(combination)
            if any(mixture[node] > available[node] for node in mixture):
                continue
            support = sorted(mixture)
            tp_term = _support_straddle(support, racks) * (tp_size - 1)
            options.append(
                (
                    tuple(mixture[node] for node in nodes),
                    tp_term,
                    tuple((node, mixture[node]) for node in support),
                )
            )
        options.sort(key=lambda option: (option[1], tuple(-count for count in option[0])))
        assert options, "stage tp_size exceeds the total surviving-rank supply"
        stage_options.append(tuple(options))

    remaining = dict(available)
    leaders: list[int] = [-1] * len(view)
    optimal: list[tuple[tuple[int, ...], int]] = []
    pattern_stack: list[tuple[tuple[int, ...], int]] = []
    best: tuple[int, int, int] | None = None

    def visit(index: int, tp_sum: int, pp_sum: int, bytes_sum: int) -> None:
        nonlocal best
        if index == len(view):
            total = (tp_sum, pp_sum, bytes_sum)
            if best is None or total < best:
                best = total
                optimal.clear()
            optimal.append(tuple(pattern_stack))
            return
        _, stage_class, previous, _ = view[index]
        for counts, tp_term, support in stage_options[index]:
            if any(remaining[node] < count for node, count in support):
                continue
            bytes_delta = sum(shortfall_delta(node, stage_class, count) for node, count in support)
            for leader in (node for node, _ in support):
                pp_term = (
                    _node_pair_class(leader, leaders[previous], racks)
                    if previous is not None
                    else 0
                )
                tp_next, pp_next = tp_sum + tp_term, pp_sum + pp_term
                bytes_next = bytes_sum + bytes_delta
                if best is not None:
                    prefix = best[:2]
                    if (tp_next, pp_next) > prefix:
                        continue
                    if (tp_next, pp_next) == prefix and bytes_next > best[2]:
                        continue
                for node, count in support:
                    remaining[node] -= count
                    demand[node][stage_class] += count
                leaders[index] = leader
                pattern_stack.append((counts, leader))
                visit(index + 1, tp_next, pp_next, bytes_next)
                pattern_stack.pop()
                for node, count in support:
                    remaining[node] += count
                    demand[node][stage_class] -= count

    visit(0, 0, 0, 0)
    assert optimal, "mixture search found no feasible pattern"
    return tuple(optimal)


def _assign_ranks(
    view: tuple[tuple[int, OwnerClass, int | None, int | None], ...],
    pattern: tuple[tuple[tuple[int, ...], int], ...],
    supply_view: tuple[tuple[int, tuple[tuple[OwnerClass, int], ...]], ...],
    surviving: tuple[int, ...],
    topology: PhysicalTopology,
    source_owner: dict[int, OwnerClass],
) -> tuple[int, ...]:
    """Reify one node pattern into the lexicographically smallest optimal tuple.

    Ranks are bucketed by ``(node, owner class)`` into ascending deques, so
    each slot reads only the head of every legal bucket instead of rescanning
    the whole surviving set. A bucket is legal when its node still has an open
    slot, the leader constraint holds (slot 0 must name the pattern's leader
    node), and the residual closed-form check passes: a mismatched
    ``(slot class c, rank class c')`` pair keeps the per-node migration optimum
    achievable exactly when the slot's class was already doomed to mismatch
    (``demand > supply``) and the rank's class was already in surplus
    (``supply > demand``). Only the selected rank leaves its bucket; illegal
    bucket heads stay put. The caller reifies every jointly optimal pattern
    and keeps the smallest tuple, so the returned placement is the global
    lexicographic optimum. ``supply_view`` is the canonical supply tuple from
    ``canonical_supply_view``; this reification consumes its own mutable copy.
    """

    nodes = tuple(node for node, _ in supply_view)
    remaining_slots = [dict(zip(nodes, counts)) for counts, _ in pattern]
    demand = {node: Counter() for node in nodes}
    for (counts, _), row in zip(pattern, view):
        for node, count in zip(nodes, counts):
            demand[node][row[1]] += count
    # Counter keeps the missing-key-reads-as-zero semantics the residual
    # closed-form check below relies on for classes with no local supply.
    supply = {node: Counter(dict(classes)) for node, classes in supply_view}

    buckets: dict[tuple[int, OwnerClass], deque] = defaultdict(deque)
    for rank in surviving:
        buckets[(topology.node_of(rank), source_owner[rank])].append(rank)

    placement: list[int] = []
    for stage, (tp_size, stage_class, _, _) in enumerate(view):
        leader_node = pattern[stage][1]
        for slot in range(tp_size):
            chosen: tuple[int, tuple[int, OwnerClass]] | None = None
            for (node, owner_class), bucket in buckets.items():
                if not bucket:
                    continue
                if remaining_slots[stage][node] <= 0:
                    continue
                if slot == 0 and node != leader_node:
                    continue
                if owner_class != stage_class and not (
                    demand[node][stage_class] > supply[node][stage_class]
                    and supply[node][owner_class] > demand[node][owner_class]
                ):
                    continue
                if chosen is None or bucket[0] < chosen[0]:
                    chosen = (bucket[0], (node, owner_class))
            assert chosen is not None, "P2 deadlocked: P1 supply constraint was violated"
            rank, (node, owner_class) = chosen
            buckets[(node, owner_class)].popleft()
            remaining_slots[stage][node] -= 1
            demand[node][stage_class] -= 1
            supply[node][owner_class] -= 1
            placement.append(rank)
    return tuple(placement)


def clear_compile_caches() -> None:
    """Drop the ``_optimal_patterns`` memo populated by one compile.

    The memo key is the skeleton's structural ``stage_view`` plus the
    canonical per-node class supply and rack partition — rank-label
    independent — so the cache is unbounded: every distinct
    ``(stage_view, supply, racks)`` key a compile touches stays resident for
    the process lifetime and recompiles keep adding to it. It is pure
    memoization, so clearing is semantically neutral, and the compile's
    ``finally`` calls this exactly once at the end — never between
    materialization rounds, whose placement reuse is the amortization.
    Idempotent and harmless on ranks that never populated it.
    """

    _optimal_patterns.cache_clear()


__all__ = [
    "PlacementContext",
    "RealizedPlacement",
    "clear_compile_caches",
    "place",
    "prepare_placement_context",
    "realize_candidate",
]
