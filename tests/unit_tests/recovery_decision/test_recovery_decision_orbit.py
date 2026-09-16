# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""H1: sharing-seam invariance harness for the compressed compile.

The production compile shares work across sigma-equivalent realizations
(same source template, same canonical per-node class supply, same canonical
rack classes). H1a pins the structural half: the canonical-keyed
``_optimal_patterns`` call returns one pattern set per sigma group, and
transposing it onto each member's real node ids reproduces exactly the
pattern set the real-keyed call returns — so ``place()``'s output is
unchanged while sigma-equivalent realizations hit one cache entry.

All topologies here are multi-node: single-node symmetry (one node, all
links INTRA) cannot expose rank-label-dependent divergences that only
cross-node/cross-rack member flips create.
"""

from __future__ import annotations

import collections
import itertools
import random

import pytest

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout, rank_ownership_index
from megatron.core.recovery_decision.context import template_id_of_layout
from megatron.core.recovery_decision.perf_models import ModelByteBudget
from megatron.core.recovery_decision.physical_topology import PhysicalTopology
from megatron.core.recovery_decision.placement import (
    _optimal_patterns,
    _transpose_patterns,
    canonical_supply_view,
    prepare_placement_context,
    realize_candidate,
)
from megatron.core.recovery_decision.portfolio import static_eval, structural_key
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.skeleton_library import (
    enumerate_skeletons,
    reconfigure_skeleton,
)
from megatron.core.recovery_decision.static_identity import placement_fingerprint
from recovery_decision_test_utils import single_node_topology


def _two_node_same_rack() -> PhysicalTopology:
    return PhysicalTopology(
        2, 3, {r: r // 3 for r in range(6)}, {r: r % 3 for r in range(6)}, {0: 0, 1: 0}
    )


def _two_by_four_cross_rack() -> PhysicalTopology:
    return PhysicalTopology(
        2, 4, {r: r // 4 for r in range(8)}, {r: r % 4 for r in range(8)}, {0: 0, 1: 1}
    )


def _three_node_cross_rack() -> PhysicalTopology:
    return PhysicalTopology(
        3, 2, {r: r // 2 for r in range(6)}, {r: r % 2 for r in range(6)}, {0: 0, 1: 0, 2: 1}
    )


TOPOLOGIES = (_two_node_same_rack(), _two_by_four_cross_rack(), _three_node_cross_rack())


def _random_source(rng: random.Random, num_ranks: int, num_layers: int) -> NonuniformParallelLayout:
    """Random heterogeneous layout: replicas cover all layers, ranks are dense."""

    replicas = []
    rank = 0
    while rank < num_ranks:
        available = num_ranks - rank
        num_stages = rng.randint(1, min(num_layers, available))
        cuts = sorted(rng.sample(range(1, num_layers), num_stages - 1))
        bounds = [0, *cuts, num_layers]
        while True:
            sizes = [rng.randint(1, 3) for _ in range(num_stages - 1)]
            last = available - sum(sizes)
            if last >= 1:
                break
        sizes.append(last)
        stages = []
        for tp, (low, high) in zip(sizes, zip(bounds, bounds[1:])):
            stages.append(
                {"layers": [low, high], "tp_size": tp, "ranks": list(range(rank, rank + tp))}
            )
            rank += tp
        replicas.append({"replica_id": len(replicas), "num_microbatches": 2, "stages": stages})
    return NonuniformParallelLayout.from_dict({"version": 2, "replicas": replicas})


def _sigma_groups(layout, topology, cardinality=2):
    """Group (surviving-set views) by sigma = (source template, canonical supply/racks)."""

    owner = rank_ownership_index(layout)
    groups = collections.defaultdict(list)
    for size in range(1, cardinality + 1):
        for fault in itertools.combinations(layout.active_ranks, size):
            surviving = tuple(r for r in layout.active_ranks if r not in fault)
            views = canonical_supply_view(surviving, owner, topology)
            sigma = (template_id_of_layout(layout), views.canonical_supply, views.canonical_racks)
            groups[sigma].append((fault, views))
    return groups


@pytest.mark.parametrize("topology_index", range(len(TOPOLOGIES)))
def test_h1a_canonical_pattern_set_invariant_across_sigma_groups(topology_index):
    """Same sigma => one canonical pattern set whose transposition equals every member's real-keyed set."""

    topology = TOPOLOGIES[topology_index]
    real_racks = tuple(topology.node_to_rack[node] for node in range(topology.num_nodes))
    rng = random.Random(20260828 + topology_index)
    compared = 0
    for _ in range(4):
        layout = _random_source(rng, len(topology.ranks), 4)
        groups = _sigma_groups(layout, topology)
        for sigma, members in groups.items():
            if len(members) < 2:
                continue
            skeletons = [
                skeleton
                for skeleton in enumerate_skeletons(layout, list(members[0][0]))
                if not skeleton.is_retire
            ]
            sample = skeletons if len(skeletons) <= 6 else rng.sample(skeletons, 6)
            for skeleton in sample:
                canonical = _optimal_patterns(skeleton.stage_view, sigma[1], sigma[2])
                for _, views in members:
                    real_keyed = _optimal_patterns(
                        skeleton.stage_view, views.real_supply, real_racks
                    )
                    transposed = _transpose_patterns(canonical, views)
                    assert set(transposed) == set(real_keyed)
                    compared += 1
    assert compared > 0


def test_h1a_sigma_groups_actually_form_on_multi_node_topologies():
    """The harness must exercise multi-member sigma groups (rank-label flips), not degenerate singletons."""

    total_multi_member = 0
    for topology in TOPOLOGIES:
        rng = random.Random(97 + len(topology.ranks))
        for _ in range(4):
            layout = _random_source(rng, len(topology.ranks), 4)
            total_multi_member += sum(
                1 for members in _sigma_groups(layout, topology).values() if len(members) >= 2
            )
    assert total_multi_member > 10


_PROFILE = PrimitiveProfile.synthetic_default((1, 2))
_BUDGET = ModelByteBudget(1024, num_layers=4)


def _fingerprint_groups(layout, topology, rng, cardinality=2):
    """Group independently-computed statics by (structural key, fingerprint)."""

    groups = collections.defaultdict(list)
    for size in range(1, cardinality + 1):
        for fault in itertools.combinations(layout.active_ranks, size):
            surviving = tuple(r for r in layout.active_ranks if r not in fault)
            context = prepare_placement_context(layout, surviving, topology)
            skeletons = [
                skeleton
                for skeleton in enumerate_skeletons(layout, list(fault))
                if not skeleton.is_retire
            ]
            sample = skeletons if len(skeletons) <= 6 else rng.sample(skeletons, 6)
            for skeleton in sample:
                realized_placement = realize_candidate(context, skeleton)
                fingerprint = placement_fingerprint(realized_placement.features)
                assert placement_fingerprint(realized_placement.features) == fingerprint
                groups[(structural_key(skeleton), fingerprint)].append(realized_placement)
    return groups


@pytest.mark.parametrize("topology_index", range(len(TOPOLOGIES)))
def test_h1b_same_key_and_fingerprint_gives_bit_equal_statics(topology_index):
    """One (structural key, fingerprint) => one StaticEval, bit-for-bit, per independent recompute."""

    topology = TOPOLOGIES[topology_index]
    rng = random.Random(31000 + topology_index)
    compared = 0
    for _ in range(4):
        layout = _random_source(rng, len(topology.ranks), 4)
        for members in _fingerprint_groups(layout, topology, rng).values():
            if len(members) < 2:
                continue
            first = static_eval(members[0], profile=_PROFILE, budget=_BUDGET)
            for realized_placement in members[1:]:
                other = static_eval(realized_placement, profile=_PROFILE, budget=_BUDGET)
                assert repr(other) == repr(first)
                compared += 1
    assert compared > 0


def test_h1d_fingerprint_needs_chi_to_distinguish_class_mismatch():
    """Negative control (T2): identical links and occupancy but different mismatch counts.

    Two sources realize the same candidate structure on the same node with the
    same link classes and occupancy histogram; one binds class-matched ranks
    (chi = 0), the other class-mismatched ranks (chi = 2). Without ``chi`` the
    fingerprint would collapse the two keys and wrongly share one StaticEval —
    the migration bytes, and therefore ``recovery_seconds``, differ.
    """

    matched = NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": 0,
                    "num_microbatches": 1,
                    "stages": [{"layers": [0, 4], "tp_size": 2, "ranks": [0, 1]}],
                }
            ],
        }
    )
    mismatched = NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": 0,
                    "num_microbatches": 1,
                    "stages": [
                        {"layers": [0, 2], "tp_size": 1, "ranks": [0]},
                        {"layers": [2, 4], "tp_size": 1, "ranks": [1]},
                    ],
                }
            ],
        }
    )
    # The fingerprint face is pool-agnostic: build the TP2-single-stage shape
    # DIRECTLY (a dp=1 structure, no longer first — no longer present at
    # all — in the dp>=2 pool enumeration).
    from megatron.core.recovery_decision.shape_space import ReplicaProfile, Shape

    candidate = reconfigure_skeleton(Shape((ReplicaProfile((2,), (4,)),)), 1)
    assert candidate.layout.num_active_ranks == 2
    topology = single_node_topology(2)
    statics = []
    fingerprints = []
    for source in (matched, mismatched):
        context = prepare_placement_context(source, (0, 1), topology)
        realized_placement = realize_candidate(context, candidate)
        fingerprints.append(placement_fingerprint(realized_placement.features))
        statics.append(static_eval(realized_placement, profile=_PROFILE, budget=_BUDGET))
    assert fingerprints[0][:3] == fingerprints[1][:3]  # links and occupancy alone collide
    assert fingerprints[0][3] != fingerprints[1][3]  # chi separates them
    assert repr(statics[0]) != repr(statics[1])
