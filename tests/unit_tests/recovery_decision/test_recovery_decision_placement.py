# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import itertools
import random
from fractions import Fraction

import pytest

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout, rank_ownership_index
from megatron.core.recovery_decision.context import template_id_of_layout
from megatron.core.recovery_decision.perf_models import ModelByteBudget
from megatron.core.recovery_decision.physical_topology import LinkClass, PhysicalTopology
from megatron.core.recovery_decision.placement import (
    _optimal_patterns,
    place,
    prepare_placement_context,
)
from megatron.core.recovery_decision.shape_space import ReplicaProfile, Shape, materialize, shapes
from megatron.core.recovery_decision.skeleton_library import (
    enumerate_skeletons,
    realize_skeleton,
    reconfigure_skeleton,
    retire_skeleton,
)
from recovery_decision_test_utils import (
    layout_three_replicas,
    layout_two_replicas_pp2_tp2,
    layout_two_replicas_tp2_small,
    single_node_topology,
)


def _two_node_topology():
    return PhysicalTopology(
        2,
        3,
        {rank: rank // 3 for rank in range(6)},
        {rank: rank % 3 for rank in range(6)},
        {0: 0, 1: 0},
    )


def _place(source, skeleton, surviving, topology):
    return place(prepare_placement_context(source, surviving, topology), skeleton)


def test_enumerate_skeletons_includes_retire_option():
    skeletons = enumerate_skeletons(layout_three_replicas(), [0])
    assert any(skeleton.is_retire for skeleton in skeletons)
    assert any(not skeleton.is_retire for skeleton in skeletons)


def test_enumerate_skeletons_covers_all_tp_factorizations():
    layout = layout_two_replicas_pp2_tp2()
    skeletons = enumerate_skeletons(layout, [0])
    sizes = {
        tuple(stage.tp_size for stage in skeleton.layout.get_replica(0).stages)
        for skeleton in skeletons
        if not skeleton.is_retire
    }
    assert {(1, 2), (2, 1)} <= sizes  # all TP factorizations are still covered
    assert (3,) in sizes  # PP re-split: the damaged replica can collapse to one TP3 stage


def _two_tp3_replicas():
    """A structurally different (N=6, L=2, M=12) source than three TP2 replicas."""

    return NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": replica_id,
                    "num_microbatches": 6,
                    "stages": [
                        {
                            "layers": [0, 2],
                            "tp_size": 3,
                            "ranks": [3 * replica_id + offset for offset in range(3)],
                        }
                    ],
                }
                for replica_id in range(2)
            ],
        }
    )


def test_enumerate_skeletons_core_shared_across_failure_sets():
    # The reconfigure core is a pure function of (survivors, layers, microbatches):
    # failure sets with the same surviving count hit one memoized tuple and share
    # the same immutable skeleton objects.
    layout = layout_three_replicas()
    left_core = [s for s in enumerate_skeletons(layout, [0]) if not s.is_retire]
    right_core = [s for s in enumerate_skeletons(layout, [1]) if not s.is_retire]
    assert left_core == right_core
    assert all(a is b for a, b in zip(left_core, right_core))


def test_enumerate_skeletons_core_shared_across_structurally_different_sources():
    # three TP2 replicas and two TP3 replicas are different structures, but the
    # (N, L, M) core key (5, 2, 12) after one fault is identical.
    left_core = [s for s in enumerate_skeletons(layout_three_replicas(), [0]) if not s.is_retire]
    right_core = [s for s in enumerate_skeletons(_two_tp3_replicas(), [0]) if not s.is_retire]
    assert left_core
    assert all(a is b for a, b in zip(left_core, right_core))


def test_reconfigure_skeleton_cache_pins_shape_and_raw_microbatches():
    reconfigure_skeleton.cache_clear()
    shape = next(shapes(3, 2, 4))
    wide = reconfigure_skeleton(shape, 4)
    again = reconfigure_skeleton(shape, 4)
    narrow = reconfigure_skeleton(shape, 2)
    assert wide is again
    assert wide != narrow  # the raw microbatch total (not the replica cap) is part of the key
    info = reconfigure_skeleton.cache_info()
    assert info.hits == 1
    assert info.misses == 2


def test_enumerate_skeletons_allow_retire_false_omits_retire():
    skeletons = enumerate_skeletons(layout_three_replicas(), [0], allow_retire=False)
    assert skeletons
    assert not any(s.is_retire for s in skeletons)


def _skeleton_with_shape(source, fault, expected_profiles):
    """Select the enumerated skeleton whose structure matches the given profiles."""

    expected = template_id_of_layout(
        materialize(
            Shape(tuple(ReplicaProfile(sizes, cut) for sizes, cut in expected_profiles)),
            source.total_num_microbatches,
        )
    )
    for skeleton in enumerate_skeletons(source, fault):
        if not skeleton.is_retire and template_id_of_layout(skeleton.layout) == expected:
            return skeleton
    raise AssertionError(f"landmark shape absent: {expected_profiles}")


def test_all_damaged_fault_offers_same_dp_and_dp_changing_shapes():
    layout = layout_two_replicas_pp2_tp2()
    skeletons = enumerate_skeletons(layout, [0, 3])
    # Fault [0, 3] damages both replicas (no healthy donor) yet keeps every shard
    # recoverable; the full shape space offers both same-dp repairs and repools.
    reconfigure = [s for s in skeletons if not s.is_retire]
    assert reconfigure
    assert any(skeleton.layout.dp_size == layout.dp_size for skeleton in reconfigure)
    assert any(skeleton.layout.dp_size != layout.dp_size for skeleton in reconfigure)


# The inherited-repair landmark of three TP2 replicas losing one rank: TP2, TP2, TP1.
_INHERITED_REPAIR = (((2,), (2,)), ((2,), (2,)), ((1,), (2,)))


def test_place_is_deterministic():
    source = layout_three_replicas()
    skeleton = _skeleton_with_shape(source, [0], _INHERITED_REPAIR)
    topology = _two_node_topology()
    survivors = (1, 2, 3, 4, 5)
    assert _place(source, skeleton, survivors, topology) == _place(
        source, skeleton, survivors, topology
    )


def test_place_prefers_intra_node_tp():
    source = layout_three_replicas()
    skeleton = _skeleton_with_shape(source, [0], _INHERITED_REPAIR)
    topology = _two_node_topology()
    placement = _place(source, skeleton, (1, 2, 3, 4, 5), topology)
    target = realize_skeleton(skeleton, placement)
    assert all(
        topology.link_class_for_group(stage.tp_ranks) is LinkClass.INTRA_NODE
        for replica in target.replicas
        for stage in replica.stages
    )


# ---------------------------------------------------------------------------
# Brute-force reference for the lexicographic objective. Migration bytes are
# exact ``Fraction`` weights (order-free), so ties are true ties — float byte
# sums are not associativity-stable across different stage orders.
# ---------------------------------------------------------------------------


def _objective(source, skeleton, candidate, topology, budget):
    target = realize_skeleton(skeleton, candidate)
    tp_comm = 0
    pp_comm = 0
    for replica in target.replicas:
        for stage in replica.stages:
            tp_comm += int(topology.link_class_for_group(stage.tp_ranks)) * max(
                0, stage.tp_size - 1
            )
        for left, right in zip(replica.stages, replica.stages[1:]):
            pp_comm += int(topology.link_class(left.leader_rank, right.leader_rank))
    source_index = rank_ownership_index(source)
    target_index = rank_ownership_index(target)
    moved = Fraction(0)
    for replica in target.replicas:
        for stage in replica.stages:
            shard = (
                Fraction(budget.total_bytes, budget.num_layers)
                * (stage.layer_end - stage.layer_start)
                / stage.tp_size
            )
            for rank in stage.tp_ranks:
                if source_index.get(rank) != target_index[rank]:
                    moved += shard
    return tp_comm, pp_comm, moved


def _brute_force(source, skeleton, surviving, topology, budget):
    return min(
        itertools.permutations(surviving, skeleton.layout.num_active_ranks),
        key=lambda candidate: (
            _objective(source, skeleton, candidate, topology, budget),
            candidate,
        ),
    )


def _surviving_of(source, fault):
    return tuple(rank for rank in source.active_ranks if rank not in fault)


def test_place_validation_rejects_duplicate_survivors():
    source = layout_three_replicas()
    with pytest.raises(ValueError, match="duplicates"):
        prepare_placement_context(source, (1, 1, 2, 3, 4), single_node_topology(6))


def test_place_validation_rejects_unknown_survivors():
    source = layout_three_replicas()
    with pytest.raises(ValueError, match="absent from source layout"):
        prepare_placement_context(source, (1, 2, 3, 4, 9), single_node_topology(6))


def test_place_validation_rejects_short_surviving():
    source = layout_three_replicas()
    small = _skeleton_with_shape(source, [0], _INHERITED_REPAIR)
    context = prepare_placement_context(source, (1, 2, 3), single_node_topology(6))
    with pytest.raises(ValueError, match="not enough surviving ranks"):
        place(context, small)


def test_prepare_context_hoists_source_invariants(monkeypatch):
    # prepare_placement_context() derives the source ownership index and
    # validates the topology exactly once per (source, surviving) pair.
    import megatron.core.recovery_decision.placement as placement_module

    source = layout_three_replicas()
    topology = single_node_topology(6)
    counts = {"ownership": 0, "validate": 0}
    real_ownership = placement_module.rank_ownership_index
    real_validate = PhysicalTopology.validate_against_layout

    def counting_ownership(layout):
        counts["ownership"] += 1
        return real_ownership(layout)

    def counting_validate(self, layout):
        counts["validate"] += 1
        real_validate(self, layout)

    monkeypatch.setattr(placement_module, "rank_ownership_index", counting_ownership)
    monkeypatch.setattr(PhysicalTopology, "validate_against_layout", counting_validate)
    prepare_placement_context(source, (1, 2, 3, 4, 5), topology)
    assert counts == {"ownership": 1, "validate": 1}


def test_place_matches_brute_force_single_node_all_skeletons():
    budget = ModelByteBudget(1024, num_layers=2)
    cases = [
        (layout_three_replicas(), (0,)),
        (layout_three_replicas(), (0, 3)),
        (layout_two_replicas_tp2_small(), (0, 2)),
    ]
    for source, fault in cases:
        topology = single_node_topology(source.num_active_ranks)
        surviving = _surviving_of(source, fault)
        for skeleton in enumerate_skeletons(source, list(fault)):
            if skeleton.is_retire:
                continue  # RETIRE realizes at the identity binding, not the search
            assert _place(source, skeleton, surviving, topology) == _brute_force(
                source, skeleton, surviving, topology, budget
            ), skeleton.name


def test_place_matches_brute_force_single_node_randomized():
    for seed in range(12):
        rng = random.Random(seed)
        if rng.random() < 0.5:
            source = layout_three_replicas()
            fault_size = 1
        else:
            source = layout_two_replicas_pp2_tp2()
            fault_size = 2
        fault = sorted(rng.sample(list(source.active_ranks), fault_size))
        surviving = _surviving_of(source, fault)
        skeleton = rng.choice(enumerate_skeletons(source, fault))
        topology = single_node_topology(source.num_active_ranks)
        budget = ModelByteBudget(rng.choice([512, 1024, 4096]), num_layers=2)
        assert _place(source, skeleton, surviving, topology) == _brute_force(
            source, skeleton, surviving, topology, budget
        ), (seed, skeleton.name)


def test_place_matches_brute_force_two_node_small():
    # The joint mixture search is exact: every skeleton — single- or
    # multi-stage — returns the exhaustive argmin including the
    # lexicographic tie-break, on single- and multi-node domains alike.
    budget = ModelByteBudget(1024, num_layers=2)
    source = layout_three_replicas()
    topology = _two_node_topology()
    for fault in ([0], [0, 3]):
        surviving = _surviving_of(source, fault)
        for skeleton in enumerate_skeletons(source, fault):
            if skeleton.is_retire:
                continue  # RETIRE realizes at the identity binding, not the search
            assert _place(source, skeleton, surviving, topology) == _brute_force(
                source, skeleton, surviving, topology, budget
            ), skeleton.name


def _three_node_topology():
    # Two same-rack nodes plus one cross-rack node, two GPUs each.
    return PhysicalTopology(
        3,
        2,
        {rank: rank // 2 for rank in range(6)},
        {rank: rank % 2 for rank in range(6)},
        {0: 0, 1: 0, 2: 1},
    )


def test_place_matches_brute_force_three_node():
    # Regression for the greedy predecessor's worst failure: on three nodes a
    # locally optimal per-stage mixture stranded the class-matched supply and
    # inflated migration bytes up to 8x at identical communication cost, and
    # the PP component could lag by more than one hop. The joint search must
    # match the exhaustive argmin exactly.
    budget = ModelByteBudget(1024, num_layers=8)
    source = NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": 0,
                    "num_microbatches": 4,
                    "stages": [
                        {"layers": [0, 2], "tp_size": 2, "ranks": [0, 1]},
                        {"layers": [2, 8], "tp_size": 2, "ranks": [2, 3]},
                    ],
                },
                {
                    "replica_id": 1,
                    "num_microbatches": 4,
                    "stages": [{"layers": [0, 8], "tp_size": 2, "ranks": [4, 5]}],
                },
            ],
        }
    )
    topology = _three_node_topology()
    for fault in ([0], [0, 4]):
        surviving = _surviving_of(source, fault)
        for skeleton in enumerate_skeletons(source, fault):
            if skeleton.is_retire:
                continue  # RETIRE realizes at the identity binding, not the search
            assert _place(source, skeleton, surviving, topology) == _brute_force(
                source, skeleton, surviving, topology, budget
            ), skeleton.name


def _two_by_four_topology():
    return PhysicalTopology(
        2,
        4,
        {rank: rank // 4 for rank in range(8)},
        {rank: rank % 4 for rank in range(8)},
        {0: 0, 1: 0},
    )


def test_place_two_node_greedy_is_valid_and_stable():
    source = layout_two_replicas_pp2_tp2()
    topology = _two_by_four_topology()
    for seed in range(30):
        rng = random.Random(1000 + seed)
        fault = sorted(rng.sample(list(source.active_ranks), rng.choice([1, 2])))
        surviving = _surviving_of(source, fault)
        skeletons = enumerate_skeletons(source, fault)
        skeleton = skeletons[rng.randrange(len(skeletons))]
        placement = _place(source, skeleton, surviving, topology)
        assert len(placement) == skeleton.layout.num_active_ranks
        assert len(set(placement)) == len(placement)
        assert set(placement) <= set(surviving)
        assert placement == _place(source, skeleton, surviving, topology)


def test_place_two_node_pins_known_bindings():
    budget = ModelByteBudget(1024, num_layers=2)
    source = layout_three_replicas()
    topology = _two_node_topology()
    surviving = _surviving_of(source, (0,))  # node0={1,2}, node1={3,4,5}, one class

    # Forced straddle: no node supplies 4 ranks, so the TP4 clique pays
    # CROSS_NODE*3 either way; the TP2 clique stays node-pure and the tie-break
    # concentrates the early replica on node 0 — the exhaustive argmin.
    straddle = next(
        skeleton
        for skeleton in enumerate_skeletons(source, [0])
        if skeleton.name == "reconfigure:4|2;1|2"
    )
    assert _place(source, straddle, surviving, topology) == (1, 2, 3, 4, 5)
    assert (1, 2, 3, 4, 5) == _brute_force(source, straddle, surviving, topology, budget)

    # Shape rep0=TP1+TP2, rep1=TP2. The joint optimum co-locates rep0's chain
    # on node 1 — (3, 4, 5, 1, 2), zero PP hops, one small-shard migration —
    # where the greedy predecessor froze rep0's TP2 stage on node 0 and paid
    # one CROSS_NODE hop it could not undo.
    myopia = next(
        skeleton
        for skeleton in enumerate_skeletons(source, [0])
        if skeleton.name == "reconfigure:1,2|1,1;2|2"
    )
    assert _place(source, myopia, surviving, topology) == (3, 4, 5, 1, 2)
    assert (3, 4, 5, 1, 2) == _brute_force(source, myopia, surviving, topology, budget)
    assert _objective(source, myopia, (3, 4, 5, 1, 2), topology, budget) == (
        0,
        0,
        Fraction(1024, 1),
    )


def test_place_tie_break_prefers_lexicographically_smallest():
    # Survivors of fault [0] all own the same class, so every optimal binding
    # ties on migration bytes and the lexicographically smallest tuple wins.
    source = layout_three_replicas()
    skeleton = _skeleton_with_shape(source, [0], _INHERITED_REPAIR)
    assert _place(source, skeleton, (1, 2, 3, 4, 5), single_node_topology(6)) == (1, 2, 3, 4, 5)


def _tie_world():
    """Classes (2 layers, tp2) and (1 layer, tp1) have byte weights total/3
    each: exact ties both in the scaled-integer and the Fraction form."""

    return NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": replica_id,
                    "num_microbatches": 2,
                    "stages": [
                        {
                            "layers": [0, 2],
                            "tp_size": 2,
                            "ranks": [3 * replica_id, 3 * replica_id + 1],
                        },
                        {"layers": [2, 3], "tp_size": 1, "ranks": [3 * replica_id + 2]},
                    ],
                }
                for replica_id in range(2)
            ],
        }
    )


def test_place_scaled_integer_ties_are_exact():
    # The placement face is pool-agnostic: the landmark tie structure is a
    # dp = 1 shape (one 3-rank replica, stages tp 2+1), outside the dp >= 2
    # pool enumeration — build it directly instead of selecting a skeleton.
    source = _tie_world()
    skeleton = reconfigure_skeleton(
        Shape((ReplicaProfile((2, 1), (2, 1)),)), source.total_num_microbatches
    )
    topology = single_node_topology(6)
    budget = ModelByteBudget(1024, num_layers=3)
    surviving = _surviving_of(source, (0, 2, 5))
    assert _place(source, skeleton, surviving, topology) == _brute_force(
        source, skeleton, surviving, topology, budget
    )


def test_optimal_patterns_memo_reuses_across_realizations():
    _optimal_patterns.cache_clear()
    source = layout_three_replicas()
    topology = single_node_topology(6)
    for fault in ([0], [1]):
        # Both faults leave the same per-node class supply and offer the same
        # skeleton structure, so the second call is a pure memo hit.
        skeleton = _skeleton_with_shape(source, fault, _INHERITED_REPAIR)
        _place(source, skeleton, _surviving_of(source, fault), topology)
    info = _optimal_patterns.cache_info()
    assert info.misses == 1
    assert info.hits == 1


def test_retire_placement_is_the_identity_binding():
    # The executor's RETIRE path performs NO state migration (no transfer
    # handle, no rebuild set), so a RETIRE target must keep every surviving
    # rank in its own slot: place() returns the retire layout's own
    # active_ranks verbatim. The topology-optimal rebinding this module
    # computes for RECONFIGURE can move a rank onto another replica's
    # same-class slot — an ownership change the system's own invariant
    # counts as a migration the executor would silently skip.
    source = layout_three_replicas()
    topology = single_node_topology(source.num_active_ranks)
    for failed in (frozenset({0}), frozenset({0, 3})):
        retire = retire_skeleton(source, failed)
        assert retire is not None
        surviving = tuple(rank for rank in source.active_ranks if rank not in failed)
        context = prepare_placement_context(source, surviving, topology)
        placement = place(context, retire)
        assert placement == tuple(retire.layout.active_ranks)
        # And the identity relabel reproduces the retire layout bit-for-bit,
        # so every surviving replica's ownership (chi) is zero by construction.
        realized = realize_skeleton(retire, placement)
        assert realized == retire.layout
