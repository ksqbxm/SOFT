# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for the pure-combinatorial recovery shape space.

Section 1 pins the combinatorics of ``shape_space`` against an independent
in-test brute-force enumerator and closed-form counts. Sections 2-4 pin the
enumerator counts/order, landmark shape coverage, and the frozen
old-enumerator subset guarantee.
"""

from itertools import combinations, product
from math import comb

import pytest

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout
from megatron.core.recovery_decision.context import template_id_of_layout
from megatron.core.recovery_decision.shape_space import (
    MAX_STAGES,
    MAX_TP_SIZE,
    MIN_REPLICAS,
    ReplicaProfile,
    Shape,
    canonical_shape_string,
    materialize,
    replica_profiles,
    shapes,
)
from megatron.core.recovery_decision.skeleton_library import enumerate_skeletons, retire_skeleton
from recovery_decision_test_utils import (
    layout_imbalanced_pp2,
    layout_three_replicas,
    layout_two_imbalanced_pp2,
    layout_two_replicas_pp2_tp2,
)

# Exact counts under the pool spec (phase 2: dp >= 2, stage count <= 8,
# stage TP <= 8), cross-checked against two independent methods (closed-form
# sums over integer partitions, and a brute-force multiset enumerator). The
# dp = 1 blocks are gone from every grid; (10, 2, 10) additionally loses the
# tp = 10 single-stage profile to the TP cap.
_SHAPE_COUNTS = {
    (4, 2, 4): 9,
    (4, 4, 4): 25,
    (6, 2, 6): 42,
    (6, 4, 6): 275,
    (7, 2, 7): 79,
    (8, 4, 8): 2094,
    (5, 2, 5): 19,
    (10, 2, 10): 489,
    (4, 8, 4): 81,
    (5, 8, 5): 489,
    (5, 6, 5): 231,
    (4, 6, 4): 49,
    (7, 8, 7): 11613,
    (8, 8, 4): 48174,
    # Heaviest full-materialization pin; enumerating ~49k shapes takes ~1 s.
    (8, 8, 8): 48783,
}


def _split_point_compositions(total, parts):
    """Independent composition enumerator: choose ``parts - 1`` split points."""

    if parts == 1:
        yield (total,)
        return
    for splits in combinations(range(1, total), parts - 1):
        bounds = (0, *splits, total)
        yield tuple(bounds[index + 1] - bounds[index] for index in range(parts))


def _brute_force_shape_keys(num_ranks, num_layers, max_replicas):
    """Reference multiset enumeration, deliberately written differently.

    Applies the pool spec independently: dp >= MIN_REPLICAS, stage count
    <= MAX_STAGES, every stage TP size <= MAX_TP_SIZE (layer cuts unbounded).
    """

    def profiles_of(ranks):
        return [
            (sizes, cut)
            for pp in range(1, min(MAX_STAGES, ranks, num_layers) + 1)
            for sizes in _split_point_compositions(ranks, pp)
            if all(size <= MAX_TP_SIZE for size in sizes)
            for cut in _split_point_compositions(num_layers, pp)
        ]

    seen = set()
    for dp in range(MIN_REPLICAS, min(num_ranks, max_replicas) + 1):
        for rank_parts in _split_point_compositions(num_ranks, dp):
            for combo in product(*(profiles_of(ranks) for ranks in rank_parts)):
                seen.add(tuple(sorted((len(s), s, c) for s, c in combo)))
    return seen


def _shape_key(shape):
    return tuple(sorted(profile.canonical_key for profile in shape.profiles))


def test_shapes_match_independent_brute_force_on_small_grid():
    for num_ranks in range(0, 6):
        for num_layers in range(1, 5):
            for max_replicas in range(0, max(num_ranks, 1) + 1):
                produced = list(shapes(num_ranks, num_layers, max_replicas))
                keys = {_shape_key(shape) for shape in produced}
                assert len(keys) == len(produced), (num_ranks, num_layers, max_replicas)
                assert keys == _brute_force_shape_keys(num_ranks, num_layers, max_replicas), (
                    num_ranks,
                    num_layers,
                    max_replicas,
                )


def test_replica_profiles_count_matches_closed_form():
    # Cap-free zone (ranks <= MAX_TP_SIZE, layers <= MAX_STAGES): profiles(r, L)
    # == sum_{pp} C(r-1, pp-1) * C(L-1, pp-1), which Vandermonde collapses to
    # C(r+L-2, r-1). Assert both, independently of the production code.
    for ranks in range(1, MAX_TP_SIZE + 1):
        for num_layers in range(1, MAX_STAGES + 1):
            produced = list(replica_profiles(ranks, num_layers))
            vandermonde = comb(ranks + num_layers - 2, ranks - 1)
            closed_form = sum(
                comb(ranks - 1, pp - 1) * comb(num_layers - 1, pp - 1)
                for pp in range(1, min(MAX_STAGES, ranks, num_layers) + 1)
            )
            assert len(produced) == vandermonde == closed_form, (ranks, num_layers)
            assert len(set(produced)) == len(produced), (ranks, num_layers)
    assert len(list(replica_profiles(3, 4))) == 10
    assert len(list(replica_profiles(4, 4))) == 20
    # The TP cap binds past MAX_TP_SIZE: the single tp=9/10 stage drops out
    # of the pp = 1 block (counted independently by the split-point
    # enumerator with the same <= MAX_TP_SIZE part filter).
    for ranks, num_layers, expected in ((9, 3, 44), (9, 9, 12868), (10, 2, 7)):
        produced = list(replica_profiles(ranks, num_layers))
        bounded = sum(
            sum(
                1
                for sizes in _split_point_compositions(ranks, pp)
                if all(size <= MAX_TP_SIZE for size in sizes)
            )
            * comb(num_layers - 1, pp - 1)
            for pp in range(1, min(MAX_STAGES, ranks, num_layers) + 1)
        )
        assert len(produced) == expected == bounded, (ranks, num_layers)


def test_shape_counts_match_verified_totals():
    for (num_ranks, num_layers, max_replicas), expected in _SHAPE_COUNTS.items():
        assert sum(1 for _ in shapes(num_ranks, num_layers, max_replicas)) == expected, (
            num_ranks,
            num_layers,
            max_replicas,
        )


def test_shape_invariants_and_canonical_order():
    for shape in shapes(6, 4, 6):
        assert shape.num_ranks == 6
        assert shape.num_layers == 4
        for profile in shape.profiles:
            assert sum(profile.sizes) == profile.num_ranks
            assert sum(profile.cut) == 4
            assert all(size >= 1 for size in profile.sizes)
            assert all(count >= 1 for count in profile.cut)
        rank_counts = [profile.num_ranks for profile in shape.profiles]
        assert rank_counts == sorted(rank_counts, reverse=True)
        for left, right in zip(shape.profiles, shape.profiles[1:]):
            if left.num_ranks == right.num_ranks:
                assert left.canonical_key <= right.canonical_key
    replica_counts = [len(list(shape.profiles)) for shape in shapes(6, 4, 6)]
    assert replica_counts == sorted(replica_counts)


def test_replica_profiles_generation_order_is_canonical_order():
    for ranks, num_layers in ((3, 4), (4, 4), (5, 8), (7, 2)):
        keys = [profile.canonical_key for profile in replica_profiles(ranks, num_layers)]
        assert keys == sorted(keys)


def test_shapes_are_deterministic_pure_and_lazy():
    assert [s.profiles for s in shapes(6, 4, 6)] == [s.profiles for s in shapes(6, 4, 6)]
    stream = shapes(8, 8, 8)
    assert next(stream) == Shape(
        (ReplicaProfile((7,), (8,)), ReplicaProfile((1,), (8,)))
    )


def test_golden_canonical_sequence_small_case():
    # Pool spec: the four dp = 1 shapes of the old pin are gone with the
    # MIN_REPLICAS floor; the sequence starts at the first dp = 2 shape.
    golden = [
        (((3,), (2,)), ((1,), (2,))),
        (((1, 2), (1, 1)), ((1,), (2,))),
        (((2, 1), (1, 1)), ((1,), (2,))),
        (((2,), (2,)), ((2,), (2,))),
        (((2,), (2,)), ((1, 1), (1, 1))),
        (((1, 1), (1, 1)), ((1, 1), (1, 1))),
        (((2,), (2,)), ((1,), (2,)), ((1,), (2,))),
        (((1, 1), (1, 1)), ((1,), (2,)), ((1,), (2,))),
        (((1,), (2,)), ((1,), (2,)), ((1,), (2,)), ((1,), (2,))),
    ]
    produced = [
        tuple((profile.sizes, profile.cut) for profile in shape.profiles)
        for shape in shapes(4, 2, 4)
    ]
    assert produced == [tuple(entry) for entry in golden]


def test_materialize_binds_placeholders_and_conserves_microbatches():
    for num_ranks, num_layers, max_replicas, total_microbatches in (
        (4, 4, 4, 7),
        (5, 2, 5, 12),
        (4, 2, 4, 4),
    ):
        names = set()
        for shape in shapes(num_ranks, num_layers, max_replicas):
            layout = materialize(shape, total_microbatches)
            assert layout.active_ranks == tuple(range(num_ranks))
            assert layout.num_layers == num_layers
            assert layout.total_num_microbatches == total_microbatches
            assert all(replica.num_microbatches >= 1 for replica in layout.replicas)
            name = canonical_shape_string(shape)
            assert name not in names
            names.add(name)


def test_canonical_shape_string_encodes_sizes_and_cut():
    shape = Shape((ReplicaProfile((2, 2), (1, 1)), ReplicaProfile((1, 2), (1, 1))))
    assert canonical_shape_string(shape) == "2,2|1,1;1,2|1,1"
    # The string renders profiles in the order given; canonicalization is the
    # generator's contract (pinned by the materialize name-uniqueness test).
    flipped = Shape((ReplicaProfile((1, 2), (1, 1)), ReplicaProfile((2, 2), (1, 1))))
    assert canonical_shape_string(flipped) == "1,2|1,1;2,2|1,1"


def test_degenerate_inputs():
    assert list(shapes(0, 4, 4)) == []
    assert list(shapes(5, 0, 4)) == []
    assert list(shapes(5, 4, 0)) == []
    # Pool spec: a lone rank has no dp >= 2 partition — the space is empty
    # (the record gate falls back to RETIRE).
    assert list(shapes(1, 5, 1)) == []
    assert len(list(shapes(2, 1, 2))) == 1
    with pytest.raises(ValueError):
        materialize(Shape((ReplicaProfile((2,), (2,)), ReplicaProfile((2,), (2,)))), 1)


# ---------------------------------------------------------------------------
# Section 2: enumerate_skeletons pins
# ---------------------------------------------------------------------------


def _single_replica_layout() -> NonuniformParallelLayout:
    return NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": 0,
                    "num_microbatches": 4,
                    "stages": [{"layers": [0, 2], "tp_size": 1, "ranks": [0]}],
                }
            ],
        }
    )


def test_enumerate_skeletons_counts_and_names():
    layout = layout_two_replicas_pp2_tp2()
    skeletons = enumerate_skeletons(layout, [0])
    reconfigure = [s for s in skeletons if not s.is_retire]
    retires = [s for s in skeletons if s.is_retire]
    assert len(reconfigure) == 79  # shapes(7, 2, 7) under the dp>=2 pool
    assert [s.retired_replica_ids for s in retires] == [(0,)]
    assert retires[0].name == "retire:0"
    assert len({s.name for s in reconfigure}) == 79
    assert [s.name for s in reconfigure] == [
        "reconfigure:" + canonical_shape_string(shape) for shape in shapes(7, 2, 7)
    ]
    # All-damaged fault: no replica left to retire into.
    assert len(enumerate_skeletons(layout, [0, 3])) == 42
    assert not any(s.is_retire for s in enumerate_skeletons(layout, [0, 3]))
    assert len(enumerate_skeletons(layout_three_replicas(), [0])) == 20


def test_enumerate_skeletons_orders_reconfigures_then_retire():
    layout = layout_two_replicas_pp2_tp2()
    skeletons = enumerate_skeletons(layout, [0])
    assert all(not skeleton.is_retire for skeleton in skeletons[:-1])
    assert skeletons[-1].is_retire
    assert not any(s.is_retire for s in enumerate_skeletons(layout, [0], allow_retire=False))


def test_enumerate_skeletons_empty_when_nothing_survives():
    assert enumerate_skeletons(_single_replica_layout(), [0]) == ()


def test_retire_skeleton_matches_retire_replica():
    from megatron.core.recovery_decision.layout_transforms import retire_replica

    layout = layout_two_replicas_pp2_tp2()
    retire = retire_skeleton(layout, frozenset({0}))
    assert retire is not None
    assert retire.layout == retire_replica(layout, (0,))
    assert retire_skeleton(layout, frozenset({0, 2, 3, 4, 5, 6, 7})) is None


def test_engine_offers_pure_shape_space_candidates():
    # Purity pin: the served decision's skeleton must be one a fresh
    # enumeration reproduces (the pure shape space plus RETIRE — nothing
    # outside the candidate library can ever be served).
    from types import SimpleNamespace

    from megatron.core.recovery_decision.compiler import compile_recovery_portfolio
    from megatron.core.recovery_decision.portfolio import structural_key
    from recovery_decision_test_utils import compiler_args

    source = layout_three_replicas()
    engine = compile_recovery_portfolio(
        args=compiler_args(6),
        runtime=SimpleNamespace(topology=source.build_topology(untied_embeddings=False)),
        source_layout=source,
    )
    failed = [0]
    fresh_keys = {structural_key(skeleton) for skeleton in enumerate_skeletons(source, failed)}
    offered = structural_key(engine.evaluate(source, failed).skeleton)
    assert offered in fresh_keys
    identity = (source, frozenset(failed))
    assert structural_key(engine.decisions[identity].skeleton) == offered


# ---------------------------------------------------------------------------
# Section 3: landmark no-omission coverage
# ---------------------------------------------------------------------------


def _profiles(*pairs):
    return tuple(ReplicaProfile(sizes=sizes, cut=cut) for sizes, cut in pairs)


def _assert_landmark_present(source, fault, expected_profiles):
    expected = materialize(Shape(_profiles(*expected_profiles)), source.total_num_microbatches)
    enumerated = {
        template_id_of_layout(skeleton.layout)
        for skeleton in enumerate_skeletons(source, fault)
        if not skeleton.is_retire
    }
    assert template_id_of_layout(expected) in enumerated, (fault, expected_profiles)


def test_landmark_shapes_present_single_fault():
    layout = layout_two_replicas_pp2_tp2()
    # Inherited repair of the damaged replica alongside the verbatim donor.
    _assert_landmark_present(layout, [0], [((2, 2), (1, 1)), ((1, 2), (1, 1))])
    # dp'-dividing repool, uniform dp'=7, and heterogeneous parts (4, 2, 1).
    _assert_landmark_present(layout, [0], [((3,), (2,)), ((2,), (2,)), ((1, 1), (1, 1))])
    _assert_landmark_present(layout, [0], [((1,), (2,))] * 7)
    _assert_landmark_present(layout, [0], [((2, 2), (1, 1)), ((2,), (2,)), ((1,), (2,))])


def test_landmark_shapes_present_all_damaged_fault():
    layout = layout_two_replicas_pp2_tp2()
    # Same-dp shapes exist with no healthy donor — the inverted pin for the
    # deleted has_healthy_donor gate.
    _assert_landmark_present(layout, [0, 3], [((1, 2), (1, 1)), ((1, 2), (1, 1))])
    _assert_landmark_present(layout, [0, 3], [((2,), (2,))] * 3)
    _assert_landmark_present(layout, [0, 3], [((1,), (2,))] * 6)
    _assert_landmark_present(layout, [0, 3], [((2, 2), (1, 1)), ((1,), (2,)), ((1,), (2,))])


def test_landmark_shapes_present_layer_recuts():
    # 6+2 -> 4+4 style: inherited cut and the water-fill balanced cut both exist.
    layout = layout_two_imbalanced_pp2()
    _assert_landmark_present(layout, [1], [((2, 2), (6, 2)), ((1, 2), (2, 6))])
    _assert_landmark_present(layout, [1], [((2, 2), (4, 4)), ((1, 2), (3, 5))])


def _pp_layout() -> NonuniformParallelLayout:
    return NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": 0,
                    "num_microbatches": 4,
                    "stages": [
                        {"layers": [0, 2], "tp_size": 1, "ranks": [0]},
                        {"layers": [2, 4], "tp_size": 1, "ranks": [1]},
                        {"layers": [4, 8], "tp_size": 1, "ranks": [2]},
                    ],
                },
                {
                    "replica_id": 1,
                    "num_microbatches": 4,
                    "stages": [
                        {"layers": [0, 4], "tp_size": 1, "ranks": [3]},
                        {"layers": [4, 8], "tp_size": 1, "ranks": [4]},
                    ],
                },
            ],
        }
    )


def test_landmark_shapes_present_pp_shrink_and_repool():
    # PP-shrink inherited repairs (faults 0/1 kill one stage of replica 0) and
    # the fault-2 variant that merges the last stage into its neighbor.
    _assert_landmark_present(_pp_layout(), [0], [((1, 1), (4, 4)), ((1, 1), (4, 4))])
    _assert_landmark_present(_pp_layout(), [1], [((1, 1), (4, 4)), ((1, 1), (4, 4))])
    _assert_landmark_present(_pp_layout(), [2], [((1, 1), (4, 4)), ((1, 1), (2, 6))])
    # Uniform repools: two TP2 single-stage replicas, or four TP1 replicas.
    _assert_landmark_present(_pp_layout(), [0], [((2,), (8,)), ((2,), (8,))])
    _assert_landmark_present(_pp_layout(), [0], [((1,), (8,))] * 4)


# ---------------------------------------------------------------------------
# Section 4: frozen old-enumerator subset guarantee
# ---------------------------------------------------------------------------

# Structural projections (layer intervals + TP sizes, replica-order insensitive,
# microbatch-insensitive) of the pre-rewrite op-based enumerator, frozen before
# its deletion. The shape space must contain every one of them.
_OLD_SNAPSHOT = {
    "two_pp2:(0,)": {
        "reconfigure": [
            (((0, 1, 1), (1, 2, 2)), ((0, 1, 2), (1, 2, 2))),
            (((0, 1, 2), (1, 2, 1)), ((0, 1, 2), (1, 2, 2))),
            (((0, 1, 2), (1, 2, 2)), ((0, 2, 3),)),
            (
                ((0, 2, 1),),
                ((0, 2, 1),),
                ((0, 2, 1),),
                ((0, 2, 1),),
                ((0, 2, 1),),
                ((0, 2, 1),),
                ((0, 2, 1),),
            ),
            (((0, 2, 7),),),
        ],
        "retire": (((0, 1, 2), (1, 2, 2)),),
    },
    "two_pp2:(0, 3)": {
        "reconfigure": [
            (((0, 1, 1), (1, 2, 1)), ((0, 1, 1), (1, 2, 1)), ((0, 1, 1), (1, 2, 1))),
            (((0, 1, 3), (1, 2, 3)),),
            (((0, 2, 1),), ((0, 2, 1),), ((0, 2, 1),), ((0, 2, 1),), ((0, 2, 1),), ((0, 2, 1),)),
            (((0, 2, 2),), ((0, 2, 2),), ((0, 2, 2),)),
            (((0, 2, 6),),),
        ],
        "retire": None,
    },
    "two_pp2:(4,)": {
        "reconfigure": [
            (((0, 1, 1), (1, 2, 2)), ((0, 1, 2), (1, 2, 2))),
            (((0, 1, 2), (1, 2, 1)), ((0, 1, 2), (1, 2, 2))),
            (((0, 1, 2), (1, 2, 2)), ((0, 2, 3),)),
            (
                ((0, 2, 1),),
                ((0, 2, 1),),
                ((0, 2, 1),),
                ((0, 2, 1),),
                ((0, 2, 1),),
                ((0, 2, 1),),
                ((0, 2, 1),),
            ),
            (((0, 2, 7),),),
        ],
        "retire": (((0, 1, 2), (1, 2, 2)),),
    },
    "three_replicas:(0,)": {
        "reconfigure": [
            (((0, 2, 1),), ((0, 2, 1),), ((0, 2, 1),), ((0, 2, 1),), ((0, 2, 1),)),
            (((0, 2, 1),), ((0, 2, 2),), ((0, 2, 2),)),
            (((0, 2, 5),),),
        ],
        "retire": (((0, 2, 2),), ((0, 2, 2),)),
    },
    "three_replicas:(0, 2)": {
        "reconfigure": [
            (((0, 1, 1), (1, 2, 1)), ((0, 1, 1), (1, 2, 1))),
            (((0, 1, 2), (1, 2, 2)),),
            (((0, 2, 1),), ((0, 2, 1),), ((0, 2, 1),), ((0, 2, 1),)),
            (((0, 2, 1),), ((0, 2, 1),), ((0, 2, 2),)),
            (((0, 2, 2),), ((0, 2, 2),)),
            (((0, 2, 4),),),
        ],
        "retire": (((0, 2, 2),),),
    },
    "imbalanced_pp2:(1,)": {
        "reconfigure": [
            (((0, 2, 1), (2, 4, 1), (4, 6, 1), (6, 7, 1), (7, 8, 1)),),
            (((0, 3, 1), (3, 6, 1), (6, 8, 1)), ((0, 8, 2),)),
            (((0, 3, 1), (3, 8, 2)), ((0, 8, 2),)),
            (((0, 6, 1), (6, 8, 2)), ((0, 8, 2),)),
            (((0, 6, 2), (6, 8, 1)), ((0, 8, 2),)),
            (((0, 8, 1),), ((0, 8, 1),), ((0, 8, 1),), ((0, 8, 1),), ((0, 8, 1),)),
            (((0, 8, 2),), ((0, 8, 3),)),
            (((0, 8, 5),),),
        ],
        "retire": (((0, 8, 2),),),
    },
    "two_imbalanced_pp2:(1,)": {
        "reconfigure": [
            (((0, 2, 1), (2, 3, 1), (3, 4, 1), (4, 5, 1), (5, 6, 1), (6, 7, 1), (7, 8, 1)),),
            (((0, 2, 2), (2, 8, 2)), ((0, 3, 1), (3, 6, 1), (6, 8, 1))),
            (((0, 2, 2), (2, 8, 2)), ((0, 3, 1), (3, 8, 2))),
            (((0, 2, 2), (2, 8, 2)), ((0, 6, 1), (6, 8, 2))),
            (((0, 2, 2), (2, 8, 2)), ((0, 6, 2), (6, 8, 1))),
            (((0, 2, 2), (2, 8, 2)), ((0, 8, 3),)),
            (((0, 3, 1), (3, 6, 1), (6, 8, 1)), ((0, 4, 2), (4, 8, 2))),
            (((0, 3, 1), (3, 8, 2)), ((0, 4, 2), (4, 8, 2))),
            (((0, 4, 2), (4, 8, 2)), ((0, 6, 1), (6, 8, 2))),
            (((0, 4, 2), (4, 8, 2)), ((0, 6, 2), (6, 8, 1))),
            (((0, 4, 2), (4, 8, 2)), ((0, 8, 3),)),
            (
                ((0, 8, 1),),
                ((0, 8, 1),),
                ((0, 8, 1),),
                ((0, 8, 1),),
                ((0, 8, 1),),
                ((0, 8, 1),),
                ((0, 8, 1),),
            ),
            (((0, 8, 7),),),
        ],
        "retire": (((0, 2, 2), (2, 8, 2)),),
    },
    "two_imbalanced_pp2:(1, 4)": {
        "reconfigure": [
            (((0, 2, 1), (2, 4, 1), (4, 5, 1), (5, 6, 1), (6, 7, 1), (7, 8, 1)),),
            (((0, 3, 2), (3, 6, 2), (6, 8, 2)),),
            (((0, 4, 1), (4, 8, 1)), ((0, 4, 1), (4, 8, 1)), ((0, 4, 1), (4, 8, 1))),
            (((0, 4, 3), (4, 8, 3)),),
            (((0, 8, 1),), ((0, 8, 1),), ((0, 8, 1),), ((0, 8, 1),), ((0, 8, 1),), ((0, 8, 1),)),
            (((0, 8, 2),), ((0, 8, 2),), ((0, 8, 2),)),
            (((0, 8, 6),),),
        ],
        "retire": None,
    },
    "pp_layout:(0,)": {
        "reconfigure": [
            (((0, 2, 1), (2, 4, 1), (4, 6, 1), (6, 8, 1)),),
            (((0, 4, 1), (4, 8, 1)), ((0, 4, 1), (4, 8, 1))),
            (((0, 4, 1), (4, 8, 1)), ((0, 8, 2),)),
            (((0, 4, 2), (4, 8, 2)),),
            (((0, 8, 1),), ((0, 8, 1),), ((0, 8, 1),), ((0, 8, 1),)),
            (((0, 8, 4),),),
        ],
        "retire": (((0, 4, 1), (4, 8, 1)),),
    },
    "pp_layout:(1,)": {
        "reconfigure": [
            (((0, 2, 1), (2, 4, 1), (4, 6, 1), (6, 8, 1)),),
            (((0, 4, 1), (4, 8, 1)), ((0, 4, 1), (4, 8, 1))),
            (((0, 4, 1), (4, 8, 1)), ((0, 8, 2),)),
            (((0, 4, 2), (4, 8, 2)),),
            (((0, 8, 1),), ((0, 8, 1),), ((0, 8, 1),), ((0, 8, 1),)),
            (((0, 8, 4),),),
        ],
        "retire": (((0, 4, 1), (4, 8, 1)),),
    },
    "pp_layout:(2,)": {
        "reconfigure": [
            (((0, 2, 1), (2, 4, 1), (4, 6, 1), (6, 8, 1)),),
            (((0, 2, 1), (2, 8, 1)), ((0, 4, 1), (4, 8, 1))),
            (((0, 4, 1), (4, 8, 1)), ((0, 4, 1), (4, 8, 1))),
            (((0, 4, 1), (4, 8, 1)), ((0, 8, 2),)),
            (((0, 4, 2), (4, 8, 2)),),
            (((0, 8, 1),), ((0, 8, 1),), ((0, 8, 1),), ((0, 8, 1),)),
            (((0, 8, 4),),),
        ],
        "retire": (((0, 4, 1), (4, 8, 1)),),
    },
}


def _snapshot_layouts():
    return {
        "two_pp2": layout_two_replicas_pp2_tp2(),
        "three_replicas": layout_three_replicas(),
        "imbalanced_pp2": layout_imbalanced_pp2(),
        "two_imbalanced_pp2": layout_two_imbalanced_pp2(),
        "pp_layout": _pp_layout(),
    }


def _shape_projection(layout):
    return tuple(
        sorted(
            tuple((stage.layer_start, stage.layer_end, stage.tp_size) for stage in replica.stages)
            for replica in layout.replicas
        )
    )


def test_old_enumeration_subset_of_shape_space():
    # Pool spec (phase 2): the old snapshot's dp = 1 reconfigures are now
    # ILLEGAL pool members (every other old projection stays — these
    # fixtures never hit the TP or stage caps). The test pins the split:
    # pool-legal old projections present, pool-illegal ones absent.
    for name, layout in _snapshot_layouts().items():
        for key, entry in _OLD_SNAPSHOT.items():
            fixture, _, fault_text = key.partition(":")
            if fixture != name:
                continue
            fault = [int(token) for token in fault_text.strip("()").split(",") if token]
            skeletons = enumerate_skeletons(layout, fault)
            projections = {_shape_projection(s.layout) for s in skeletons if not s.is_retire}
            for old_projection in entry["reconfigure"]:
                pool_legal = (
                    len(old_projection) >= MIN_REPLICAS
                    and all(len(replica) <= MAX_STAGES for replica in old_projection)
                    and all(stage[2] <= MAX_TP_SIZE for replica in old_projection for stage in replica)
                )
                if pool_legal:
                    assert old_projection in projections, (key, old_projection)
                else:
                    assert old_projection not in projections, (key, old_projection)
            retires = [s for s in skeletons if s.is_retire]
            if entry["retire"] is None:
                assert not retires, key
            else:
                assert _shape_projection(retires[0].layout) == entry["retire"], key
