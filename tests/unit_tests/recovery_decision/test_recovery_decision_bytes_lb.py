# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""B2: the transportation byte floor, the total beta resolver, and the tier-B
certify bound.

``bytes_lb`` is a pure shape-arithmetic lower bound on one (source, shape)
pair's migration bytes — the transportation mismatch floor times the minimum
per-rank target shard, exactly what ``estimate_migration_bytes`` charges from
below. ``beta_ub`` is the bound-side bandwidth resolver (max over covered
classes; drop-the-term on any missing class). ``absent_bound_ub`` composes
them into the per-record tier-B certify bound; under zero coverage it equals
the tier-A ``utility_ub`` bit-for-bit.
"""

import math
from collections import Counter
from itertools import permutations
from types import SimpleNamespace

import megatron.core.recovery_decision.search as search_module
from megatron.core.nonuniform_parallel_layout import rank_ownership_index
from megatron.core.recovery_decision.bounds import BoundsTables, beta_ub, bytes_lb, utility_ub
from megatron.core.recovery_decision.coverage import CoverageBuild, RecordBuild, process_source_layer
from megatron.core.recovery_decision.fault_cycle import FaultModel
from recovery_decision_test_shims import DeltaQStore
from megatron.core.recovery_decision.perf_models import ModelByteBudget, estimate_migration_bytes
from megatron.core.recovery_decision.physical_topology import LinkClass
from megatron.core.recovery_decision.placement import prepare_placement_context, realize_candidate
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.search import Certifier, absent_bound_ub
from megatron.core.recovery_decision.shape_space import materialize, shapes
from megatron.core.recovery_decision.skeleton_library import Skeleton
from megatron.core.recovery_decision.static_identity import source_class_counts, target_class_counts
from recovery_decision_test_utils import (
    layout_three_replicas,
    layout_two_replicas_tp2_small,
    single_node_topology,
)

_PROFILE = PrimitiveProfile.synthetic_default((1, 2))
_BUDGET = ModelByteBudget(4096, num_layers=4)
_FAULT_MODEL = FaultModel(1.0, 3600.0)


def _brute_force_moved_floor(source_counts: Counter, target_counts: Counter) -> int:
    """Minimum movers over all assignments of source ranks to target slots."""

    source_slots = [cls for cls, count in source_counts.items() for _ in range(count)]
    target_slots = [cls for cls, count in target_counts.items() for _ in range(count)]
    assert len(source_slots) == len(target_slots)
    return min(
        sum(1 for source_cls, target_cls in zip(order, target_slots) if source_cls != target_cls)
        for order in permutations(source_slots)
    )


def test_bytes_lb_matches_the_brute_force_transportation_floor():
    cases = [
        (Counter({(0, 2, 1): 2, (2, 4, 2): 2}), Counter({(0, 2, 1): 2, (2, 4, 2): 2})),
        (Counter({(0, 2, 1): 2, (2, 4, 2): 2}), Counter({(0, 4, 1): 4})),
        (Counter({(0, 4, 2): 4}), Counter({(0, 2, 1): 2, (2, 4, 1): 2})),
        (Counter({(0, 2, 1): 3}), Counter({(0, 1, 1): 2, (1, 2, 1): 1})),
    ]
    for source_counts, target_counts in cases:
        expected_movers = _brute_force_moved_floor(source_counts, target_counts)
        # A constant per-class shard price collapses the dual to the mover
        # count times the constant.
        assert bytes_lb(source_counts, target_counts, lambda _cls: 1.0) == expected_movers
        assert bytes_lb(source_counts, target_counts, lambda _cls: 2.5) == expected_movers * 2.5


def test_bytes_lb_dominates_estimate_migration_bytes_from_below():
    # H3-style admissibility: for every realization of every shape of the
    # space, the realized chi-charged migration bytes never dip below the
    # transportation floor times the minimum target shard. The floor counts
    # the SURVIVING ranks' source classes only — the failed ranks carry no
    # shards and charge nothing.
    source = layout_three_replicas()
    topology = single_node_topology(6)
    surviving = tuple(rank for rank in source.active_ranks if rank not in {0})
    context = prepare_placement_context(source, surviving, topology)
    source_counts = source_class_counts(context.source_owner, surviving)
    checked = 0
    for shape in shapes(len(surviving), source.num_layers, min(len(surviving), 6)):
        targets = target_class_counts(shape)

        def shard_bytes(owner_class):
            start, end, tp = owner_class
            return _BUDGET.total_bytes * (end - start) / _BUDGET.num_layers / tp

        floor = bytes_lb(source_counts, targets, shard_bytes)
        skeleton = Skeleton(layout=materialize(shape, source.total_num_microbatches))
        realized = realize_candidate(context, skeleton)
        actual = estimate_migration_bytes(realized.features.chi, realized.realized.layout, _BUDGET)
        assert floor <= actual, (shape, floor, actual)
        checked += 1
    assert checked > 0


def test_certifier_bytes_lb_counts_surviving_ranks_only():
    # The certifier's per-record floor must be the surviving-count floor, not
    # the full-layout count (the pre-fix bug): on a uniform ownership layout
    # the full count understates the floor to exactly 0 while every surviving
    # rank must move, so the brute-force minimum movers pin the tight value.
    source = layout_three_replicas()
    topology = single_node_topology(6)
    build = CoverageBuild()
    record = RecordBuild(source=source, delta=frozenset({0}), surviving=(1, 2, 3, 4, 5))
    certifier = Certifier(
        build,
        topology=topology,
        profile=_PROFILE,
        budget=_BUDGET,
        measurement=DeltaQStore(),
        fault_model=_FAULT_MODEL,
        model_dims=None,
        num_ranks=source.num_active_ranks,
    )
    owner = rank_ownership_index(source)
    checked = 0
    for shape in shapes(5, source.num_layers, min(5, source.total_num_microbatches)):
        targets = target_class_counts(shape)
        expected_movers = _brute_force_moved_floor(
            source_class_counts(owner, record.surviving), targets
        )

        def shard_bytes(owner_class):
            start, end, tp = owner_class
            return _BUDGET.total_bytes * (end - start) / _BUDGET.num_layers / tp

        value = certifier._bytes_lb(record, shape)
        # The dual's shortfall total is exactly the brute-force mover count
        # (surviving ranks only), priced per target class.
        shortfall_total = sum(
            deficit
            for deficit in (
                count - source_class_counts(owner, record.surviving).get(cls, 0)
                for cls, count in targets.items()
            )
            if deficit > 0
        )
        assert shortfall_total == expected_movers
        assert value == sum(
            deficit * shard_bytes(cls)
            for cls, count in targets.items()
            if (deficit := count - source_class_counts(owner, record.surviving).get(cls, 0)) > 0
        )
        assert value >= expected_movers * min(shard_bytes(cls) for cls in targets)
        checked += 1
    assert checked > 0


class _PartialBandwidthProfile:
    """Protocol-shaped profile whose bandwidth table misses CROSS_RACK."""

    compute_seconds_by_tp = {1: 1.0, 2: 0.5}
    collective_seconds_by_tp = {1: 0.0, 2: 0.1}
    p2p_seconds_by_link = {LinkClass.INTRA_NODE: 0.0, LinkClass.CROSS_NODE: 25e-6}
    gemm_floor_seconds_by_tp = {}
    stage_cell_seconds = {}
    communicator_seconds = 0.5
    restart_seconds = 1.0
    warmup_seconds = 0.5
    recovery_time_lb = 2.0

    def bw_for_link(self, link):
        table = {LinkClass.INTRA_NODE: 300.0e9, LinkClass.CROSS_NODE: 50.0e9}
        return table[LinkClass(link)]


def test_beta_ub_max_when_covered_drop_the_term_when_partial():
    assert beta_ub(_PROFILE) == max(
        _PROFILE.bw_for_link(link) for link in LinkClass
    )  # PrimitiveProfile covers every class: the max is admissible
    assert beta_ub(_PartialBandwidthProfile()) == math.inf  # missing class: drop the term


def test_zero_coverage_tier_b_equals_tier_a_bit_for_bit():
    tables = BoundsTables.build(
        profile=_PartialBandwidthProfile(),
        measurement=DeltaQStore(),
        fault_model=_FAULT_MODEL,
        num_ranks=4,
    )
    assert tables.beta_ub == math.inf
    checked = 0
    for shape in shapes(4, 4, 4):
        for bytes_value in (0.0, 1.0, 1e12):
            # x / inf == 0.0 exactly, so the r floor collapses to the
            # constants and the tier-B bound IS the tier-A bound.
            assert absent_bound_ub(shape, 4, tables, bytes_value, _FAULT_MODEL) == utility_ub(
                shape, 4, tables
            )
        checked += 1
    assert checked > 0


def test_tier_b_tightens_and_never_exceeds_tier_a():
    tables = BoundsTables.build(
        profile=_PROFILE, measurement=DeltaQStore(), fault_model=_FAULT_MODEL, num_ranks=4
    )
    for shape in shapes(4, 4, 4):
        tier_a = utility_ub(shape, 4, tables)
        tier_b = absent_bound_ub(shape, 4, tables, 1e9, _FAULT_MODEL)
        assert tier_b <= tier_a  # erl is decreasing in r: more bytes, tighter


def test_certified_argmax_stays_sound_and_pops_do_not_grow(monkeypatch):
    # End-to-end on real fixtures: the tier-B skip world certifies the same
    # argmax as the oracle, and its pop count never exceeds the tier-A-only
    # rule (skip iff the tier-A bound is below best — the per-candidate form
    # of the pre-B2 stopping rule). The budget is deliberately heavy: with
    # KiB-scale synthetic budgets the byte term is invisible against the
    # restart constants (tier-B == tier-A), so the filter only becomes
    # observable with real byte mass.
    heavy_budget = ModelByteBudget(int(1e15), num_layers=4)
    for layout in (layout_two_replicas_tp2_small(), layout_three_replicas()):
        topology = single_node_topology(layout.num_active_ranks)
        build = process_source_layer(
            source_layout=layout,
            topology=topology,
            profile=_PROFILE,
            budget=heavy_budget,
            cardinality=2,
            depth=1,
            model_dims=None,
            num_representatives=3,
        )
        certifier = Certifier(
            build,
            topology=topology,
            profile=_PROFILE,
            budget=heavy_budget,
            measurement=DeltaQStore(),
            fault_model=_FAULT_MODEL,
            model_dims=None,
            num_ranks=layout.num_active_ranks,
        )
        for record in build.records:
            certifier.certify(record)
        assert certifier.stats["skips"] > 0  # the tier-B filter actually fired
        assert certifier.stats["bytes_lb_calls"] > 0

        # Soundness: every certified best survives a full forced drain —
        # materialize EVERY position of the space directly (strongest_absent
        # would keep skipping the certified-below tail, which is the point).
        for record in build.records:
            certified = record.best
            space = certifier.space_of(record)
            for _position, shape, _bound in space.positions_from(0):
                certifier._materialize_into_space(record.space, shape)
            certifier._score_pending(record)
            assert record.best.utility == certified.utility
            assert record.best.skeleton.name == certified.skeleton.name

        # Pop dominance vs the tier-A-only rule on an identical fresh build.
        tier_a_build = process_source_layer(
            source_layout=layout,
            topology=topology,
            profile=_PROFILE,
            budget=heavy_budget,
            cardinality=2,
            depth=1,
            model_dims=None,
            num_representatives=3,
        )
        tier_a_certifier = Certifier(
            tier_a_build,
            topology=topology,
            profile=_PROFILE,
            budget=heavy_budget,
            measurement=DeltaQStore(),
            fault_model=_FAULT_MODEL,
            model_dims=None,
            num_ranks=layout.num_active_ranks,
        )
        monkeypatch.setattr(
            search_module,
            "absent_bound_ub",
            lambda shape, microbatches, tables, bytes_lb_value, fault_model: utility_ub(
                shape, microbatches, tables
            ),
        )
        try:
            for record in tier_a_build.records:
                tier_a_certifier.certify(record)
        finally:
            monkeypatch.undo()
        assert certifier.stats["pops"] <= tier_a_certifier.stats["pops"]
