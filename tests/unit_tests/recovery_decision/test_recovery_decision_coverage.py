# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Coverage-compile tests (argmax-chain BFS + certification).

Pins the certified-argmax semantics on BOTH implementations — the reference
oracle and the production coverage build (``process_source_layer`` +
``expand_chain`` with the SC2 certifier): ``migration_is_feasible`` gates
record creation and (from distance 1 on) expansion, data-lost deltas still
contribute distance-0 representatives with static features, and only each
record's certified-argmax landing layout is expanded.
"""

from types import SimpleNamespace

import pytest

from megatron.core.nonuniform_parallel_layout import migration_is_feasible
from megatron.core.recovery_decision.context import canonicalize
from megatron.core.recovery_decision.coverage import (
    CoverageBuild,
    enumerate_faults,
    expand_chain,
    process_source_layer,
)
from megatron.core.recovery_decision.fault_cycle import FaultModel
from recovery_decision_test_shims import DeltaQStore
from megatron.core.recovery_decision.perf_models import ModelByteBudget
from megatron.core.recovery_decision.placement import place, prepare_placement_context
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.search import Certifier
from megatron.core.recovery_decision.skeleton_library import realize_skeleton, retire_skeleton
from recovery_decision_oracle import oracle_compile_coverage_graph
from recovery_decision_test_utils import (
    layout_three_replicas,
    layout_two_replicas_tp2_small,
    single_node_topology,
)

_PROFILE = PrimitiveProfile.synthetic_default((1, 2))
_BUDGET = ModelByteBudget(1024, num_layers=2)
_FAULT_MODEL = FaultModel(1.0, 3600.0)

IMPLS = ["oracle", "production"]


def _compile(impl, layout, topology, **kwargs):
    options = dict(
        source_layout=layout,
        topology=topology,
        profile=_PROFILE,
        budget=_BUDGET,
        cardinality=2,
        depth=1,
        num_representatives=3,
        model_dims=None,
    )
    options.update(kwargs)
    if impl == "oracle":
        compiled = oracle_compile_coverage_graph(
            **options, measurement=DeltaQStore(), fault_model=_FAULT_MODEL
        )
        return SimpleNamespace(
            records=compiled.realizations,
            covered_keys=compiled.covered_keys,
            representatives=compiled.representatives,
        )
    build = process_source_layer(**options)
    certifier = Certifier(
        build,
        topology=topology,
        profile=_PROFILE,
        budget=_BUDGET,
        measurement=DeltaQStore(),
        fault_model=_FAULT_MODEL,
        model_dims=options["model_dims"],
        num_ranks=layout.num_active_ranks,
    )
    expand_chain(
        build,
        **{k: v for k, v in options.items() if k != "num_representatives"},
        certifier=certifier,
    )
    return SimpleNamespace(
        records=build.freeze(),
        covered_keys=frozenset(build.covered_keys),
        representatives=tuple(build.representatives),
    )


def test_coverage_places_exactly_once_per_recorded_static(monkeypatch):
    # three_replicas has no data-lost delta at cardinality <= 2, so at depth 1
    # every enumerated (layout, delta) keeps a record and the single-pass
    # invariant is exact: one place() call per recorded (candidate, static)
    # pair. place() is unavoidable per candidate — its output has one entry
    # per skeleton slot (RETIRE included), so realize_skeleton always takes
    # the positional-relabel branch and consumes it. A second scoring
    # consumer would push the count above the recorded total. (Pinned on the
    # exhaustive oracle; the production path is pinned by the compiler
    # place test and the bitexact suite.)
    import recovery_decision_oracle as oracle_module

    calls = {"place": 0}
    real_place = oracle_module.place

    def counting_place(*args, **kwargs):
        calls["place"] += 1
        return real_place(*args, **kwargs)

    monkeypatch.setattr(oracle_module, "place", counting_place)
    compiled = _compile(
        "oracle", layout_three_replicas(), single_node_topology(6), depth=1, num_representatives=3
    )
    total_statics = sum(len(record.entries) for record in compiled.records)
    assert calls["place"] == total_statics


def test_retire_realization_consumes_placement():
    # T1/B1: place() emits one rank per skeleton slot, so a RETIRE placement has
    # the retire layout's own rank count — even when more ranks survive — and
    # realize_skeleton takes the equal branch, relabeling positionally with
    # place()'s output. The placement is consumed for RETIRE exactly as for
    # RECONFIGURE; skipping place() for RETIRE would change the realized layout.
    layout = layout_three_replicas()
    topology = single_node_topology(6)
    retire = retire_skeleton(layout, frozenset({0}))
    surviving = tuple(rank for rank in layout.active_ranks if rank not in {0})
    assert retire is not None
    assert retire.layout.num_active_ranks < len(surviving)  # partial kill: superset survivors
    context = prepare_placement_context(layout, surviving, topology)
    placement = place(context, retire)
    assert len(placement) == retire.layout.num_active_ranks
    assert set(placement) <= set(surviving)
    realized = realize_skeleton(retire, placement)
    reordered = realize_skeleton(retire, tuple(reversed(placement)))
    assert realized != reordered  # the rank order is consumed positionally


@pytest.mark.parametrize("impl", IMPLS)
def test_representatives_are_capped_prefix_of_the_full_collection(impl):
    layout = layout_three_replicas()
    topology = single_node_topology(6)
    capped = _compile(impl, layout, topology, depth=1, num_representatives=3)
    full = _compile(impl, layout, topology, depth=1, num_representatives=10_000)
    assert len(capped.representatives) == 3
    assert capped.representatives == full.representatives[:3]


@pytest.mark.parametrize("impl", IMPLS)
def test_data_lost_realization_contributes_no_record(impl):
    # {0,2} on two_small kills the tp-rank-0 owner of every layer in both
    # replicas: physically unrecoverable, so it never keeps a record — even
    # though feasible sibling deltas (e.g. {0,1}) may map to the SAME
    # recovery key. The runtime engine aborts the data-lost fault with
    # COVERAGE_GAP because its feasibility check precedes the key lookup
    # (pinned by the integration suite).
    layout = layout_two_replicas_tp2_small()
    topology = single_node_topology(4)
    compiled = _compile(impl, layout, topology, cardinality=2, depth=1)
    bucketed = [record.delta for record in compiled.records]
    assert frozenset({0, 2}) not in bucketed
    assert all(migration_is_feasible(record.source, record.delta) for record in compiled.records)
    # The data-lost key itself IS covered — the feasible sibling delta (e.g.
    # {0,3}, same resource class and template) buckets under it.
    assert canonicalize(layout, [0, 2], topology).recovery_key in compiled.covered_keys


@pytest.mark.parametrize("impl", IMPLS)
def test_data_lost_delta_still_contributes_representatives_with_statics(impl):
    # R1(a): representatives are collected for data-lost deltas too — the
    # pre-refactor pipeline profiled and calibrated them.
    layout = layout_two_replicas_tp2_small()
    topology = single_node_topology(4)
    compiled = _compile(impl, layout, topology, cardinality=2, depth=1, num_representatives=10_000)
    # {0,2} is the only delta on two_small whose survivors are {1, 3}; its
    # realized representatives are the reconfigure skeletons over those ranks.
    data_lost = [
        rep for rep in compiled.representatives if set(rep.skeleton.layout.active_ranks) == {1, 3}
    ]
    assert data_lost
    assert all(rep.static is not None and rep.static.q_low > 0.0 for rep in data_lost)


@pytest.mark.parametrize("impl", IMPLS)
def test_data_lost_children_do_not_enter_realization_buckets_at_depth_two(impl):
    # R1(b): the engine aborts a data-lost fault (COVERAGE_GAP) before any
    # store lookup, so children of {0,2} — layouts over survivors {1, 3},
    # reachable from this source ONLY through that delta — are
    # runtime-unreachable and the compile does not expand them. (A {1, 3}
    # layout reached through a feasible delta of a distance-1 child would
    # still keep a record; on this fixture the data-lost delta is the only
    # distance-0 route to that survivor set.)
    layout = layout_two_replicas_tp2_small()
    topology = single_node_topology(4)
    compiled = _compile(impl, layout, topology, cardinality=2, depth=2, num_representatives=4)
    assert not [record for record in compiled.records if set(record.source.active_ranks) == {1, 3}]


def test_statics_memo_rejects_mixed_profiles_or_budgets():
    # The memo key omits (profile, budget) by design — the cached features are
    # a pure function of both — so identity is pinned at first use and a later
    # evaluation under different values fails instead of silently returning
    # statics computed with the wrong inputs.
    build = CoverageBuild()
    layout = layout_two_replicas_tp2_small()
    topology = single_node_topology(4)
    retire = retire_skeleton(layout, frozenset({0}))
    assert retire is not None
    surviving = tuple(rank for rank in layout.active_ranks if rank != 0)
    build.realize_and_static(
        layout, retire, surviving, topology=topology, profile=_PROFILE, budget=_BUDGET
    )
    with pytest.raises(ValueError, match="profiles or budgets"):
        build.realize_and_static(
            layout,
            retire,
            surviving,
            topology=topology,
            profile=PrimitiveProfile.synthetic_default((2, 3)),
            budget=_BUDGET,
        )
    with pytest.raises(ValueError, match="profiles or budgets"):
        build.realize_and_static(
            layout,
            retire,
            surviving,
            topology=topology,
            profile=_PROFILE,
            budget=ModelByteBudget(2048, num_layers=2),
        )


@pytest.mark.parametrize("impl", IMPLS)
def test_representative_quota_is_reread_inside_one_delta(impl):
    # The global quota is re-read live inside the candidate loop: with a
    # quota of 1 and a first delta carrying several candidates, exactly the
    # first candidate becomes a representative. A snapshot of the quota flag
    # taken when the helper is entered (still empty) would admit every
    # candidate of that delta — the single most fragile invariant of the
    # branch extraction.
    layout = layout_three_replicas()
    topology = single_node_topology(6)
    compiled = _compile(impl, layout, topology, cardinality=1, depth=2, num_representatives=1)
    assert len(compiled.representatives) == 1


@pytest.mark.parametrize("impl", IMPLS)
def test_chain_children_enqueue_in_discovery_order(impl):
    # The BFS discipline stays in expand_chain: the production record
    # discovery order (flat, source-major) must equal the chain oracle's at
    # depth 2 (the first depth that expands children), making any
    # frontier-order regression legible locally instead of only through the
    # bitexact harness.
    layout = layout_two_replicas_tp2_small()
    topology = single_node_topology(4)
    production = _compile("production", layout, topology, cardinality=2, depth=2)
    oracle = _compile("oracle", layout, topology, cardinality=2, depth=2)
    assert [(repr(record.source), repr(sorted(record.delta))) for record in production.records] == [
        (repr(record.source), repr(sorted(record.delta))) for record in oracle.records
    ]
    assert production.covered_keys == oracle.covered_keys


def test_depth_two_record_count_stays_within_the_chain_bound():
    # Tripwire against a full-frontier regression: the chain compiles at most
    # |D| distance-0 records (|D| = enumerated fault count) and at most |D|
    # deduped chain children, each contributing at most |D| records of its
    # own — |D| + |D|^2 in total. The exhaustive frontier exceeds this bound
    # by orders of magnitude on the same fixture.
    layout = layout_three_replicas()
    topology = single_node_topology(6)
    compiled = _compile("production", layout, topology, cardinality=2, depth=2)
    fault_count = sum(1 for _ in enumerate_faults(layout.active_ranks, cardinality=2))
    assert len(compiled.records) <= fault_count + fault_count**2
