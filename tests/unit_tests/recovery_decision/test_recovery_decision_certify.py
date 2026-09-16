# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Per-record argmax certification tests (strict SC2).

Pins the certified-argmax contract of ``search.Certifier``: the certified
argmax equals the exhaustive (drained / oracle) argmax of the same record,
equality at the absent bound materializes (strict check — a tied absent
candidate could win by name), certification is monotone under later
inserts, RETIRE is present in every feasible record, the
duplicate-structural-key tripwire fires, and the representative prefix
equals the exhaustive collection.
"""

import pytest

from megatron.core.recovery_decision.coverage import process_source_layer
from megatron.core.recovery_decision.fault_cycle import FaultModel
from recovery_decision_test_shims import DeltaQStore
from megatron.core.recovery_decision.perf_models import ModelByteBudget
from megatron.core.recovery_decision.portfolio import score_candidates, structural_key
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.search import Certifier
from megatron.core.recovery_decision.shape_space import shapes
from megatron.core.recovery_decision.skeleton_library import (
    reconfigure_skeleton,
    retire_skeleton,
)
from recovery_decision_oracle import oracle_compile_coverage_graph
from recovery_decision_test_utils import (
    layout_three_replicas,
    layout_two_replicas_tp2_small,
    single_node_topology,
)

_PROFILE = PrimitiveProfile.synthetic_default((1, 2))
_BUDGET = ModelByteBudget(1024, num_layers=2)
_FAULT_MODEL = FaultModel(1.0, 3600.0)


def _source_build(layout, *, cardinality=1, depth=1, model_dims=None, num_representatives=3):
    return process_source_layer(
        source_layout=layout,
        topology=single_node_topology(layout.num_active_ranks),
        profile=_PROFILE,
        budget=_BUDGET,
        cardinality=cardinality,
        depth=depth,
        model_dims=model_dims,
        num_representatives=num_representatives,
    )


def _certifier(build, layout, *, model_dims=None):
    return Certifier(
        build,
        topology=single_node_topology(layout.num_active_ranks),
        profile=_PROFILE,
        budget=_BUDGET,
        measurement=DeltaQStore(),
        fault_model=_FAULT_MODEL,
        model_dims=model_dims,
        num_ranks=layout.num_active_ranks,
    )


def test_certified_argmax_survives_draining_the_space():
    # The safety valve: materializing every remaining shape of a record's
    # space cannot move the certified argmax — certification stopped only
    # when no absent candidate could reach the best, and the drained pool
    # is exactly the exhaustive one. The fan-out skip is bypassed (direct
    # inserts) so the drain actually lands audit entries.
    layout = layout_two_replicas_tp2_small()
    build = _source_build(layout, cardinality=1)
    certifier = _certifier(build, layout)
    for record in build.records:
        certified = certifier.certify(record)
        space = certifier.space_of(record)
        for shape in shapes(space.num_ranks, space.num_layers, space.cap):
            skeleton = reconfigure_skeleton(shape, space.total_microbatches)
            if structural_key(skeleton) not in record.entries:
                build.materialize(
                    record,
                    skeleton,
                    topology=certifier.topology,
                    profile=certifier.profile,
                    budget=certifier.budget,
                )
        certifier._score_pending(record)
        assert record.best is certified


def test_certified_argmax_equals_the_exhaustive_oracle_argmax():
    # Per record: the production certified argmax equals the oracle's
    # exhaustive full-pool argmax under the same (measurement, fault_model) —
    # the certification soundness pin, at the record level.
    for layout in (layout_two_replicas_tp2_small(), layout_three_replicas()):
        topology = single_node_topology(layout.num_active_ranks)
        build = _source_build(layout, cardinality=2)
        certifier = _certifier(build, layout)
        for record in build.records:
            certifier.certify(record)
        oracle = oracle_compile_coverage_graph(
            source_layout=layout,
            topology=topology,
            profile=_PROFILE,
            budget=_BUDGET,
            cardinality=2,
            depth=1,
            model_dims=None,
            num_representatives=3,
            measurement=DeltaQStore(),
            fault_model=_FAULT_MODEL,
        )
        by_identity = {(r.source, r.delta): r for r in oracle.realizations}
        assert len(by_identity) == len(build.records)
        for record in build.records:
            reference = by_identity[(record.source, record.delta)]
            assert record.best.skeleton.layout == reference.argmax.skeleton.layout
            assert record.best.utility == reference.argmax.utility
            assert record.best.skeleton.name == reference.argmax.skeleton.name


def test_certification_detects_a_weakened_record():
    # Remove the best materialized entry and demote ``best`` to the
    # runner-up: the absent-bound check must fire (materialize more).
    # Removing a non-load-bearing entry is rightly invisible.
    layout = layout_two_replicas_tp2_small()
    build = _source_build(layout, cardinality=1)
    certifier = _certifier(build, layout)
    for record in build.records:
        certifier.certify(record)
    record = next(record for record in build.records if len(record.entries) > 2)

    ranked = sorted(record.scored.values(), key=lambda item: (-item.utility, item.skeleton.name))
    best, runner_up = ranked[0], ranked[1]
    best_key = structural_key(best.skeleton)
    del record.entries[best_key]
    del record.scored[best_key]
    record.best = runner_up
    absent = certifier.strongest_absent(record)
    assert absent is not None and absent[1] >= runner_up.utility  # the check fires
    certifier.certify(record)  # re-certification repairs the weakened record
    # The repair contract is the VALUE, not the pop mechanism: the U*
    # constructor rides in certify and may carry the removed winner back
    # for free (0 pops) — the served best must be the space argmax again.
    assert structural_key(record.best.skeleton) == best_key
    assert record.best.utility >= runner_up.utility

    # A non-load-bearing removal is invisible: drop the WORST scored entry.
    weakest = ranked[-1]
    weak_key = structural_key(weakest.skeleton)
    del record.entries[weak_key]
    del record.scored[weak_key]
    absent = certifier.strongest_absent(record)
    if absent is None:
        pass  # the whole space was already materialized
    else:
        assert absent[1] < record.best.utility
    pops_before = certifier.stats["pops"]
    certifier.certify(record)
    assert certifier.stats["pops"] == pops_before


def _pin_walk_bound(monkeypatch, value: float) -> None:
    """Override every member bound the walk reads with ``value``.

    The tier-A bound is the kernel's (computed from the tables inside
    ``QuotientStream``), so the equality/zero-pop pins control it here, at
    the walk's consumption seam: the underlying stream is drained without a
    stop threshold and only its bound face is overridden. The stream's own
    order and bound arithmetic stay pinned by the quotient and golden
    suites.
    """

    from megatron.core.recovery_decision.search import SpaceSearch

    original = SpaceSearch.positions_from

    def pinned(self, start, *, stop_below=None):
        for position, shape, _bound in original(self, start):
            yield position, shape, value

    monkeypatch.setattr(SpaceSearch, "positions_from", pinned)


def test_absent_bound_equality_materializes_until_drained(monkeypatch):
    # The strict check: an absent bound EQUAL to the best materialized
    # utility must materialize, never certify — a tied absent candidate
    # could win the name tie-break. With every utility constant C and every
    # walk bound also C, the loop may only stop at exhaustion; the argmax is
    # then the name-min over the full pool.
    import megatron.core.recovery_decision.search as search_module

    monkeypatch.setattr(
        search_module,
        "utility",
        lambda static, *, measurement, fault_model: (7.0, 7.0, static.recovery_seconds),
    )
    _pin_walk_bound(monkeypatch, 7.0)
    # The tier-B skip compare must be pinned to the same constant: pinning
    # only the erl ratio would leave q_post_ub reading the real tables.
    monkeypatch.setattr(
        search_module, "absent_bound_ub", lambda shape, microbatches, tables, bytes_lb, fm: 7.0
    )
    layout = layout_two_replicas_tp2_small()
    build = _source_build(layout, cardinality=1)
    certifier = _certifier(build, layout)
    for record in build.records:
        certifier.certify(record)
        # Equality never certifies: every dims-ok shape of the space ended
        # up materialized (the record holds the exhaustive pool).
        assert certifier.strongest_absent(record) is None
        assert record.best.skeleton.name == min(
            entry.candidate.name for entry in record.entries.values()
        )


def test_bound_below_best_certifies_with_zero_pops(monkeypatch):
    # Companion mechanism pin (NOT a soundness claim): with the walk bound
    # pinned strictly below every utility — an INADMISSIBLE test-only bound
    # — the loop certifies on the initial entries without a single pop.
    # Admissibility itself is carried by the bounds suite
    # (test_recovery_decision_bounds.py), untouched.
    import megatron.core.recovery_decision.search as search_module

    _pin_walk_bound(monkeypatch, 0.0)
    # The tier-A stop alone yields zero pops here, but pin the tier-B skip
    # inert as well so the pin holds regardless of which bound fires first.
    monkeypatch.setattr(
        search_module, "absent_bound_ub", lambda shape, microbatches, tables, bytes_lb, fm: 0.0
    )
    layout = layout_two_replicas_tp2_small()
    build = _source_build(layout, cardinality=1)
    certifier = _certifier(build, layout)
    before = {id(record): dict(record.entries) for record in build.records}
    for record in build.records:
        certifier.certify(record)
    assert certifier.stats["pops"] == 0
    for record in build.records:
        # The walk materialized nothing (the tier-A stop); entries grew only
        # by the U* constructor's ride-along, which is never counted as pops.
        assert before[id(record)].items() <= record.entries.items()


def test_post_certification_inserts_never_flip_the_best():
    # Monotonicity under the shared pop stream: certifying sibling records
    # materializes new shapes into already-certified records of the same
    # space; those inserts are audit-only (never scored) and cannot flip
    # the certified best, which still equals the full re-score over the
    # record's now-larger entry set.
    layout = layout_two_replicas_tp2_small()
    build = _source_build(layout, cardinality=2)
    certifier = _certifier(build, layout)
    first = build.records[0]
    certified = certifier.certify(first)
    for record in build.records[1:]:
        certifier.certify(record)
    assert first.best is certified
    # The certified best still equals a fresh full-pool score over the
    # record's entries (which later insertions may have grown).
    rescored = score_candidates(
        ((entry.realized, entry.static) for entry in first.entries.values()),
        measurement=DeltaQStore(),
        fault_model=_FAULT_MODEL,
    )
    assert rescored[0].skeleton.layout == certified.skeleton.layout
    assert rescored[0].utility == certified.utility


def test_retire_is_present_in_every_feasible_record_and_duplicates_tripwire():
    layout = layout_three_replicas()
    build = _source_build(layout, cardinality=2, depth=2)
    assert build.records
    for record in build.records:
        retire = retire_skeleton(record.source, record.delta)
        if retire is None:
            continue  # every replica damaged: no retire exists
        assert sum(1 for key in record.entries if key[1]) == 1
        # Duplicate structural key tripwire (the INV-0 guard's cheap form).
        existing = record.entries[structural_key(retire)]
        with pytest.raises(RuntimeError, match="duplicate structural key"):
            build.insert_entry(record, retire, existing.realized, existing.static)


def test_representative_prefix_equals_exhaustive_collection():
    layout = layout_two_replicas_tp2_small()
    build = _source_build(layout, cardinality=2, num_representatives=5)
    oracle = oracle_compile_coverage_graph(
        source_layout=layout,
        topology=single_node_topology(4),
        profile=_PROFILE,
        budget=_BUDGET,
        cardinality=2,
        depth=1,
        model_dims=None,
        num_representatives=5,
        measurement=DeltaQStore(),
        fault_model=_FAULT_MODEL,
    )
    assert len(build.representatives) == 5
    assert repr(tuple(build.representatives)) == repr(oracle.representatives[:5])


def test_empty_record_corner_certifies_through_pops():
    # A feasible delta whose RETIRE is dims-excluded while the shape space
    # still has a dims-ok shape starts with an EMPTY record; certification
    # must materialize by popping, not crash on ``best is None``.
    from megatron.core.recovery_decision.coverage import _record_gate
    from megatron.core.recovery_decision.shape_space import allowed_tp_sizes

    layout = layout_two_replicas_tp2_small()
    # tp1-only model dims: tp2 structures (the retire layout among them)
    # fail the divisibility check while tp1 reconfigure shapes pass.
    model_dims = {"hidden_size": 8, "num_attention_heads": 1, "ffn_hidden_size": 16}
    allowed = allowed_tp_sizes(model_dims, layout.num_active_ranks)
    _, retire_ok, space_ok = _record_gate(layout, (0,), allowed=allowed, model_dims=model_dims)
    if not (not retire_ok and space_ok):
        pytest.skip("fixture does not reach the dims-excluded retire corner")
    build = _source_build(layout, cardinality=1, model_dims=model_dims)
    corner = [record for record in build.records if not any(key[1] for key in record.entries)]
    assert corner, "precondition: the dims-excluded retire leaves an empty record"
    certifier = _certifier(build, layout, model_dims=model_dims)
    for record in corner:
        best = certifier.certify(record)
        assert best is not None
        assert best.skeleton.layout is not None
