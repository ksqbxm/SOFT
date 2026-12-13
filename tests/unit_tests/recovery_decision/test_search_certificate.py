"""Admissibility, deterministic interruption and placement-level coverage."""

import math

import pytest
from megatron.core.recovery_decision.search import SearchConfig
from megatron.core.recovery_decision.templates import cost_repartitions
from recovery_decision_test_utils import layout_from_spec
from test_search import WORLDS, make_search


@pytest.mark.parametrize("layers,source_spec,failed", WORLDS)
def test_bound_dominates_full_scoring_and_zero_gap_matches_oracle(layers, source_spec, failed):
    search = make_search(layout_from_spec(source_spec), failed, layers)
    specs = list(search.enumerate_all_layouts())
    # Do not assume a physically certified FLOP floor for fitted service times.
    search.qmodel.t_residual_s = -1e-5
    search.qmodel.grad_bytes_per_s = 25.6e9
    expected = 0
    for spec in specs:
        priced = search.evaluate(spec)
        if priced:
            expected = max(expected, priced.j)
            assert search._objective_upper(spec) >= priced.j
            assert search._objective_upper(spec, oracle=True) >= priced.j
    result = search.search(SearchConfig(budget_ms=math.inf), universe=specs)
    cert = result.certificate(search.hazard.h(0))
    assert result.best.j == pytest.approx(expected)
    assert cert["proven_optimal"] and cert["optimality_gap"] == 0
    assert cert["Q_star"] >= cert["U"]
    assert result.evaluated + result.skipped_by_pruning == result.generated
    bounds = [c["upper_j"] for c in result.candidates]
    assert bounds == sorted(bounds, reverse=True)


def test_limit_does_not_certify_an_incumbent_or_invent_a_gap():
    layers, spec, failed = WORLDS[0]
    search = make_search(layout_from_spec(spec), failed, layers)
    stream = list(search.enumerate_all_layouts())
    horizon = search.hazard.h(0)
    full = search.search(SearchConfig(budget_ms=math.inf), universe=stream)
    first = search.search(SearchConfig(budget_ms=math.inf, max_evaluations=0), universe=stream)
    assert not first.best and first.truncated and first.evaluated == 0
    assert first.certificate(horizon)["optimality_gap"] is None
    # The deadline may interrupt immediately after the first legal incumbent.
    early = search.search(SearchConfig(budget_ms=0), universe=stream)
    assert early.stop_reason == "deadline"
    limited = search.search(SearchConfig(budget_ms=math.inf, max_evaluations=early.evaluated), universe=stream)
    proof = limited.certificate(horizon)
    assert proof["stop_reason"] == "evaluation_limit"
    assert limited.truncated and not proof["proven_optimal"]
    assert proof["U"] == pytest.approx(limited.remaining_upper_j / horizon)
    assert proof["Q_star"] == pytest.approx(limited.best.j / horizon)
    assert proof["optimality_gap"] == pytest.approx(max(0, (proof["U"] - proof["Q_star"]) / proof["Q_star"]))
    assert proof["optimality_gap"] >= full.best.j / limited.best.j - 1 - 1e-12


def test_repartition_does_not_discard_equal_width_placements_or_cut_at_eight():
    source = layout_from_spec([
        (rid, 16, [(16 * i, 16 * (i + 1), 8, list(range(base, base + 8)))
                   for i, base in enumerate(range(rid * 32, (rid + 1) * 32, 8))])
        for rid in range(2)
    ])
    specs = list(cost_repartitions(
        source, frozenset({34}), (1, 2, 4, 8), 8,
        lambda n, t, first, last: (n + first + last) / t, lambda: False,
    ))
    assert len(set(specs)) > 8
    partial = [rep[1][2] for rep in specs if [s[2] for s in rep[1][2]] == [4, 8, 8, 8]]
    assert len({tuple(s[3] for s in stages) for stages in partial}) == 2
