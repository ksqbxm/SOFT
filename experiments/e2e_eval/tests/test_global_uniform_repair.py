"""CPU checks for the finite uniform repair family and its live decision contract."""
import itertools
import math

import pytest

from experiments.e2e_eval import chain_planner as cp
from experiments.e2e_eval.config import MODELS, layout
from experiments.e2e_eval.planner_cpu.recovery_decision.online import observe
from experiments.e2e_eval.planner_cpu.recovery_decision.search import (
    RecoverySearch, SearchConfig)
from experiments.e2e_eval.planner_cpu.recovery_decision.templates import \
    global_uniform_repairs


def _source(world, pp, layers, gbs):
    dims = dict(MODELS["14b"], tp=4, pp=pp, layers=layers)
    return cp.NonuniformParallelLayout.from_dict(layout(dims, world, gbs=gbs))


def _service(n, tp, first, last):
    return (n + first + 1.5 * last) / tp


def test_global_grid_can_repack_two_broken_tp_groups_locally():
    source = _source(256, 8, 40, 1024)
    grid, repacked = set(), False
    for spec in global_uniform_repairs(source, {3, 7}, 8, 8, _service):
        pp = len(spec[0][2])
        grid.add((pp, len(spec)))
        assert len({tuple(stage[:3] for stage in row) for _, _, row in spec}) == 1
        ranks = set()
        for _, _, row in spec:
            for _, _, width, group in row:
                assert len(group) == width == 4 and not ranks.intersection(group)
                assert len({r // 8 for r in group}) == 1
                repacked |= group == (0, 1, 2, 4)
                ranks.update(group)
        assert ranks.isdisjoint({3, 7})
    assert repacked and grid == {(pp, dp) for pp in range(4, 17) for dp in range(1, 63 // pp + 1)}


def test_minimax_layer_cuts_against_all_compositions():
    source = _source(16, 2, 8, 256)

    def makespan(cuts):
        endpoints = (0,) + cuts + (8,)
        return max(_service(b-a, 4, a == 0, b == 8) for a, b in zip(endpoints, endpoints[1:]))

    for spec in global_uniform_repairs(source, {7}, 8, 2, _service):
        cuts = tuple(hi for _, hi, _, _ in spec[0][2][:-1])
        assert makespan(cuts) == min(map(makespan, itertools.combinations(range(1, 8), len(cuts))))


def _decide(source, victim, **options):
    args = cp.model_args("14b", 600)
    args.global_batch_size, args.num_layers = 256, 8
    args.initial_pp = 2
    args.global_uniform = args.allow_node0_idle = True
    schema = cp.parameter_schema(args)
    stack = cp.engine._cold_start_stack(args, survivors=len(source.active_ranks)-1)
    flags = dict(global_uniform=True, initial_pp=2, allow_node0_idle=True, budget_ms=math.inf,
                 recovery_limit_bytes=63 * 2**30)
    flags.update(options)
    result = cp.decide(
        source=source, failed_ranks={victim}, param_schema=schema, model_dims=stack.model_dims,
        gbs=args.global_batch_size, mbs=1, qmodel=stack.qmodel, rmodel=stack.rmodel,
        hazard=stack.hazard, legal_tps=stack.legal_tps, bw_lb=stack.bw_lb,
        hbm_bytes_per_gpu=30.6 * 2**30, stage_memory_bytes=cp.engine._memory_estimator(args, source, {}),
        config=SearchConfig(**flags))
    return result, args, schema


def test_directed_smoke_preserves_donors_and_prevents_reactivation(monkeypatch):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    source = _source(16, 2, 8, 256)
    result, args, schema = _decide(source, 7, force_uniform_pp=1)
    target = result.new_layout
    assert target.total_num_microbatches == 256
    assert target.active_ranks == (1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14, 15)
    assert {s.source_rank for s in result.migration_plan.segments} <= set(target.active_ranks)
    assert result.outcome.certificate(600)["proven_optimal"] is None
    event = dict(fault_index=1, force_uniform_pp=1, active_victims=[7], layout=target.to_dict())
    report = observe(source.to_dict(), event, args, schema, {}, 30.6*2**30, recovery_limit_bytes=63*2**30)
    assert report["online_match"] and report["proof_scope"] == "directed_smoke"
    second, _, _ = _decide(target, 10)
    assert set(second.new_layout.active_ranks) <= set(target.active_ranks) - {10}
    assert second.outcome.certificate(600)["proven_optimal"]
    with pytest.raises(RuntimeError, match="no feasible"):
        _decide(source, 7, force_uniform_pp=1, allow_node0_idle=False)
    blocked, _, _ = _decide(source, 7, force_uniform_pp=1, recovery_limit_bytes=2**30)
    assert not blocked.ok and blocked.outcome.recovery_filtered == 1


def test_global_upper_bound_matches_exhaustive_template_evaluation(monkeypatch):
    source = _source(16, 2, 8, 256)
    local, _, _ = _decide(source, 7, global_uniform=False)
    normal, _, _ = _decide(source, 7)
    assert normal.outcome.best.j >= local.outcome.best.j
    original = RecoverySearch._objective_upper
    evaluate = RecoverySearch.evaluate
    checked = []

    def full_check(self, spec):
        candidate = evaluate(self, spec)
        if candidate:
            assert original(self, spec) >= candidate.j
            checked.append(candidate.j)
        return candidate

    monkeypatch.setattr(RecoverySearch, "evaluate", full_check)
    monkeypatch.setattr(RecoverySearch, "_objective_upper", lambda *args, **kwargs: math.inf)
    full, _, _ = _decide(source, 7)
    assert checked and full.outcome.counts_by_class["global_uniform_repair"] > 0
    assert normal.outcome.best.j == full.outcome.best.j
    assert full.outcome.evaluated == full.outcome.generated
