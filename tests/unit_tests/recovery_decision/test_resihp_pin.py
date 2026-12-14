"""Regression coverage for the 32-card fixed geometry and normal recovery window."""
import json
from types import SimpleNamespace

import pytest
from megatron.core.nonuniform_parallel_recovery_policy import \
    unavailable_source_ranks
from megatron.core.recovery_decision.layout_gen import layout_from_spec
from megatron.core.recovery_decision.model_shape import \
    replica_stage_memory_estimator
from megatron.core.recovery_decision.templates import shrink_idle
from test_calibrated_costs import (DEFAULT_MTTI, fixture_decision,
                                   fixture_schema, fixture_stack)

from experiments.e2e_eval import pin_resihp as pin


def context():
    source = pin._source()
    stack, fixture = fixture_stack(DEFAULT_MTTI)
    shape = stack.workload.model_shape
    memory = replica_stage_memory_estimator(shape, 36, source=source)
    return source, stack, fixture, memory, fixture_schema(shape)


def test_proportional_idle_enters_search_before_hbm_filter():
    source, stack, _, memory, _ = context()
    old, = shrink_idle(source, {13}, stack.legal_tps, 8)
    assert [s[1] for s in old[0][2]] == [10, 20, 30, 36]
    spec = pin._template(source, "equal")
    assert spec[1] == old[1]
    assert [s[3] for s in spec[0][2]] == [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 14)]
    assert [s[1] for s in spec[0][2]] == [11, 21, 31, 36]
    target = layout_from_spec(spec)
    damaged = target.replicas[0]
    assert memory.for_replica_stage(damaged.stages[0], damaged) <= 36 * 2**30 * memory.hbm_budget_fraction
    production = fixture_decision()
    assert production.outcome.counts_by_class["proportional_shrink_idle"] == 1
    assert any(c["kind"] == "proportional_shrink_idle" for c in production.outcome.candidates)
    assert production.outcome.best.r_components["normal_recovery"] and not production.recovery_microbatch_plans
    assert not any(c["kind"] == "proportional_shrink_idle" for c in fixture_decision(hbm_gib=34).outcome.candidates)


def test_previous_winner_pins_old_rank_order_and_all_survivors():
    source, stack, _, memory, schema = context()
    chosen, report = pin.price_pin(source, schema, stack, memory, 36 * 2**30, 64 * 2**30, "top1", "fixture")
    assert report["microbatches"] == (15, 17)
    assert report["idle_ranks"] == []
    stages = chosen.layout.replicas[0].stages
    assert [s.tp_size for s in stages] == [1, 2, 4, 4, 4]
    assert [s.layer_end for s in stages] == [1, 6, 17, 27, 36]
    assert [s.tp_ranks for s in stages] == [(15,), (12, 14), (8, 9, 10, 11), (4, 5, 6, 7), (0, 1, 2, 3)]


def test_equal_and_optimal_use_real_objective_and_normal_first_step():
    source, stack, _, memory, schema = context()
    equal, optimal = [
        pin.price_pin(source, schema, stack, memory, 36 * 2**30, 64 * 2**30, mode, "fixture")
        for mode in ("equal", "optimal")
    ]
    assert equal[0].microbatches == (16, 16)
    assert optimal[0].microbatches == (15, 17)
    assert optimal[0].j > equal[0].j
    for chosen, report in (equal, optimal):
        assert report["idle_ranks"] == [15] and report["production_eligible"]
        assert report["predicted_peak_bytes"] <= report["safe_budget_bytes"] < report["budget_bytes"]
        assert report["recovery_microbatches"] == chosen.microbatches
        assert all(segment.source_rank not in (13, 15) for segment in chosen.migration_plan.segments)
        parts = chosen.r_components
        assert parts["overlap_s"] == 0 and parts["normal_recovery"]
        assert parts["recovery_step_s"] == pytest.approx(parts["credit_s"])
        assert chosen.r == pytest.approx(sum(parts[k] for k in ("world_s", "init_s", "abort_s", "transfer_s", "extra_s")))
    with pytest.raises(ValueError, match="safety"):
        pin.price_pin(source, schema, stack, memory, 36 * 2**30, 30 * 2**30, "optimal", "fixture")


def test_free_search_logs_exact_selected_predictions(monkeypatch, capsys):
    source, stack, fixture, memory, schema = context()
    args = SimpleNamespace(global_batch_size=32, micro_batch_size=1)
    monkeypatch.setattr("megatron.core.recovery_decision.online._memory_estimator", lambda *args: memory)
    monkeypatch.setattr(pin.engine, "_planner_inputs", lambda *args: (stack, fixture, "fixture"))
    monkeypatch.setattr(pin.engine, "_recovery_hbm_bytes_per_gpu", lambda: 36 * 2**30)
    decision = pin.engine._planner_decision(source, {13}, args, schema, 2000)
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    assert records[-1]["event"] == "recovery_search"
    selected = records[-1]["selected"]
    best = max(records[:-1], key=lambda row: row["J"])
    assert selected["target"] == best["layout"] == decision.target_layout.to_dict()
    for key in ("predicted_peak_bytes", "predicted_step_s", "microbatches", "Q", "R", "J", "MTTI", "calibration"):
        assert selected[key] == best[key]
    assert not decision.planner_microbatch_plans


def test_live_pin_checks_memory_before_training_and_excludes_idle_donor(monkeypatch):
    source, stack, fixture, memory, schema = context()
    spec = dict(pin_resihp="optimal", comparison_overlap="off", mode=pin.ATOMIC, method="soft", model_name="8b", world_size=32,
                case_id="single_gpu", faults=[dict(kill_ranks=[13])])
    args = SimpleNamespace(rank=0, global_batch_size=32, micro_batch_size=1, sequence_parallel=False,
                           overlap_grad_reduce=False, timing_log_level=0)
    monkeypatch.setattr(pin.engine, "_planner_decision", None)
    monkeypatch.setattr(pin.engine, "_memory_estimator", lambda *args: memory)
    monkeypatch.setattr(pin.engine, "_planner_inputs", lambda *args: (stack, fixture, "fixture"))
    monkeypatch.setattr(pin.engine, "_recovery_hbm_bytes_per_gpu", lambda: 36 * 2**30)
    monkeypatch.setattr(pin.torch.cuda, "mem_get_info", lambda: (20 * 2**30, 64 * 2**30))
    monkeypatch.setattr(pin.torch.cuda, "memory_reserved", lambda: 10 * 2**30)
    monkeypatch.setattr(pin.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(pin.torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=64 * 2**30))
    with pytest.raises(RuntimeError, match="safe HBM"):
        pin.check_pin_memory(spec, args)
    monkeypatch.setattr(pin.torch.cuda, "memory_reserved", lambda: 38 * 2**30)
    pin.check_pin_memory(spec, args)
    with pytest.raises(ValueError, match="matching gradient overlap"):
        pin.check_pin_memory(dict(spec, comparison_overlap="on"), args)
    pin.install_pin(spec)
    decision = pin.engine._planner_decision(source, {13}, args, schema, 100)
    assert unavailable_source_ranks(decision) == {13, 15}
    assert decision.planner_microbatch_plans is None
    with pytest.raises(ValueError, match="rank-13"):
        pin.install_pin(dict(spec, faults=[dict(kill_ranks=[15])]))
