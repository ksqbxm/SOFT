"""Candidate admission and bound certificates for the chain's transient memory budget."""

from experiments.e2e_eval import chain_planner as cp
from experiments.e2e_eval.planner_cpu.recovery_decision import online


def _smoke():
    sequence = dict(sequence_id="smoke", world_size=16, events=[dict(fault_index=1, failed_ranks=[13])])
    return cp.replay("14b", 2, sequence, 600, 30.6, {}, smoke=True)


def test_recovery_limit_before_pruning_and_online_parity(monkeypatch):
    path = _smoke()
    assert path["hardware_bytes"] == 68_702_699_520
    assert path["recovery_margin_bytes"] == cp.GIB
    winner, = path["events"]
    peak = winner["predicted_recovery_peak_bytes"]
    assert peak > winner["predicted_peak_bytes"]

    # One byte over the new cap must not prevent a lower-J alternative from winning.
    monkeypatch.setattr(cp, "HARDWARE_BYTES", peak + cp.RECOVERY_MARGIN_BYTES - 1)
    constrained = _smoke()
    alternative, = constrained["events"]
    limit = constrained["recovery_limit_bytes"]
    assert limit == peak - 1 and alternative["recovery_filtered"] > 0
    assert alternative["min_rejected_recovery_peak_bytes"] > limit
    assert alternative["proven_optimal"] and alternative["J"] < winner["J"]
    assert alternative["predicted_recovery_peak_bytes"] <= limit
    assert alternative["recovery_headroom_bytes"] >= cp.GIB
    assert constrained["budget_gib"] == path["budget_gib"] == 30.6

    args = cp.model_args("14b", 600)
    args.num_layers = 8
    monkeypatch.setattr(online, "DEFAULT_BUDGET_MS", float("inf"))
    shadow = online.observe(path["initial_layout"], alternative, args, cp.parameter_schema(args),
                            {}, 30.6 * cp.GIB, recovery_limit_bytes=limit)
    assert shadow["online_match"] and shadow["recovery_filtered"] == alternative["recovery_filtered"]


def test_recovery_margin_admits_equality_and_reports_no_feasible_layout(monkeypatch):
    original, = _smoke()["events"]
    exact = original["predicted_recovery_peak_bytes"] + cp.RECOVERY_MARGIN_BYTES
    monkeypatch.setattr(cp, "HARDWARE_BYTES", exact)
    path = _smoke()
    event, = path["events"]
    assert event["layout"] == original["layout"] and event["J"] == original["J"]
    assert event["recovery_headroom_bytes"] == cp.GIB
    assert cp._summary(path, "test.json", True)["gate_ok"]
    event["recovery_headroom_bytes"] -= 1
    assert cp._summary(path, "test.json", True)["recovery_overflow_events"] == [1]

    monkeypatch.setattr(cp, "HARDWARE_BYTES", 2 * cp.GIB)
    blocked, = _smoke()["events"]
    assert blocked["status"] == "recovery_memory_filtered"
    assert not blocked["feasible"] and not blocked["proven_optimal"] and "layout" not in blocked
    assert blocked["recovery_filtered"] and blocked["min_rejected_recovery_peak_bytes"] > cp.GIB
