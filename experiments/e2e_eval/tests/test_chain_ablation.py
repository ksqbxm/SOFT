"""A-11 policy, feasibility and equal-interval accounting checks."""
import pytest

from experiments.e2e_eval import chain_planner as cp
from experiments.e2e_eval.chain_ablation import (_apportion,
                                                 validate_ablation_event)
from experiments.e2e_eval.planner_cpu.recovery_decision import search
from experiments.e2e_eval.tests.test_chain_planner import _library
from scripts.ablation_replay import QOPT, summarize
from scripts.t3_fast import _trace


@pytest.fixture
def replay(tmp_path, monkeypatch):
    for key, value in cp.chain_environment().items():
        monkeypatch.setenv(key, value)
    assert cp.chain_environment()["NU_DISABLE_SPLIT_GROUP"] == "1"
    library = cp.load_library(_library(tmp_path, monkeypatch))
    dp = cp.dp2_prior({"sync_probe": {"control_exposed_s": .2}})
    trace, _ = _trace("A-11-w64")

    def run(mode, budget=30.6, length=8):
        return cp.replay("14b", 8, dict(trace, events=trace["events"][:length]), 2400, budget, library,
                         global_uniform=True, dp_sync=dp, ablation=mode)
    return run


def test_largest_remainder_with_minimum():
    assert _apportion(5, [1 / 26835, 1 / 46761]) == [3, 2]
    assert _apportion(40, [1] * 7) == [6, 6, 6, 6, 6, 5, 5]
    assert _apportion(6, [10, 1, 1]) == [4, 1, 1]


@pytest.mark.parametrize("mode", ["drop_group_heuristic", "flex_heuristic"])
def test_no_search_and_only_damaged_stage_or_replica_changes(replay, mode, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("heuristic invoked the planner")
    monkeypatch.setattr(cp, "decide", forbidden)
    monkeypatch.setattr(search.RecoverySearch, "search", forbidden)
    monkeypatch.setattr(search, "allocate_microbatches", forbidden)
    path = replay(mode)
    previous = path["initial_layout"]
    assert len(path["events"]) == 8
    reserve = cp.chain_hbm_profile(64)["reserve_bytes"]
    assert path["recovery_external_bytes"] == reserve
    assert path["recovery_limit_bytes"] == cp.HARDWARE_BYTES - reserve - cp.RECOVERY_MARGIN_BYTES
    first = path["events"][0]
    assert first["failed_ranks"] == first["active_victims"] == [9]
    stages = first["layout"]["replicas"][0]["stages"]
    if mode == "drop_group_heuristic":
        assert first["dropped_group_ranks"] == [8, 9, 10, 11]
        assert first["idle_ranks"] == [8, 10, 11]
        assert [s["layers"][1] - s["layers"][0] for s in stages] == [6] * 5 + [5] * 2
    else:
        fourth = path["events"][3]
        assert fourth["active_victims"] == [2]
        assert fourth["layout"]["replicas"][0]["stages"][0]["ranks"] == [0, 1]
        assert fourth["recovery_peak_ranks"] == [0, 1]
        old = previous["replicas"][0]["stages"]
        assert stages[:2] == old[:2] and stages[4:] == old[3:]
        assert [s["ranks"] for s in stages[2:4]] == [[8, 10], [11]]
        assert [s["layers"] for s in stages[2:4]] == [[10, 13], [13, 15]]
    assert first["layout"]["replicas"][1]["stages"] == previous["replicas"][1]["stages"]
    for e in path["events"]:
        validate_ablation_event(mode, previous, e)
        assert e["feasible"] and e["evaluated"] == 0 and sum(e["microbatches"]) == 256
        peak = e["predicted_recovery_peak_bytes"]
        assert peak <= path["recovery_limit_bytes"]
        assert e["recovery_headroom_bytes"] == cp.HARDWARE_BYTES - reserve - peak
        assert e["recovery_peak_components"]["transfer_buffers_bytes"] <= 32 * 2**20
        assert cp.NonuniformParallelLayout.from_dict(e["layout"]).num_layers == 40
        previous = e["layout"]


def test_planner_receives_current_whole_group_and_tp4(replay, monkeypatch):
    original = cp.decide
    calls = []

    def check(**kwargs):
        assert kwargs["legal_tps"] == (4,) and kwargs["config"].global_uniform
        calls.append(kwargs["failed_ranks"])
        return original(**kwargs)

    monkeypatch.setattr(cp, "decide", check)
    path = replay("drop_group_planner", length=3)
    previous = path["initial_layout"]
    for lost, event in zip(calls, path["events"], strict=True):
        validate_ablation_event(path["ablation"], previous, event)
        assert sorted(lost) == event["dropped_group_ranks"]
        assert event["active_victims"] == event["target_ranks"]
        assert event["cumulative_lost"] == event["fault_index"]
        previous = event["layout"]


@pytest.mark.parametrize("budget,reason", [(1, "steady_memory"), (30.6, "recovery_memory")])
def test_infeasible_stops_immediately(replay, monkeypatch, budget, reason):
    if reason == "recovery_memory":
        first = replay("flex_heuristic", length=1)["events"][0]
        chosen = first["layout"]
        needed = (first["predicted_recovery_peak_bytes"] + cp.chain_hbm_profile(64)["reserve_bytes"]
                  + cp.RECOVERY_MARGIN_BYTES)
        monkeypatch.setattr(cp, "HARDWARE_BYTES", needed)
        assert replay("flex_heuristic", length=1)["events"][0]["layout"] == chosen
        monkeypatch.setattr(cp, "HARDWARE_BYTES", needed - 1)
    path = replay("flex_heuristic", budget)
    first, *rest = path["events"]
    assert first["status"] == "infeasible" and first["stop_reason"] == reason
    assert all(e["status"] == "not_run" and "failed_ranks" not in e for e in rest)
    assert summarize(path)["mean_q_over_qopt"] == 0
    if reason == "recovery_memory":
        assert first["rejected_layout"] == chosen
        assert first["predicted_recovery_peak_bytes"] == 1 + path["recovery_limit_bytes"]


def test_failed_suffix_charged_as_zero():
    events = [dict(feasible=True, Q=QOPT[256] * .7, active_ranks=range(256 - i)) for i in range(1, 30)]
    events.append(dict(feasible=False, fault_index=30, stop_reason="steady_memory"))
    events.extend([dict(feasible=None)] * 2)
    row = summarize(dict(sequence_id="A-11", events=events, world_size=256))
    assert row["mean_q_over_qopt"] == pytest.approx(.7 * 29 / 32)
    assert row["prefix_mean_q_over_qopt"] == pytest.approx(.7)
    assert row["final_q_over_qopt"] == 0 and row["final_active"] == 227
    assert row["feasible_events"] == 29 and row["failure_index"] == 30
