"""CPU synthetic chain checks for normal, mismatched, idle-only and interrupted paths."""
import json

import pytest

from experiments.e2e_eval.chain_report import (_cost, aggregate, synthetic,
                                               validate, verify)
from experiments.e2e_eval.config import rank_mapping, read_json


def test_cpu_chain(tmp_path):
    run = tmp_path / "chain"
    report = synthetic(run)
    assert report["status"] == "ok" and report["total_samples"] == 35 * 256
    assert report["fault_injection"] == dict(
        active="timer_signal_then_communication_safe_point_exit", idle_only="timer_signal_only",
        mid_collective_kill=False, synthetic=True)
    t0 = report["t0"]["windows"]
    assert [t0[key]["n"] for key in ("all", "from_2", "from_4")] == [20, 19, 17]
    assert t0["from_4"]["cv"] == 0
    first, second = report["faults"]
    assert first["online_match"] and not second["online_match"]
    assert first["phases"]["barrier_s"] == .2
    assert first["donor_grad_wait_s"] == .1
    assert first["R_wall_s"] == 6.5 and first["R_eq_base_s"] == 4.5
    assert first["R_eq_s"] == pytest.approx(5.1)
    assert first["recovery_peak"]["allocated_rank"] == 15
    assert first["steady_peak"]["max_allocated_bytes"] == 115
    assert second["cv_extended"] and len(second["t_k"]) == 6
    assert not second["high_cv"]
    first["R_eq_s"] += .1
    with pytest.raises(ValueError, match="recovery loss"):
        validate(report)
    with (run / "measurements/events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("{}\n")
    with pytest.raises(ValueError, match="per-rank"):
        verify(run)


def test_fault_contamination_is_local_to_window(tmp_path):
    run = tmp_path / "chain"
    synthetic(run)
    table = read_json(run / "measurements/decision_table.json")
    limit = table["recovery_external_bytes"] = 10 * 2**30
    for rank in (0, 1, 8):
        path = run / f"attempts/0/events/rank-{rank}.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        rows[0]["hostname"] = f"host-{rank // 8}"
        for i, outside in ((20, limit + 5 if rank == 8 else limit), (21, limit + 1 if rank < 8 else limit),
                           (27, limit)):
            rows.append(dict(event="recovery_hbm", iteration=i, rank=rank, attempt=0, clock_id=f"synthetic-{rank}",
                             outside_allocator_bytes=outside, phase="commit" if i == 20 else "groups_ready",
                             **({} if i == 20 else dict(external_budget_exceeded=outside > limit))))
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    report = aggregate(run, table)
    assert report["status"] == "ok" and verify(run) == report
    first, second = report["faults"]
    assert first["contaminated"] and first["contaminated_nodes"] == ["host-0", "host-1"]
    assert first["max_outside_allocator_bytes"] == limit + 5
    assert not second["contaminated"] and second["contaminated_nodes"] == []
    assert second["max_outside_allocator_bytes"] == limit
    for fault in report["faults"]:
        for key in ("contaminated", "contaminated_nodes", "max_outside_allocator_bytes"):
            del fault[key]
    (run / "chain_summary.json").write_text(json.dumps(report))
    assert verify(run)["faults"][0]["contaminated"]


def test_recovery_gate_keeps_hardware_margin(tmp_path):
    run = tmp_path / "chain"
    synthetic(run)
    table = read_json(run / "measurements/decision_table.json")
    table.update(recovery_margin_bytes=2**30, recovery_external_bytes=63 * 2**30 - 400,
                 recovery_limit_bytes=400)
    assert aggregate(run, table)["status"] == "ok"
    assert verify(run)["recovery_margin_bytes"] == table["recovery_margin_bytes"]
    table["recovery_external_bytes"] += 1
    assert "failure of launch memory gate at fault 1" in aggregate(run, table)["failure_reason"]


def test_injection_policy_verifies_legacy_without_rewriting(tmp_path):
    run = tmp_path / "chain"
    synthetic(run)
    table = read_json(run / "measurements/decision_table.json")
    table["model"] = "14b"
    report = aggregate(run, table)
    path = run / "chain_summary.json"
    policy = report.pop("fault_injection")
    assert not policy["synthetic"]
    path.write_text(json.dumps(report))
    saved = path.read_bytes()
    assert verify(run)["fault_injection"] == policy
    assert path.read_bytes() == saved
    report["fault_injection"] = dict(policy, mid_collective_kill=True)
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="summary differs"):
        verify(run)


def test_timed_chain_keeps_all_steps_and_closes_early_windows(tmp_path):
    run = tmp_path / "timed"
    report = synthetic(run, timed=True)
    first, second = report["faults"]
    assert report["interval_s"] == 600 and report["total_samples"] == 627 * 256
    assert [first["iteration"], second["iteration"]] == [321, 619]
    assert first["actual_interval_s"] == pytest.approx(600.125)
    assert second["actual_interval_s"] == pytest.approx(600.1)
    assert second["injection_error_s"] == pytest.approx(.225)
    assert first["extra_steps"] == 292 and second["extra_steps"] == 0
    assert not first["cv_extended"] and second["cv_extended"]
    assert len(first["t_k"]) == 3 and first["R_eq_s"] == pytest.approx(5.1)
    assert all(e["online"] is None and e["online_match"] is None for e in report["faults"])

    for field in ("scheduled_injection_s", "actual_interval_s", "injection_error_s"):
        second[field] += 1
        with pytest.raises(ValueError, match="schedule"):
            validate(report)
        second[field] -= 1
    second["injection_s"] -= .25
    second["actual_interval_s"] -= .25
    second["injection_error_s"] -= .25
    with pytest.raises(ValueError, match="schedule"):
        validate(report)

    table = read_json(run / "measurements/decision_table.json")
    path = run / "attempts/0/events/rank-0.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    for i in (28, 500):
        filler = next(row for row in rows if row["event"] == "commit" and row["iteration"] == i)
        filler["skipped"] = True
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        assert f"invalid commit at step {i}" in aggregate(run, table)["failure_reason"]
        filler["skipped"] = False

    for path in (run / "attempts/0/events").glob("*.jsonl"):
        rows = list(map(json.loads, path.read_text().splitlines()))
        path.write_text("".join(json.dumps(row) + "\n" for row in rows if row.get("iteration", 0) <= 28))
    incomplete = aggregate(run, table, "training stopped before first signal")
    assert incomplete["failed_fault_index"] == 1 and incomplete["total_samples"] == 28 * 256


def test_idle_control_rank_requires_final_receipt(tmp_path):
    run = tmp_path / "chain"
    synthetic(run)
    table = read_json(run / "measurements/decision_table.json")
    table["allow_node0_idle"] = True
    for plan in table["events"]:
        stage = plan["layout"]["replicas"][0]["stages"][0]
        stage.update(tp_size=3, ranks=[1, 2, 3])
        plan["active_ranks"].remove(0)
        plan["idle_ranks"].insert(0, 0)
        plan["rank_mapping"] = rank_mapping(plan["layout"], 16)
        (run / f"online/{plan['fault_index']}.json").write_text(json.dumps(
            dict(status="selected", online_layout=plan["layout"], executed_layout=plan["layout"],
                 online_match=True, online_elapsed_s=.01)))
    records = run / "attempts/0/events"
    transferred, clock_rows = {}, []
    for rank in range(4):
        path = records / f"rank-{rank}.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        kept = clock_rows if rank == 1 else []
        for row in rows:
            if rank == 0 and row["event"] in ("chain_t0_verified", "chain_fault", "chain_recovery"):
                clock_rows.append(dict(row, rank=1, clock_id="synthetic-1"))
            elif row["event"] == "commit" and row["iteration"] >= 21:
                if rank == 0:
                    transferred[row["iteration"]] = row["samples"]
                else:
                    kept.append(dict(row, rank_location=[0, 0, rank - 1],
                                     samples=transferred[row["iteration"]] if rank == 1 else []))
            else:
                kept.append(row)
        path.write_text("".join(json.dumps(row) + "\n" for row in kept))
    assert aggregate(run, table)["status"] == "failed"
    receipt = run / "measurements/control_plane.json"
    evidence = dict(status="ok", rank=0, pid=7, coordinator=1, completed_faults=2, parked_after_fault=1)
    receipt.write_text(json.dumps(dict(evidence, completed_faults=1)))
    assert "control plane" in aggregate(run, table)["failure_reason"]
    receipt.write_text(json.dumps(evidence))
    assert aggregate(run, table)["control_plane"] == evidence
    assert verify(run)["clock_rank"] == 1


def test_idle_and_cv_limit():
    steps = [dict(duration_s=1.0, samples=128) for _ in range(13)]
    steps[3]["duration_s"] = 3.
    with pytest.raises(ValueError, match="missing CV"):
        _cost(steps[:8], 0, 128, True)
    idle = _cost(steps, 0, 128, True)
    assert idle["G_rec"] == idle["R_eq_s"] == 0
    assert idle["cv_extended"] and idle["high_cv"]
    with pytest.raises(ValueError, match="unnecessary CV"):
        _cost([steps[0]] * 9, 3.0, 128, False)


@pytest.mark.parametrize("change", ["sample", "rank", "clock", "peak", "online", "location", "vocab"])
def test_invalid_evidence(tmp_path, change):
    run = tmp_path / "chain"
    synthetic(run)
    table = read_json(run / "measurements/decision_table.json")
    path = run / "attempts/0/events/rank-0.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    step = next(r for r in rows if r["event"] == "commit" and r["iteration"] == 21)
    if change == "sample":
        step["samples"][0][2] = "0" * 64
    elif change == "rank":
        rows.remove(step)
    elif change == "location":
        step["rank_location"][0] = 1
    elif change == "vocab":
        step["padded_vocab_size"] = 152064
    elif change == "clock":
        step["interval_end_s"] += 5
    elif change == "peak":
        step["peak_reserved_bytes"] = 100 * 2**30
    else:
        table["events"][0]["layout"]["replicas"][0]["stages"][0]["ranks"].reverse()
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = aggregate(run, table)
    assert result["status"] == "failed"
    if change == "rank":
        assert "step 21, missing=[0], unexpected=[]" in result["failure_reason"]


def test_prefix_failure_preserves_rank_errors_before_first_fault(tmp_path):
    run = tmp_path / "chain"
    synthetic(run)
    table = read_json(run / "measurements/decision_table.json")
    message = "validate_result should not be called outside of the forward-backward pass"
    for path in (run / "attempts/0/events").glob("*.jsonl"):
        rows = list(map(json.loads, path.read_text().splitlines()))
        live = [r for r in rows if r.get("iteration", 0) <= 20]
        rank = live[0]["rank"]
        if rank in (12, 13):
            live.append(dict(event="error", rank=rank, attempt=0, clock_id=live[0]["clock_id"],
                             error_type="AssertionError", status="failed", message=message))
        path.write_text("".join(json.dumps(r) + "\n" for r in live))
    failure = aggregate(run, table, "launch failed")
    assert failure["status"] == "failed" and failure["failed_fault_index"] == 1
    assert failure["total_samples"] == 20 * 256 and failure["t0"]["batch_verified"]
    reason = failure["failure_reason"]
    assert reason.startswith(f"ranks 12,13 AssertionError: {message}")
    assert "launch failed" in reason and "missing chain_fault event at fault 1" in reason
    assert "KeyError" not in reason


def test_oom_keeps_last_verified_steps(tmp_path):
    run = tmp_path / "chain"
    synthetic(run)
    table = read_json(run / "measurements/decision_table.json")
    for path in (run / "attempts/0/events").glob("*.jsonl"):
        rows = list(map(json.loads, path.read_text().splitlines()))
        live = [r for r in rows if r.get("iteration", 0) < 27 or r["event"] == "chain_fault"]
        if path.name == "rank-0.jsonl":
            live.append(dict(event="error", rank=0, attempt=0, clock_id="synthetic-0",
                             status="oom", message="allocator failed"))
        path.write_text("".join(json.dumps(r) + "\n" for r in live))
    failure = aggregate(run, table, "launch failed")
    assert failure["status"] == "oom" and failure["failed_fault_index"] == 2
    assert failure["total_samples"] == 26 * 256 and len(failure["faults"]) == 1
    with pytest.raises(ValueError, match="stopped"):
        verify(run)


def test_idle_only_is_an_ordinary_commit(tmp_path):
    run = tmp_path / "chain"
    synthetic(run)
    table = read_json(run / "measurements/decision_table.json")
    first, second = table["events"]
    second.update(layout=first["layout"], rank_mapping=first["rank_mapping"], active_ranks=first["active_ranks"], idle_ranks=[],
                  active_victims=[], idle_victims=[10], failed_ranks=[10], status="idle_only", strategy="unchanged",
                  positions=[dict(node_index=1, local_gpu=2)])
    online = dict(online_match=True, status="idle_only", online_layout=first["layout"],
                  executed_layout=first["layout"], online_elapsed_s=0.)
    (run / "online/2.json").write_text(json.dumps(online))
    records = run / "attempts/0/events"
    for rank in first["active_ranks"]:
        path = records / f"rank-{rank}.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        if rank == 9:
            clone = map(json.loads, (records / "rank-2.jsonl").read_text().splitlines())
            rows.extend(dict(r, rank=9, clock_id="synthetic-9", rank_location=[1, 0, 1])
                        for r in clone if r.get("iteration", 0) >= 27)
        for r in rows:
            if r.get("iteration") == 27:
                r.update(donor=False, recovery=False, prefix_microbatches=0)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows if not (
            r["event"] == "chain_recovery" and r["fault_index"] == 2
            or r["event"] == "recovery_diagnostic_span" and r["iteration"] == 27)))
    result = aggregate(run, table)
    assert result["status"] == "ok", result.get("failure_reason")
    assert result["total_samples"] == 35 * 256
    event = result["faults"][1]
    assert event["R_eq_s"] == event["G_rec"] == 0 and event["donor_grad_wait_s"] is None
