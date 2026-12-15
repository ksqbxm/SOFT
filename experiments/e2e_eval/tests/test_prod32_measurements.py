"""Local replay of the prod32 donor accounting, with no CUDA or cluster dependencies."""
import json

import pytest

from experiments.e2e_eval.config import read_json, write_json
from scripts.prod32_measurements import report


@pytest.fixture
def production(tmp_path):
    spec = dict(method="soft", model_name="8b", world_size=32, case_id="single_gpu", gbs=32, config_id="fixture",
                env={"TORCH_COMPILE_DISABLE": "1"})
    write_json(tmp_path / "spec.json", spec)
    native, rows = [], []
    for rank, role, sender in [(0, "damaged", True), (16, "healthy", False), (29, "healthy", True)]:
        origin = rank * 100 * 10**9
        def tick(s):
            return origin + round(s * 1e9)

        native.extend([
            dict(event="donor_complete", iteration=2, observer_rank=rank, role=role),
            dict(event="recovery_decision_timing", observer_rank=rank, decision_start_ns=tick(1),
                 decision_end_ns=tick(2), world_start_ns=tick(2), world_end_ns=tick(4)),
            dict(event="recovery_abort_join", observer_rank=rank, start_ns=tick(4), end_ns=tick(5)),
        ])

        def emit(event, iteration, seconds, **kw):
            rows.append(dict(event=event, rank=rank, clock_id=f"host:{rank}", attempt=0, iteration=iteration,
                             monotonic_ns=tick(seconds), **kw))

        emit("fault_start", 2, 0)
        emit("recovery_setup_start", 2, 0.5)
        emit("training_groups_end", 2, 10, duration_s=6)
        emit("transfer_end", 2, 12, duration_s=1.5, local_work=sender)
        emit("recovery_commit", 3, 19 if rank == 0 else 20, valid=True)
        for i in (3, 5, 6, 7):
            begin = 13 + (i - 3) * 5
            emit("step_start", i, begin)
            emit("step_end", i, begin + 4)
            emit("recovery_diagnostic_span", i, 50, name="donor_grad_sync",
                 start_ns=tick(begin + 2), end_ns=tick(begin + 3),
                 gpu_wait_ms=700 if i == 3 else i * 50, gpu_finish_ms=666, host_wait_ms=100)

    measured = dict(status="ok", config_id=spec["config_id"], kind="resihp_comparison", overlap_grad_reduce=False,
                    evidence_identity=dict(effective_model=dict(timing_log_level="0",
                                                               nonuniform_parallel_profile_timers="False")),
                    native=dict(events=native), stages=[dict(t_s=3, gbs=32, gbs_consistent=True,
                                                             window_iterations=[5, 6, 7])],
                    recoveries=[dict(iteration=2, failed_ranks=[13], active_ranks=[0, 16, 29], recovery_credit_steps=1,
                                     timing_rank=0, wall_s=19, net_s=16)],
                    steps=[dict(iteration=3, recovery=True, replay=False, batch_verified=True, gbs_consistent=True)])
    write_json(tmp_path / "measurements/measurements.json", measured)
    (tmp_path / "measurements/events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tmp_path


def test_abort_precedes_world_and_is_not_subtracted_from_groups(production):
    from scripts.pinresihp_report import phases

    path = production / "measurements"
    data = read_json(path / "measurements.json")
    events = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
    native = data["native"]["events"]
    for item in native:
        if item["event"] == "recovery_abort_join" and item["observer_rank"] == 0:
            item.update(start_ns=2*10**9, end_ns=3*10**9)
        if item["event"] == "recovery_decision_timing" and item["observer_rank"] == 0:
            item["world_start_ns"] = 3*10**9
    result = phases(data["recoveries"][0], native, events)
    assert result["groups"] == 6 and result["world"] == result["abort_join"] == 1
    assert sum(result.values()) == 19


def test_one_global_credit_and_local_donor_clocks(production):
    data = report(production)
    assert data["G_rec_samples"] == 32 and data["Q_post_samples_per_s"] == 32 / 3
    assert data["R_wall_s"] == 19 and data["R_s"] == 16
    assert data["donor_ranks"] == [29] and data["healthy_non_senders"] == [16]
    donor = data["by_rank"][29]
    parts = donor["phases_s"]
    assert parts["world"] == 2 and parts["abort_join"] == 1 and parts["groups"] == 5
    assert parts["transfer"] == 1.5 and data["by_rank"][16]["phases_s"]["transfer"] == 0
    assert sum(parts.values()) == donor["local_wall_s"] == 20
    grad = donor["grad_sync"]
    assert data["observation_complete"] and grad["recovery_gpu_wait_s"] == 0.7
    assert grad["steady_gpu_wait_s"] == 0.3 and grad["delta_gpu_wait_s"] == pytest.approx(0.4)
    assert read_json(production / "measurements/donor_report.json")["R_s"] == 16


def test_missing_wait_is_not_zero(production):
    path = production / "measurements/events.jsonl"
    lines = [r for r in path.read_text().splitlines() if json.loads(r).get("name") != "donor_grad_sync"]
    path.write_text("\n".join(lines))
    data = report(production)
    assert data["R_s"] == 16 and not data["observation_complete"]
    assert data["by_rank"][29]["grad_sync"]["recovery_gpu_wait_s"] is None


def test_no_roles_without_a_transfer_cannot_prove_donor_wait(production):
    path = production / "measurements/measurements.json"
    data = read_json(path)
    data["native"]["events"] = []
    write_json(path, data)
    (production / "measurements/events.jsonl").write_text("")
    assert not report(production)["observation_complete"]


def test_credit_floor_and_invalid_net(production):
    path = production / "measurements/measurements.json"
    m = read_json(path)
    m["stages"][-1]["t_s"] = 20
    write_json(path, m)
    with pytest.raises(ValueError, match="net_s"):
        report(production)
    m["recoveries"][0]["net_s"] = 0
    write_json(path, m)
    assert report(production)["R_s"] == 0
    m["steps"][0]["batch_verified"] = False
    write_json(path, m)
    with pytest.raises(ValueError, match="credit"):
        report(production)
