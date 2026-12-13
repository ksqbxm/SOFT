"""CPU checks for standalone production and independent SOFT layout holdouts."""
import json
import sys

import pytest

from experiments.e2e_eval.config import (ATOMIC, generate, read_json,
                                         validate_spec, write_json)
from scripts import batch4_cluster as cluster
from scripts.pinresihp_report import summarize


@pytest.mark.parametrize("overlap", ["on", "off"])
def test_reduced_then_comparisons(monkeypatch, tmp_path, overlap):
    root = tmp_path / "round"
    parts = "calibration,baseline32,prod32,prod64,pin-resihp,pin-top1"
    monkeypatch.setattr(sys, "argv", ["batch4_cluster.py", str(root), "--only", parts,
                                      "--dry-run", "--build-missing-index", "--overlap", overlap])
    cluster.main()
    plan = read_json(root / "collection.json")
    assert not plan["failures"]
    assert "experiments/e2e_eval/dataset_helpers.py" in plan["steps"][0]["argv"]
    workers = [row for row in plan["steps"] if "argv" in row and row["argv"].count("worker") == 2]
    assert len(workers) == 7
    assert sum("holdout-2n-D" in row["log"] for row in workers) == 1
    assert all("SOFT_INDEX_CACHE_POLICY=build" in row["argv"] for row in workers)
    training = [row for row in plan["steps"] if "spec" in row]
    specs = [read_json(row["spec"]) for row in training]
    assert [s.get("pin_resihp") for s in specs] == [None, None, None, "equal", "optimal", "top1"]
    assert [s["world_size"] for s in specs] == [32, 32, 64, 32, 32, 32]
    assert {s["workload_id"] for s in specs[3:]} == {specs[1]["workload_id"]}
    for row, spec in zip(training, specs):
        assert spec["mode"] == ATOMIC and not spec["diagnostic"]
        args = row["result"]["training_argv"]
        assert not any("timing" in a or "profile-timers" in a for a in args if a.startswith("--"))
        assert ("--nonuniform-overlap-grad-reduce" in args) == (overlap == "off")
        assert args[args.index("--recovery-calibration-mode") + 1] == "require"
        assert args[args.index("--recovery-calibration-root") + 1] == str(root / "calibration/library")
        if spec["case_id"] == "single_gpu":
            assert spec["faults"][0]["kill_ranks"] == [13]
            assert spec["contract"]["steady_window"][-1] == [5, 6, 7]
    for fields in ({"comparison_overlap": None}, {"pin_resihp": "unknown"}, {"diagnostic": True}):
        with pytest.raises(ValueError):
            validate_spec(dict(specs[-1], **fields))


def test_standalone_prohibits_unspecified_overlap_or_missing_library(monkeypatch, tmp_path):
    base = ["batch4_cluster.py", str(tmp_path / "out"), "--only", "pinresihp", "--dry-run"]
    library = ["--calibration-root", str(tmp_path / "library")]
    assert cluster.parse_parts("pinresihp") == ("pin-resihp",)
    for flags in (library, ["--overlap", "on"]):
        monkeypatch.setattr(sys, "argv", base + flags)
        with pytest.raises(SystemExit):
            cluster.main()
    monkeypatch.setattr(sys, "argv", base + library + ["--overlap", "off"])
    cluster.main()
    assert len(read_json(tmp_path / "out/pin-resihp/collection.json")["steps"]) == 2


@pytest.mark.parametrize("pin", [None, "equal", "optimal", "top1"])
def test_compare_preserves_wall_and_takes_single_credit(tmp_path, pin):
    manifest = generate(tmp_path, 32, 1, ATOMIC, models=("8b",), cases=("single_gpu",),
                        comparison_library=tmp_path, comparison_overlap="off", pin_resihp=pin)
    spec = read_json(read_json(manifest)["runs"][0])
    write_json(tmp_path / "spec.json", spec)
    idle = [15] if pin in ("equal", "optimal") else []
    ranks = [n for n in range(32) if n != 13 and n not in idle]
    mbs = [16, 16] if pin == "equal" else [15, 17]
    prediction = dict(MTTI=14400, microbatches=mbs, predicted_step_s=2.7, predicted_peak_bytes=900,
                      Q=32 / 2.7, R=15, target=dict(replicas=[
                          dict(num_microbatches=m, stages=[dict(ranks=[r for r in ranks if r // 16 == d])])
                          for d, m in enumerate(mbs)]))
    search = (dict(event="diagnostic_layout_pin", pin_resihp=pin, optimal_microbatches=[15, 17], **prediction)
              if pin else dict(event="recovery_search", selected=prediction))
    native = [dict(search, observer_rank=0),
              dict(event="recovery_decision_timing", observer_rank=0, decision_start_ns=10**9,
                   decision_end_ns=2*10**9, world_start_ns=2*10**9, world_end_ns=4*10**9),
              dict(event="recovery_abort_join", observer_rank=0, start_ns=5*10**9, end_ns=6*10**9)]
    for rank in (r for r in ranks if r < 16):
        native.append(dict(event="damaged_state_ready", observer_rank=rank))
        native.append(dict(event="recovery_state_release", observer_rank=rank, rank=rank, iteration=3,
                           live_old_only_storage_bytes={"parameters": 0}))
    rec = dict(iteration=2, recovery_credit_steps=1, active_ranks=ranks, idle_ranks=idle, wall_s=19,
               net_s=16, timing_rank=0, recovery_peak_bytes=1000)
    data = dict(status="ok", kind="resihp_comparison", config_id=spec["config_id"], native=dict(events=native),
                stages=[dict(t_s=3, peak_allocated_bytes=1050, window_iterations=[5, 6, 7])], recoveries=[rec])
    path = tmp_path / "measurements/measurements.json"
    write_json(path, data)
    timeline = [("fault_start", 0), ("recovery_setup_start", 1), ("training_groups_end", 11),
                ("transfer_end", 13), ("step_start", 14), ("step_end", 18), ("recovery_commit", 19)]
    with (path.parent / "events.jsonl").open("w") as stream:
        for event, t in timeline:
            stream.write(json.dumps(dict(rank=0, attempt=0, event=event, iteration=2 if t <= 13 else 3,
                                         monotonic_ns=t*10**9, duration_s=6 if t == 11 else 1)) + "\n")
    report = summarize(tmp_path, 2.5)
    assert sum(report["phases_s"].values()) == 19
    assert report["phases_s"]["abort_join"] == 1 and report["phases_s"]["groups"] == 5
    assert report["peak_error_pct"] == pytest.approx(-10)
    assert report["step_error_pct"] == pytest.approx(-10)
    assert report["slowdown_pass"] and report["wall_pass"] and not report["net_pass"]
    assert report["released_all"]
    native[-1]["live_old_only_storage_bytes"]["parameters"] = 4
    write_json(path, data)
    assert not summarize(tmp_path)["released_all"]
    assert summarize(tmp_path)["slowdown_pass"] is None
    rec["wall_s"] = 18
    write_json(path, data)
    with pytest.raises(ValueError, match="wall"):
        summarize(tmp_path)
