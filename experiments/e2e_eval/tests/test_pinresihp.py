"""CPU checks for standalone production and independent SOFT layout holdouts."""
import json
import sys
from types import SimpleNamespace

import pytest

from experiments.e2e_eval.config import (ATOMIC, generate, read_json,
                                         validate_spec, write_json)
from scripts import batch4_cluster as cluster
from scripts.pinresihp_report import c5_comparison, summarize


def test_prod32_donor_report_is_explicit_and_preserves_production_args(tmp_path, monkeypatch):
    root = tmp_path / "probe"
    monkeypatch.setattr(sys, "argv", ["batch4_cluster.py", str(root), "--only", "prod32", "--donor-report",
                                      "--dry-run", "--calibration-root", str(tmp_path / "library")])
    cluster.main()
    row, = [r for r in read_json(root / "collection.json")["steps"] if "spec" in r]
    spec = read_json(row["spec"])
    assert spec["donor_report"] and not spec["diagnostic"]
    assert spec["env"]["TORCH_COMPILE_DISABLE"] == "1" and not spec["overlap_grad_reduce"]
    assert spec["faults"][0]["kill_ranks"] == [13]
    args = row["result"]["training_argv"]
    assert not any("timing" in arg or "profile-timers" in arg for arg in args if arg.startswith("--"))
    with pytest.raises(ValueError, match="donor report"):
        validate_spec(dict(spec, pin_resihp="top1"))


@pytest.mark.parametrize("overlap", ["ask", "off"])
def test_reduced_then_comparisons(monkeypatch, tmp_path, overlap):
    root = tmp_path / "round"
    monkeypatch.setattr("builtins.input", lambda _: "off")
    parts = "calibration,baseline32,prod32,prod64,pin-resihp,pin-top1"
    monkeypatch.setattr(sys, "argv", ["batch4_cluster.py", str(root), "--only", parts,
                                      "--dry-run", "--build-missing-index", "--overlap", overlap])
    cluster.main()
    plan = read_json(root / "collection.json")
    assert not plan["failures"]
    checks = [step["argv"] for step in plan["steps"][:4]]
    assert [argv[-1] for argv in checks] == ["e1_grid", "e1_fit", "check_timer_diff", "build_calibration_library"]
    assert all("scripts/cpu_import_smoke.py" in argv and "--gres=none" in argv for argv in checks)
    assert "experiments/e2e_eval/dataset_helpers.py" in plan["steps"][4]["argv"]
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
        assert spec["mode"] == ATOMIC and not spec["diagnostic"] and "donor_report" not in spec
        args = row["result"]["training_argv"]
        assert not any("timing" in a or "profile-timers" in a for a in args if a.startswith("--"))
        assert spec["overlap_grad_reduce"] is False and spec["comparison_overlap"] == "off"
        assert args[args.index("--nonuniform-overlap-grad-reduce") + 1] == "off"
        assert args[args.index("--recovery-calibration-mode") + 1] == "require"
        assert args[args.index("--recovery-calibration-root") + 1] == str(root / "calibration/library")
        if spec["case_id"] == "single_gpu":
            assert spec["faults"][0]["kill_ranks"] == [13]
            assert spec["contract"]["steady_window"][-1] == [5, 6, 7]
    for fields in ({"comparison_overlap": None}, {"pin_resihp": "unknown"}, {"diagnostic": True}):
        with pytest.raises(ValueError):
            validate_spec(dict(specs[-1], **fields))


def test_production_defaults_off_and_requires_library(monkeypatch, tmp_path):
    base = ["batch4_cluster.py", str(tmp_path / "out"), "--only", "pinresihp", "--dry-run"]
    library = ["--calibration-root", str(tmp_path / "library")]
    assert cluster.parse_parts("pinresihp") == ("pin-resihp",)
    for flags in ([], [*library, "--overlap", "on"]):
        monkeypatch.setattr(sys, "argv", base + flags)
        with pytest.raises(SystemExit):
            cluster.main()
    monkeypatch.setattr(sys, "argv", base + library)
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
               net_s=16, timing_rank=0, recovery_step_s=4, recovery_peak_bytes=1000)
    data = dict(status="ok", kind="resihp_comparison", config_id=spec["config_id"], native=dict(events=native),
                world_size=32, overlap_grad_reduce=False,
                stages=[dict(t_s=3, peak_allocated_bytes=1050, window_iterations=[5, 6, 7])], recoveries=[rec])
    path = tmp_path / "measurements/measurements.json"
    write_json(path, data)
    timeline = [("fault_start", 0), ("recovery_setup_start", 1), ("training_groups_end", 11),
                ("transfer_end", 13), ("step_start", 14), ("step_end", 18), ("recovery_commit", 19)]
    rows = []
    for rank in ranks:
        for event, t in timeline + [("commit", 18.9)]:
            rows.append(dict(rank=rank, attempt=0, event=event, iteration=2 if t <= 13 else 3,
                             monotonic_ns=round(t*1e9), wall_ns=round(t*1e9) + rank,
                             duration_s=6 if t == 11 else 1))
        common = dict(rank=rank, attempt=0, iteration=3, event="recovery_diagnostic_span")
        rows.append(dict(common, name="restore_data_path", start_ns=18000000001, end_ns=18000000011,
                         role="normal", iterator_present=True, iterator_reused=True))
        rows.append(dict(common, name="training_log", start_ns=18000000020 + rank, end_ns=18100000000))
    with (path.parent / "events.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    report = summarize(tmp_path, 2.5)
    assert sum(report["phases_s"].values()) == 19
    assert report["phases_s"]["abort_join"] == 1 and report["phases_s"]["groups"] == 5
    assert report["peak_error_pct"] == pytest.approx(-10)
    assert report["step_error_pct"] == pytest.approx(-10)
    assert report["slowdown_pass"] and report["wall_pass"] and not report["net_pass"]
    assert report["released_all"]
    if pin:
        assert "c5_comparison" not in report
    else:
        check = report["c5_comparison"]
        assert check["prod_last_group_rank"] == 31
        assert check["metrics"]["step_end_to_commit_s"]["prod_s"] == 0.9
        assert check["metrics"]["wall_s"]["delta_s"] == pytest.approx(19 - 30.480011775)
        assert check["by_rank"][16]["restore_end_to_log_s"] == 25e-9
        assert check["by_rank"][28]["c5_restore_end_to_log_s"] == 2.674344008
        assert c5_comparison(dict(data, world_size=64), rows)["by_rank"][15]["gap_delta_s"] is None
        with pytest.raises(ValueError, match="incomplete"):
            c5_comparison(data, rows[:-2])
        rows[-2]["iterator_reused"] = False
        with pytest.raises(ValueError, match="replaced"):
            c5_comparison(data, rows)
    native[-1]["live_old_only_storage_bytes"]["parameters"] = 4
    write_json(path, data)
    assert not summarize(tmp_path)["released_all"]
    assert summarize(tmp_path)["slowdown_pass"] is None
    rec["wall_s"] = 18
    write_json(path, data)
    with pytest.raises(ValueError, match="wall"):
        summarize(tmp_path)


def test_production_restore_spans_emitted_after_credit(tmp_path, monkeypatch):
    from experiments.e2e_eval import entrypoint

    manifest = generate(tmp_path, 32, 1, ATOMIC, models=("8b",), cases=("single_gpu",),
                        comparison_library=tmp_path)
    spec = read_json(read_json(manifest)["runs"][0])
    args = SimpleNamespace(overlap_grad_reduce=False, timing_log_level=0,
                           recovery_calibration_data={"valid": True}, consumed_train_samples=64)
    monkeypatch.setitem(sys.modules, "megatron.training", SimpleNamespace(get_args=lambda: args))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(max_memory_allocated=lambda: 1)))
    monkeypatch.setattr(entrypoint, "observe_forward", lambda fn, samples: fn)
    space = {}
    exec("""
def train(): pass
def train_step(forward_step_func, iteration, recovery_step_state): return (None, False)
def training_log(iteration): return iteration
def _restore_nonuniform_parallel_data_path_after_recovery_step(**kw): return kw['train_data_iterator']
def _maybe_setup_nonuniform_parallel_prototype_fault_injection(event): pass
def reconfigure_nonuniform_parallel_process_groups(): pass
def get_or_create_nonuniform_parallel_group(): pass
def launch_async_segments(): pass
def _run_nonuniform_parallel_prototype_elastic_recovery(): pass
""", space)
    attempt = dict(physical_ranks=list(range(32)), next_event=0, attempt=0)
    recorder = entrypoint.Recorder(tmp_path, 16, 0)
    entrypoint.install_hooks(space, spec, attempt, recorder)
    space["_maybe_setup_nonuniform_parallel_prototype_fault_injection"](SimpleNamespace(iteration=2, kill_ranks=[13]))
    state = SimpleNamespace(role=SimpleNamespace(value="normal"))
    space["train_step"](None, 2, state)
    iterator = object()
    restored = space["_restore_nonuniform_parallel_data_path_after_recovery_step"](
        train_data_iterator=iterator, recovery_step_state=state)
    assert restored is iterator
    args.consumed_train_samples = 96
    assert space["training_log"](3) == 3
    recorder.handle.close()
    rows = [json.loads(s) for s in (tmp_path / "rank-16.jsonl").read_text().splitlines()]
    end, commit, credit, restore, log = rows[-5:]
    assert [r["event"] for r in (end, commit, credit)] == ["step_end", "commit", "recovery_commit"]
    assert restore["name"] == "restore_data_path" and restore["iterator_reused"]
    assert log["name"] == "training_log"
    assert end["monotonic_ns"] <= restore["start_ns"] <= restore["end_ns"] <= log["start_ns"]
    assert log["start_ns"] <= log["end_ns"] <= commit["monotonic_ns"]
