"""Controller-only coverage of the batch 4 collection plan and clock boundaries."""
import hashlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import batch4_cluster as cluster
from scripts.batch4_measurements import summarize


def test_commit_breakdown_avoids_nested_timer_double_counting():
    from scripts.batch4_measurements import commit_breakdown

    def span(name, a, b):
        return dict(rank=16, iteration=4, event="recovery_diagnostic_span",
                    name=name, start_ns=a, end_ns=b)
    rows = [dict(rank=16, iteration=4, event="step_end", monotonic_ns=10),
            span("restore_data_path", 11, 15), span("training_log", 40, 70),
            span("log.item", 57, 61), span("log.all_reduce", 50, 57),
            span("log.reduce_max_stat_across_model_parallel_group", 45, 65),
            dict(rank=16, iteration=4, event="commit", monotonic_ns=72)]
    parts = commit_breakdown(rows, 4)[16]
    assert parts["restore_end_to_log_s"] == 25e-9
    assert parts["log_union_s"] == 20e-9
    assert parts["log_unattributed_s"] == 10e-9
    assert sum(parts[k] for k in ("before_restore_s", "restore_s", "restore_end_to_log_s",
                                   "training_log_s", "after_log_s")) == pytest.approx(parts["total_s"], abs=1e-15)
    with pytest.raises(ValueError, match="outside"):
        commit_breakdown(rows + [span("log.item", 40, 71)], 4)


def test_log_trace_is_scoped():
    from experiments.e2e_eval.recovery_diagnostics import RecoveryDiagnostics

    events = []
    diag = RecoveryDiagnostics(SimpleNamespace(emit=lambda event, **kw: events.append(kw)))
    diag.log_steps = (4, 5)

    def item():
        return 8

    def all_reduce():
        return item()

    diag.iteration = 4
    assert diag.training_log(all_reduce) == 8
    assert [e["name"] for e in events] == ["log.item", "log.all_reduce"]
    diag.iteration = 6
    diag.training_log(all_reduce)
    assert len(events) == 2


def test_soft_retry_shared_index(monkeypatch, tmp_path):
    out = tmp_path / "retry"
    monkeypatch.setattr(sys, "argv", ["batch4_cluster.py", str(out), "--only", "s15,c5",
                                      "--soft-only", "--build-missing-index", "--dry-run"])
    monkeypatch.setattr(cluster.launcher.shutil, "which", lambda _: None)
    monkeypatch.setenv("NU_B7_REPLAY_RANK13", "1")
    cluster.main()
    steps = json.loads((out / "collection.json").read_text())["steps"]
    assert steps[0]["argv"][-1] == "experiments/e2e_eval/dataset_helpers.py"
    assert len(steps) == 5
    for row, count in zip(steps[1:], (4, 4, 4, 8)):
        spec = json.loads(Path(row["spec"]).read_text())
        assert spec["method"] == "soft" and "NU_B7_REPLAY_RANK13" not in spec["env"]
        assert spec["world_size"] == count * 8 and spec["index_cache_policy"] == "build"
        argv = row["result"]["training_argv"]
        assert argv[argv.index("--data-cache-path")+1] == "/public/home/qianyj1/harry/lxh/e2e_runs/data_cache"


def test_worktree_helpers(monkeypatch):
    from experiments.e2e_eval import dataset_helpers as helpers

    calls = []
    monkeypatch.setattr(helpers, "check", lambda: None)
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: calls.append((argv, kw)))
    helpers.ensure_helpers()
    assert not calls

    def missing():
        raise ModuleNotFoundError("helpers_cpp")
    monkeypatch.setattr(helpers, "check", missing)
    helpers.ensure_helpers()
    assert calls[0][0] == ["make", "-B", "-C", str(helpers.DATASETS)]
    assert calls[1][0][:2] == ["python3", "-c"]
    assert all(kw["check"] for _, kw in calls)


def test_collection_matrix_and_artifacts(monkeypatch, tmp_path):
    output = tmp_path / "diagnostic"
    monkeypatch.setenv("NU_RECOVERY_DEFER_ABORT", "1")
    monkeypatch.setattr(sys, "argv", ["batch4_cluster.py", str(output), "--dry-run"])
    monkeypatch.setattr(cluster.launcher.shutil, "which", lambda _: None)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unexpected cluster command"))
    cluster.main()
    plan = json.loads((output / "collection.json").read_text())
    assert not plan["failures"]
    assert len([s for s in plan["steps"] if s.get("log", "").endswith("worker.log")]) == 20
    checks = [s for s in plan["steps"] if s.get("log", "").endswith("checks.log")]
    assert len(checks) == 2
    assert all("check-groups" in s["argv"] and "PROBE_ABORT_LAYOUT=1" in s["argv"] for s in checks)
    assert all(step["argv"][0] == "srun" and "LAUNCH_BACKEND=torchrun" in step["argv"]
               for step in plan["steps"] if "argv" in step)
    runs = [s["result"] for s in plan["steps"] if "spec" in s]
    assert not (output / "calibration").exists()
    assert len(runs) == 7
    for run in runs:
        argv = run["training_argv"]
        assert "NU_RECOVERY_DEFER_ABORT" not in run["environment"]
        assert argv[argv.index("--timing-log-option") + 1] == "all"
        if run in runs[4:6]:
            assert "--save" not in argv and "--nonuniform-parallel-layout" not in argv
            assert ("--overlap-grad-reduce" in argv) == (run is runs[5])
            continue
        dest = argv[argv.index("--nonuniform-parallel-profile-timers-output") + 1]
        assert Path(dest) == Path(run["output_dir"]) / "measurements/nu_profile.jsonl"
        assert ("--nonuniform-overlap-grad-reduce" in argv) == (run is runs[3])
    assert runs[-1]["environment"]["NU_B7_REPLAY_RANK13"] == "1"
    assert runs[3]["training_argv"][-2:] == ["--nonuniform-overlap-grad-reduce", "off"]
    assert len({run["output_dir"] for run in runs}) == 7
    assert [len(run["nodes"]) for run in runs] == [4, 8, 4, 4, 4, 4, 4]
    assert {r for s in cluster.target(64)["replicas"] for t in s["stages"]
            for r in t["ranks"]} == set(range(64)) - {13}
    for step in [s for s in plan["steps"] if "spec" in s][2:6]:
        spec = json.loads(Path(step["spec"]).read_text())
        assert spec["initial_layer_ranges"] == [[0, 9], [9, 18], [18, 27], [27, 36]]
    profile = Path(runs[3]["output_dir"]) / "measurements/nu_profile_rank7.jsonl"
    profile.parent.mkdir(parents=True)
    profile.write_text("{}")
    cluster.archive(output, "s15")
    with tarfile.open(output / "s15.tar.gz") as archive:
        assert profile.relative_to(output).as_posix() in archive.getnames()
        assert all(name.startswith("s15/") for name in archive.getnames())


@pytest.mark.parametrize("valid_retry", [True, False])
def test_reject_profile_before_done_and_retry_only_failed_repeat(tmp_path, monkeypatch, valid_retry):
    suite = cluster.Collection(SimpleNamespace(dry_run=True, only=("calibration",), output=tmp_path / "out"))
    suite.dry = False
    base = suite.root / "calibration"
    layout = base / "grid/fitting-2n-B/layout.json"
    run = base / "raw/fitting-2n-B/r2"
    trials = []

    def train(nodes, log, grid, action, path, trial, *args, **kwargs):
        assert (nodes, action, path) == (2, "worker", layout)
        assert not (run / "done").exists()
        trial.mkdir(parents=True)
        trials.append(trial)
        log.write_text("after training is done")

    def check(trial, path, nodes):
        assert not (trial / "done").exists()
        if len(trials) == 1 or not valid_retry:
            raise ValueError("expected profile iterations 3..9")

    monkeypatch.setattr(suite, "step", train)
    monkeypatch.setattr(cluster, "validate_profiles", check)
    if valid_retry:
        suite.calibration_repeat(layout, run)
        assert (run / "done").is_file()
        assert (base / "rejected/fitting-2n-B/r2/rejected.json").is_file()
        assert not (run / "rejected.json").exists()
    else:
        with pytest.raises(ValueError, match="after retry"):
            suite.calibration_repeat(layout, run)
        assert not list(base.rglob("done"))
        assert len(list(base.rglob("rejected.json"))) == 2
    assert len(set(trials)) == len(trials) == 2


def test_calibration_failure_archived_before_production(tmp_path, monkeypatch):
    parts = ("calibration", "prod32")
    suite = cluster.Collection(SimpleNamespace(dry_run=True, only=parts, output=tmp_path / "x"))
    suite.dry = False
    (suite.root / "source.json").write_text("{}")

    def reject():
        raise ValueError("invalid profiles after retry")

    monkeypatch.setattr(suite, "calibration", reject)
    monkeypatch.setattr(suite, "comparison", lambda *a: pytest.fail("production cannot use a missing library"))
    with pytest.raises(SystemExit, match="calibration"):
        cluster.run_matrix(suite, parts)
    assert (suite.root / "calibration.tar.gz.sha256").exists()


def test_stage_order_and_early_delivery(monkeypatch, tmp_path):
    parts = cluster.parse_parts("b7,c5")
    suite = cluster.Collection(SimpleNamespace(dry_run=True, only=parts, output=tmp_path / "x"))
    suite.dry = False
    assert len(suite.nodes) == 8
    (suite.root / "source.json").write_text("{}")

    def train(name, world, *args):
        if name.startswith("c5"):
            data = (suite.root / "b7.tar.gz").read_bytes()
            assert (suite.root / "b7.tar.gz.sha256").read_text().split()[0] == hashlib.sha256(data).hexdigest()
        suite.plan.append(dict(name=name))

    monkeypatch.setattr(suite, "train", train)
    cluster.run_matrix(suite, parts)
    with tarfile.open(suite.root / "c5.tar.gz") as bundle:
        assert "source.json" in bundle.getnames()
        assert "b7.tar.gz" not in bundle.getnames()
        report = json.load(bundle.extractfile("c5/collection.json"))
        assert [s["name"] for s in report["steps"]] == ["c5/32", "c5/64"]
    assert not (suite.root / "calibration").exists()


@pytest.mark.parametrize("choice", ["c5,c5", "groups,", "all,b7", "missing"])
def test_invalid_parts(choice):
    with pytest.raises(cluster.argparse.ArgumentTypeError):
        cluster.parse_parts(choice)


def test_preconnect_envelope_uses_last_group_and_first_payload():
    rows = []
    for rank in (0, 1):
        rows.extend([
            dict(rank=rank, event="fault_start", iteration=2, wall_ns=99+rank),
            dict(rank=rank, event="training_groups_end", iteration=2, wall_ns=200+rank),
            dict(rank=rank, event="preconnect_plan", iteration=3, edge_count=1),
            dict(rank=rank, event="preconnect_edge", iteration=3, source=0, target=1,
                 start_ns=15, end_ns=17, start_wall_ns=211+rank, round=0),
            dict(rank=rank, event="transfer_end", iteration=2, launch_wall_ns=230+rank,
                 wall_ns=250-rank, duration_s=1e-8),
        ])
    data = summarize(rows, 2)
    assert data["last_group_rank"] == data["first_completion_rank"] == 1
    assert data["first_launch_rank"] == 0
    assert data["groups_to_first_launch_s"] == 29e-9
    assert data["groups_to_first_completion_s"] == 48e-9
    assert data["plan_verified"]
    assert data["rounds"] == [dict(round=0, pairs=1, start_wall_ns=211,
                                   wall_span_s=3e-9, slowest_endpoint_s=2e-9)]
    with pytest.raises(ValueError, match="incomplete"):
        summarize(rows[:8] + rows[-1:], 2)
    rows[-2]["round"] = 1
    with pytest.raises(ValueError, match="disagree"):
        summarize(rows, 2)


def test_step_inherits_empty_stdin(monkeypatch, tmp_path):
    suite = cluster.Collection(type("Args", (), dict(dry_run=True, only=("s15",), output=tmp_path / "x")))
    suite.dry = False
    calls = []
    def launch(argv, **kw):
        calls.append((argv, kw))
        return SimpleNamespace(wait=lambda timeout: 0, poll=lambda: 0, returncode=0)

    monkeypatch.setattr(subprocess, "Popen", launch)
    cleanup = []
    monkeypatch.setattr(cluster.launcher, "verify_cleanup", lambda *args: cleanup.append(args))
    suite.step(2, tmp_path / "log", "torchrun", "test.py")
    assert f"SOFT_STORE_ENDPOINT={tmp_path / 'log.rdzv.json'}" in calls[0][0]
    assert cleanup[0][1:] == (tmp_path / "log.rdzv.json", True)
    assert len(cleanup[0][0]) == 2
    assert calls[0][0][0] == "srun"
    assert calls[0][1]["stdin"] == subprocess.DEVNULL
    assert calls[0][1]["start_new_session"]


def test_abort_collection_on_missing_exit_receipts(monkeypatch, tmp_path):
    suite = cluster.Collection(type("Args", (), dict(dry_run=True, only=("prod32",), output=tmp_path / "x")))
    def failed_cleanup(*args):
        raise cluster.launcher.CleanupError("unconfirmed")
    monkeypatch.setattr(suite, "comparison", failed_cleanup)
    with pytest.raises(cluster.launcher.CleanupError, match="unconfirmed"):
        cluster.run_matrix(suite, ("prod32", "prod64"))
    assert list(suite.failures) == ["prod32/auto"]


def test_fresh_and_space(monkeypatch, tmp_path):
    monkeypatch.setattr(cluster, "RUNS", tmp_path)
    monkeypatch.setattr(cluster.shutil, "disk_usage", lambda _: SimpleNamespace(free=200_000_000_000))
    root = tmp_path / "b4"
    assert cluster.new_output(root, False) == root.resolve()
    with pytest.raises(ValueError):
        cluster.new_output(tmp_path.parent / "outside", False)
    for suffix in (".tar.gz.sha256", ".tar.gz", ""):
        item = root.with_name(root.name + suffix)
        item.touch()
        with pytest.raises(FileExistsError):
            cluster.new_output(root, False)
        item.unlink()
    monkeypatch.setattr(cluster.shutil, "disk_usage", lambda _: SimpleNamespace(free=199_999_999_999))
    with pytest.raises(ValueError, match="200 GB"):
        cluster.new_output(root, False)


@pytest.mark.parametrize("only", [("t0-14b",), ("chain",)])
def test_soft_chain_space_excludes_checkpoint_stages(monkeypatch, tmp_path, only):
    monkeypatch.setattr(cluster, "RUNS", tmp_path)
    disk = SimpleNamespace(free=30_000_000_000)
    monkeypatch.setattr(cluster.shutil, "disk_usage", lambda _: disk)
    out = tmp_path / "run"
    assert cluster.new_output(out, False, only=only) == out.resolve()
    disk.free -= 1
    with pytest.raises(ValueError, match="30 GB"):
        cluster.new_output(out, False, only=only)
    disk.free = 100_000_000_000
    with pytest.raises(ValueError, match="200 GB"):
        cluster.new_output(out, False, only=("s15",))


def test_rank_timers(tmp_path):
    log = tmp_path / "attempts/0/ranks/rank-1.log"
    log.parent.mkdir(parents=True)
    log.write_text("times across ranks (ms):\n  backward-compute:\n     rank  0: 13.56\n")
    with pytest.raises(ValueError, match="backward-compute"):
        cluster.verify_rank_timers(tmp_path, 2)
    log.write_text(log.read_text() + "     rank  1: 14.67\n")
    cluster.verify_rank_timers(tmp_path, 2)
