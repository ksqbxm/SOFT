"""CPU-only safety and recovery of a known cross-layout increment."""

import hashlib
from types import SimpleNamespace

import pytest

from experiments.e2e_eval import chain_planner as cp
from experiments.e2e_eval.config import digest, read_json, write_json
from experiments.e2e_eval.tests.test_chain_planner import _library
from scripts import batch4_cluster as cluster
from scripts import sync14_probe as probe


def test_sync14_matrix(tmp_path):
    parts = ("sync14",)
    suite = cluster.Collection(SimpleNamespace(
        dry_run=True, output=tmp_path / "preview", only=parts,
        calibration_root=tmp_path / "original", build_missing_index=True))
    cluster.dataset_preflight(suite, parts)
    cluster.run_matrix(suite, parts)
    commands = [item["argv"] for item in suite.plan]
    assert [row[-1] for row in commands[:2]] == ["sync14-check", "sync14-fit"]
    assert all("scripts/cpu_import_smoke.py" in row and "--gres=none" in row for row in commands[:2])
    commands = commands[2:]
    assert len(commands) == 9 and not suite.failures
    assert commands[0][-1].endswith("dataset_helpers.py")
    assert all("--gres=none" in commands[i] for i in (1, -1))
    for argv, (name, repeat) in zip(commands[2:-1], probe.RUNS, strict=True):
        run = suite.root / "sync14" / "raw" / name / f"r{repeat}"
        assert argv[0] == "srun" and "torchrun" in argv and argv[argv.index("-N") + 1] == "4"
        assert "LAUNCH_BACKEND=torchrun" in argv and "SOFT_INDEX_CACHE_POLICY=build" in argv
        assert "--nonuniform-parallel-profile-timers" not in argv and "--timing-log-level" not in argv
        for key, expected in (("global-batch-size", "32"), ("train-iters", "10"), ("num-layers", "40"),
                              ("nonuniform-overlap-grad-reduce", "off"), ("recompute-granularity", "full"),
                              ("recovery-calibration-root", str(suite.library)),
                              ("nonuniform-parallel-layout", str(run / "layout.json"))):
            assert argv[argv.index("--" + key) + 1] == expected
        layout = cp.NonuniformParallelLayout.from_dict(read_json(run / "layout.json"))
        assert set(layout.active_ranks) == set(range(32))
        control, experiment = layout.replicas
        assert control.num_microbatches == experiment.num_microbatches == 16
        assert control.stages[0].tp_ranks[0] == 0
        assert [s.tp_size for s in control.stages] == [8, 8]
        assert {s.tp_size for s in experiment.stages} == ({8} if name == "control" else {1, 2, 4, 8})
        assert all(len({r // 8 for r in s.tp_ranks}) == 1 for s in experiment.stages)
        args = cp.model_args("14b", 600)
        assert cp._memory(layout, cp.engine._memory_estimator(args, layout, {}), 30.6)["headroom_gib"] >= 1


def runs(out, base, holdout=.38, narrow=.24):
    for name, repeat in probe.RUNS:
        run = out / "raw" / name / f"r{repeat}"
        layout = probe.layout(name)
        write_json(run / "layout.json", layout)
        duration = dict(control=.10, narrow=narrow, holdout=holdout)[name]
        for rank in range(32):
            # Rank 1 finishes last. Rank 0 is last to enter. Waiting for the late
            # rank must not be billed to the synchronization model.
            steps = [dict(step=i, samples=i*32, ready_s=1 if rank == 0 else .5,
                          done_s=1 + duration - (.02 if rank != 1 else 0),
                          step_s=1.9 + duration + (20 if i <= 3 else 0)) for i in range(1, 11)]
            write_json(run / f"rank-{rank}.json", dict(rank=rank, steps=steps, base_digest=digest(base),
                                                       layout=digest(layout)))


def test_sync14_fit_and_readback(tmp_path, monkeypatch):
    path = _library(tmp_path / "input", monkeypatch)
    monkeypatch.setenv("DTK_VERSION", "test")
    base = read_json(path)
    bandwidths = []
    for i, held in enumerate((.32, .48)):
        out = tmp_path / str(i)
        runs(out, base, holdout=held)
        probe.fit(out, path.parent)
        data = cp.load_library(out / "library")
        assert data["sync_probe"]["base_digest"] == digest(base)
        assert data["provenance"]["cross_layout_sync"] == "measured_14b_dp2"
        assert data["provenance"]["dp_gradient_sync"] == "prior"
        report = read_json(out / "report.json")
        assert report["status"] == "ok"
        dp = report["dp_control"]
        assert dp["repeats_s"] == pytest.approx([.10, .10])
        assert dp["exposed_s"] == pytest.approx(.10) and dp["prior_s"] == 0
        assert dp["prior_minus_observed_s"] == pytest.approx(-.10) and dp["relative_error"] == -1
        narrow = report["summary"]["narrow"]
        assert narrow["exposed_delta_s"] == pytest.approx(.14)
        assert narrow["step_delta_s"] == pytest.approx(.14)
        assert narrow["fitted"]["cross_layout_sync_s"] == pytest.approx(.14)
        for row in report["summary"].values():
            assert row["fitted"]["baseline_sync_s"] == pytest.approx(.10)
        assert report["summary"]["holdout"]["exposed_delta_s"] == pytest.approx(held - .1)
        assert report["runs"]["narrow"][0]["steps"][4]["slowest_local_s"] == pytest.approx(.74)
        bandwidths.append(data["comm"]["gradient_bytes_per_s"])
    assert bandwidths[0] == bandwidths[1] and read_json(path) == base


def test_sync14_rejects_mismatch_incomplete_or_nonpositive(tmp_path, monkeypatch):
    path = _library(tmp_path / "input", monkeypatch)
    with pytest.raises(ValueError, match="hardware"):
        probe.base_data(path.parent)
    monkeypatch.setenv("DTK_VERSION", "test")
    out = tmp_path / "fit"
    runs(out, read_json(path), narrow=.09)
    with pytest.raises(ValueError, match="unidentifiable"):
        probe.fit(out, path.parent)
    assert read_json(out / "report.json")["status"] == "unfitted"
    assert read_json(out / "report.json")["dp_control"]["exposed_s"] == pytest.approx(.10)
    run = out / "raw/narrow/r2"
    file = run / "rank-31.json"
    row = read_json(file)
    row["steps"].pop()
    write_json(file, row)
    with pytest.raises(ValueError, match="rank 31"):
        probe.fit(out, path.parent)
    assert not (out / "library").exists()


def test_resume_reads_only_completed_pair(tmp_path, monkeypatch):
    library = _library(tmp_path / "library", monkeypatch)
    old = tmp_path / "old" / "sync14"
    runs(old, read_json(library))
    write_json(old.parent / "source.json", {"source": {"commit": "fa9c207"}})
    # Stale holdout and r2 evidence must never be accepted.
    for name, repeat in probe.RUNS[2:]:
        write_json(old / "raw" / name / f"r{repeat}/rank-0.json", {})
    before = {p: p.read_bytes() for p in old.rglob("*.json")}

    suite = cluster.Collection(SimpleNamespace(
        dry_run=True, output=tmp_path / "resume", only=("sync14",), calibration_root=library.parent))
    suite.resume_sync14 = old.parent
    probe.collect(suite)
    out = suite.root / "sync14"
    commands = [item["argv"] for item in suite.plan]
    assert [cmd[cmd.index("worker", cmd.index("torchrun")) + 1] for cmd in commands if "torchrun" in cmd] == [
        str(out / "raw" / name / f"r{repeat}") for name, repeat in probe.RUNS[2:]]
    assert "fit" in commands[-1]
    note = read_json(out / "reused.json")
    assert note["source"] == str(old.resolve()) and note["base_digest"] == digest(read_json(library))
    assert len(note["sha256"]) == 66
    for name, sha in note["sha256"].items():
        assert sha == hashlib.sha256(before[old / name]).hexdigest()
        assert (out / name).read_bytes() == before[old / name]
    assert not list(out.glob("raw/*/r2/rank-*.json"))
    assert not list(out.glob("raw/holdout/r1/rank-*.json"))
    assert before == {p: p.read_bytes() for p in old.rglob("*.json")}


@pytest.mark.parametrize("bad", ["library", "layout", "step", "rank"])
def test_resume_rejects_bad_pair_before_training(tmp_path, monkeypatch, bad):
    path = _library(tmp_path / "library", monkeypatch)
    old = tmp_path / "old" / "sync14"
    runs(old, {} if bad == "library" else read_json(path))
    rank = old / "raw/narrow/r1/rank-31.json"
    row = read_json(rank)
    if bad == "step":
        row["steps"][4]["samples"] -= 1
    elif bad == "rank":
        row["rank"] = 30
    elif bad == "layout":
        row["layout"] = digest(probe.layout("holdout"))
    write_json(rank, row)
    suite = cluster.Collection(SimpleNamespace(
        dry_run=True, output=tmp_path / "resume", only=("sync14",), calibration_root=path.parent))
    suite.resume_sync14 = old
    with pytest.raises(ValueError, match="library|rank 31|step 5"):
        probe.collect(suite)
    assert all("torchrun" not in item["argv"] for item in suite.plan)


def test_overlap_probe_only_two_runs_and_paired_report(tmp_path, monkeypatch):
    path = _library(tmp_path / "library", monkeypatch)
    monkeypatch.setenv("DTK_VERSION", "test")
    off = tmp_path / "old" / "sync14"
    runs(off, read_json(path))
    probe.fit(off, path.parent)
    before = {p: p.read_bytes() for p in off.rglob("*.json")}
    suite = cluster.Collection(SimpleNamespace(
        dry_run=True, output=tmp_path / "new", only=("sync14",),
        calibration_root=path.parent, overlap_control=off.parent))
    probe.collect(suite)
    commands = [item["argv"] for item in suite.plan]
    assert len(commands) == 3 and commands[0][-2] == "check"
    out = suite.root / "sync14"
    for argv, (name, _) in zip(commands[1:], probe.REUSE, strict=True):
        run = out / "raw" / name / "r1"
        assert argv[argv.index("-N") + 1] == "4" and argv[argv.index("worker", argv.index("torchrun")) + 1] == str(run)
        assert "--overlap-grad-reduce" in argv and "--nonuniform-overlap-grad-reduce" not in argv
        assert "--timing-log-level" not in argv and "--nonuniform-parallel-profile-timers" not in argv
        assert read_json(run / "layout.json") == probe.layout(name)
        for rank in range(32):
            row = read_json(off / "raw" / name / f"r1/rank-{rank}.json")
            row["overlap_grad_reduce"] = True
            for e in row["steps"]:
                e.update(windows_before_finalize=0 if e["step"] == 1 else 3, windows_total=4)
                # Simulate a shorter tail but a slower whole step under overlap.
                e["done_s"] -= .05
                e["step_s"] += .02
            write_json(run / f"rank-{rank}.json", row)
    suite.dry = False
    suite.step = lambda *a, **kw: None
    probe.collect(suite)
    report = read_json(out / "report.json")
    assert report["window"] == list(range(4, 11))
    assert report["runs"]["narrow"]["steps"][3]["ranks_dispatching_early"] == 32
    for name in ("control", "narrow"):
        row = report["summary"][name]
        assert row["on_minus_off_median"] == pytest.approx(dict(step_s=.02, exposed_s=-.05))
        assert row["on_minus_off_r1"] == row["on_minus_off_median"]
    assert before == {p: p.read_bytes() for p in off.rglob("*.json")}
    assert not (out / "library").exists()
    with pytest.raises(ValueError, match="rank 0"):
        probe.summarize(run, name)
    for r in range(32):
        path = run / f"rank-{r}.json"
        row = read_json(path)
        row["steps"][3]["windows_before_finalize"] = 0
        write_json(path, row)
    probe.collect(suite)
    assert read_json(out / "report.json")["summary"][name]["no_early_dispatch_steps"] == [4]
