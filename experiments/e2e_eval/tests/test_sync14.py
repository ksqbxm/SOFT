"""CPU-only safety and recovery of a known cross-layout increment."""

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
