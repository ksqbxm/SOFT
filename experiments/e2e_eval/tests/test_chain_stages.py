"""Exercise the new admission checks, allocation plan and per-rank P3 report without GPUs."""

import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.e2e_eval import config
from scripts import batch4_cluster as cluster
from scripts.chain_stages import GIB, failure_excerpt, memory_report


def test_controller_matrix(tmp_path):
    parts = ("node0-check", "cal14", "t3-14b", "p3-cpu", "p3-pp4", "p3-pp8")
    suite = cluster.Collection(SimpleNamespace(
        dry_run=True, output=tmp_path / "plan", only=parts, calibration_root=None, node0_verified=None,
        build_missing_index=True))
    cluster.dataset_preflight(suite, parts)
    cluster.run_matrix(suite, parts)
    assert len(suite.nodes) == 32
    commands = [row["argv"] for row in suite.plan if "argv" in row]
    assert all(row[0] == "srun" for row in commands)
    assert sum("worker" in row and "scripts/e1_grid.py" in row and "--iters" in row for row in commands) == 9
    assert any("--hidden-size" in row and "5120" in row and "20" in row for row in commands)
    planner = [row for row in commands if "experiments.e2e_eval.chain_planner" in row]
    assert len(planner) == 2
    assert str(suite.root / "node0-check/verified.json") in planner[0]
    assert str(suite.root / "cal14/library") in planner[0]
    assert all("CUDA_VISIBLE_DEVICES=" in row and "--gres=none" in row for row in planner)
    for pp, row in zip((4, 8), suite.plan[-2:]):
        args = row["result"]["training_argv"]
        spec = config.read_json(row["spec"])
        assert spec["gbs"] == 128 and spec["train_iters"] == 20 and not spec["faults"]
        assert args[args.index("--nonuniform-overlap-grad-reduce")+1] == "off"
        assert not any("profil" in token or "timing" in token for token in args)
        assert spec["env"]["TORCH_COMPILE_DISABLE"] == "1"
        assert spec["env"]["NU_PREALLOC_VRAM_GB"] == "36"
        replicas = config.read_json(Path(row["spec"]).with_name("layout.json"))["replicas"]
        assert len(replicas) == 32 // pp
        assert all(len(rep["stages"]) == pp and rep["num_microbatches"] == pp * 4 for rep in replicas)
        for override in (dict(faults=[{"event_id": 0}]), dict(gbs=64), dict(diagnostic=True),
                         dict(model_name="14b"), dict(overlap_grad_reduce=True), dict(train_iters=19)):
            with pytest.raises(ValueError):
                config.validate_spec(dict(spec, **override))
        with pytest.raises(ValueError):
            config.validate_train_argv(spec, args + ["--timing-log-level", "2"])


def test_t0_14b_plan(tmp_path):
    parts = ("t0-14b",)
    suite = cluster.Collection(SimpleNamespace(dry_run=True, output=tmp_path / "preview", only=parts,
                                               build_missing_index=True))
    cluster.dataset_preflight(suite, parts)
    cluster.run_matrix(suite, parts)
    preflight, trial = suite.plan
    assert preflight["argv"][-1].endswith("dataset_helpers.py") and len(suite.nodes) == 32
    spec = config.read_json(Path(trial["spec"]))
    args = trial["result"]["training_argv"]
    assert spec["model_name"] == "14b" and not spec["faults"]
    assert spec["env"]["NU_PREALLOC_VRAM_GB"] == "36" and spec["env"]["TORCH_COMPILE_DISABLE"] == "1"
    for key, value in (("num-layers", "40"), ("seq-length", "2048"), ("micro-batch-size", "1"),
                       ("global-batch-size", "128"), ("train-iters", "20"), ("recompute-granularity", "full"),
                       ("tensor-model-parallel-size", "8"), ("pipeline-model-parallel-size", "4"),
                       ("recovery-calibration-mode", "build"), ("nonuniform-overlap-grad-reduce", "off")):
        assert args[args.index("--" + key) + 1] == value
    assert not any("profil" in x or "timing" in x or "elastic-config" in x for x in args)
    replicas = config.read_json(Path(trial["spec"]).with_name("layout.json"))["replicas"]
    assert len(replicas) == 8 and all(r["num_microbatches"] == 16 for r in replicas)
    for override in (dict(faults=[1]), dict(model_name="32b"), dict(recovery_calibration_mode="require")):
        with pytest.raises(ValueError):
            config.validate_spec(dict(spec, **override))


@pytest.mark.parametrize("mode", ["p3-pp8", "t0-14b"])
def test_p3_memory_requires_all_ranks_and_steps(tmp_path, mode):
    folder = tmp_path / "measurements"
    config.write_json(tmp_path / "spec.json", dict(mode=mode, config_id="p3"))
    config.write_json(folder / "measurements.json", dict(status="ok", config_id="p3", overlap_grad_reduce=False))
    with (folder / "events.jsonl").open("w") as stream:
        for rank in range(256):
            def emit(kind, **kw):
                print(json.dumps(dict(event=kind, attempt=0, rank=rank, **kw)), file=stream)
            emit("runtime", memory_bytes=64*GIB, hostname=str(rank//8), physical_rank=rank, local_device=rank%8)
            emit("train_ready", setup_peak_allocated_bytes=4*GIB, setup_peak_reserved_bytes=36*GIB)
            for step in range(1, 21):
                emit("commit", iteration=step, skipped=False, recovery=False, consumed_samples=128*step,
                     interval_start_s=step * 2, interval_end_s=step * 2 + 2, commit_interval_s=2,
                     wall_ns=step * 2000000000, peak_allocated_bytes=(31 if rank == 244 else 24)*GIB, peak_reserved_bytes=36*GIB)
    result = memory_report(tmp_path)
    if mode == "t0-14b":
        assert result["model"] == "14b" and result["median_s"] == 2 and result["cv"] == 0
        assert len(result["intervals"]) == 20 and (folder / "t0.json").is_file()
        assert result["cards"][0]["reserved_headroom_36_gib"] == 0
    assert len(result["cards"]) == 256 and result["peak_rank"] == 244
    assert result["headroom_30_6_gib"] == pytest.approx(-.4)
    assert result["headroom_36_gib"] == 5 and result["samples"] == 2560
    path = folder / "events.jsonl"
    path.write_text("\n".join(path.read_text().splitlines()[:-1]))
    with pytest.raises(ValueError, match="rank 255"):
        memory_report(tmp_path)


def test_first_allocation_skips_only_busy_nodes():
    candidates = sorted(cluster.preflight.BLACKLIST)[:2]
    output = f"{candidates[0]} TRUE_IDLE\n{candidates[1]} BUSY"
    assert cluster.preflight.idle_nodes(output, candidates, 1, excluded=()) == candidates[:1]


def test_failed_archive_preserves_excerpt_only(tmp_path):
    part = tmp_path / "p3-pp4"
    path = part / "attempts/0/ranks/rank-98.log"
    path.parent.mkdir(parents=True)
    path.write_text("noise\n"*70 + "RuntimeError: out of memory\n")
    failure_excerpt(part)
    cluster.archive(tmp_path, part.name)
    with tarfile.open(tmp_path / "p3-pp4.tar.gz") as package:
        assert not any(name.endswith(".log") for name in package.getnames())
        row, = json.load(package.extractfile("p3-pp4/failure_excerpt.json"))
        assert "rank-98" in row["log"] and "out of memory" in row["tail"]
        assert len(row["tail"].splitlines()) <= 60


def test_chain_budget_and_node0_require_evidence(monkeypatch):
    from megatron.core.nonuniform_parallel_recovery_policy import \
        validate_fault_schedule

    from hcu_megatron.features_manager.nonuniform import \
        nonuniform_recovery_engine as engine

    monkeypatch.setattr(engine, "_recovery_hbm_bytes_per_gpu", lambda: 36 * GIB)
    assert engine._planner_hbm_limit({"model_name": "14b"}) == 30.6 * GIB
    assert engine._planner_hbm_limit({}) == 36 * GIB
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "test")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    for rank, verified, accepted in ((0, True, False), (7, False, False), (7, True, True)):
        event = SimpleNamespace(iteration=8, kill_ranks=(rank,))
        opts = dict(iterations_to_skip=(), eval_interval=None, eval_iters=0, verified_agent_store=verified)
        if accepted:
            validate_fault_schedule((event,), **opts)
        else:
            with pytest.raises(ValueError):
                validate_fault_schedule((event,), **opts)


def test_selected_prediction_and_observed_window():
    from parse_logs import planner_observations

    selected = dict(target={"replicas": [{"stages": [{"ranks": [0, 2]}]}]},
                    predicted_step_s=2.2, predicted_peak_bytes=24 * GIB)
    commits = [dict(iteration=i, commit_interval_s=t, batch_verified=True, replay=False, recovery=i == 21)
               for i, t in enumerate([20, 7, 6, 2, 1, 2, 2, 3], 21)]
    events = [dict(event="commit", iteration=23, rank=i, peak_allocated_bytes=(25+i)*GIB) for i in (0, 2)]
    result = planner_observations({"selected": selected}, commits, events, 20, 28, [0, 2])
    assert result["peak_rank"] == 2 and result["observed_step_s"] == 2
    assert result["step_relative_error"] == pytest.approx(.1)
    assert result["headroom_30_6_gib"] == pytest.approx(3.6)
    with pytest.raises(ValueError):
        planner_observations({"selected": selected}, commits, events[:1], 20, 28, [0, 2])


def test_t0_all_twenty_intervals_include_startup():
    from parse_logs import measured_stages

    rows = [dict(iteration=i, batch_verified=True, replay=False, recovery=False, commit_interval_s=i,
                 duration_s=i, effective_tokens=128*2048) for i in range(1, 21)]
    spec = dict(mode="t0-14b", train_iters=20, faults=[], gbs=128)
    report, = measured_stages(spec, rows, [], [])
    assert report["t_s"] == 10.5 and report["window_iterations"] == list(range(1, 21))
