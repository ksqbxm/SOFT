"""Exercise the new admission checks, allocation plan and per-rank P3 report without GPUs."""

import hashlib
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.e2e_eval import config
from experiments.e2e_eval.dp_exposure import exposure, validate_dp_sync
from scripts import batch4_cluster as cluster
from scripts.chain_stages import (GIB, _publish_t0, failure_excerpt,
                                  memory_report)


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


@pytest.mark.parametrize("model", ["8b", "32b"])
@pytest.mark.parametrize("world", [64, 128, 256])
def test_t0_model_controls(tmp_path, model, world):
    from experiments.e2e_eval import shared_samples

    part = "t0-" + model
    tp, dp = 4, world // 32
    suite = cluster.Collection(SimpleNamespace(dry_run=True, output=tmp_path / part, only=(part,),
                                               world_size=world, build_missing_index=True))
    cluster.dataset_preflight(suite, (part,))
    cluster.run_matrix(suite, (part,))
    preflight, run = suite.plan
    assert len(suite.nodes) == world // 8 and preflight["argv"][-1].endswith("dataset_helpers.py")
    path = Path(run["spec"])
    spec = config.read_json(path)
    args = run["result"]["training_argv"]
    assert spec["model"] == dict(config.MODELS[model], tp=tp, pp=8)
    assert spec["model_name"] == model and spec["gbs"] == 4 * world and spec["train_iters"] == 20
    assert shared_samples.applies(spec)
    assert not shared_samples.applies(dict(spec, gbs=4 * world + 1))
    assert shared_samples.applies(dict(spec, mode="chain", case_id=config.CONTROL_PATH[world]))
    assert not shared_samples.applies(dict(spec, mode="chain", case_id="B-11"))
    assert shared_samples.applies(dict(spec, mode="chain", case_id=f"S{world//8}"))
    expected_env = dict(config.ENV, NCCL_MAX_NCHANNELS="16") if world == 256 else config.ENV
    assert spec["env"] == expected_env
    assert run["result"]["environment"].get("NCCL_MAX_NCHANNELS") == expected_env.get("NCCL_MAX_NCHANNELS")
    assert spec["contract"]["padded_vocab_size"] == 152576
    assert not any("profil" in x or "timing" in x or "elastic-config" in x for x in args)
    assert not spec["faults"] and not spec["checkpoint_interval"] and "--save" not in args
    replicas = config.read_json(path.with_name("layout.json"))["replicas"]
    assert len(replicas) == dp and all(r["num_microbatches"] == 128 for r in replicas)
    assert replicas[0]["stages"][-1]["layers"][1] == config.MODELS[model]["layers"]
    for key, value in (("make-vocab-size-divisible-by", str(1024 // tp)), ("lr-decay-iters", str(config.LR_DECAY_ITERS[world])),
                       ("nonuniform-overlap-grad-reduce", "off"), ("recompute-granularity", "full")):
        assert args[args.index("--" + key) + 1] == value
    for change in (dict(world_size=32), dict(model_name="14b"), dict(recompute=False), dict(faults=[1])):
        with pytest.raises(ValueError):
            config.validate_spec(dict(spec, **change))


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
                       ("global-batch-size", "1024"), ("train-iters", "20"), ("recompute-granularity", "full"),
                       ("tensor-model-parallel-size", "4"), ("pipeline-model-parallel-size", "8"),
                       ("make-vocab-size-divisible-by", "256"),
                       ("recovery-calibration-mode", "build"), ("nonuniform-overlap-grad-reduce", "off")):
        assert args[args.index("--" + key) + 1] == value
    assert not any("profil" in x or "timing" in x or "elastic-config" in x for x in args)
    replicas = config.read_json(Path(trial["spec"]).with_name("layout.json"))["replicas"]
    assert len(replicas) == 8 and all(r["num_microbatches"] == 128 for r in replicas)
    assert spec["contract"]["padded_vocab_size"] == 152576
    assert spec["contract"]["rank_mapping"] == [[r // 32, r // 4 % 8, r % 4] for r in range(256)]
    assert spec["contract"]["initial_layout"]["replicas"] == replicas
    assert spec["execution_contract_digest"] == config.digest(spec["contract"])
    with pytest.raises(ValueError):
        config.validate_train_argv(spec, args + ["--padded-vocab-size", "152064"])
    for override in (dict(faults=[1]), dict(model_name="32b"), dict(recovery_calibration_mode="require")):
        with pytest.raises(ValueError):
            config.validate_spec(dict(spec, **override))


@pytest.mark.parametrize("mode,world", [
    ("p3-pp8", 256), ("t0-14b", 256), ("t0-8b", 64), ("t0-32b", 64), ("t0-8b", 128), ("t0-32b", 128), ("t0-8b", 256), ("t0-32b", 256),
])
def test_p3_memory_requires_all_ranks_and_steps(tmp_path, mode, world):
    folder = tmp_path / "measurements"
    t0 = mode in config.T0_MODELS
    model = config.T0_MODELS.get(mode, "32b")
    gbs = 4 * world if t0 else 128
    spec = dict(mode=mode, gbs=gbs, config_id="p3", world_size=world, train_iters=20)
    if t0:
        raw = config.layout(config.model_preset(model, world, mode), world, gbs=gbs)
        contract = dict(padded_vocab_size=152576, rank_mapping=config.rank_mapping(raw, world), initial_layout=raw)
        spec.update(contract=contract, execution_contract_digest=config.digest(contract), workload_id="b" * 64)
        config.write_json(tmp_path / "provenance.json", dict(source=dict(commit="a"*40, dirty=False)))
        batches = [[[i, 2048, "sample"] for i in range(start, start + 128)] for start in range(0, gbs * 20, 128)]
        config.write_json(tmp_path / "shared_samples.json",
                          dict(cache_sha256="c"*64, batch_sha256=[config.digest(batch) for batch in batches]))
    config.write_json(tmp_path / "spec.json", spec)
    config.write_json(folder / "measurements.json", dict(status="ok", config_id="p3", overlap_grad_reduce=False))
    with (folder / "events.jsonl").open("w") as stream:
        for rank in range(world):
            def emit(kind, **kw):
                print(json.dumps(dict(event=kind, attempt=0, rank=rank, **kw)), file=stream)
            emit("runtime", memory_bytes=64*GIB, hostname=str(rank//8), physical_rank=rank, local_device=rank%8)
            emit("train_ready", setup_peak_allocated_bytes=4*GIB, setup_peak_reserved_bytes=36*GIB)
            for step in range(1, 21):
                extra = {}
                if t0:
                    sync = dict(ready_s=.5 if rank == 5 else .25, done_s=.75 if rank == 9 else .625,
                                grad_bytes=2048 if rank == 0 else 1024)
                    extra.update(rank_location=contract["rank_mapping"][rank], padded_vocab_size=152576,
                                 dp_sync=sync, learning_rate=1e-5, loss=2.5 if rank % 32 >= 28 else None,
                                 samples=batches[(world // 32) * (step - 1) + rank // 32] if rank % 32 == 0 else [])
                heavy = rank == world - 12 and (not t0 or step == 1)
                emit("commit", iteration=step, skipped=False, recovery=False, consumed_samples=gbs*step,
                     interval_start_s=step*(step-1)//2, interval_end_s=step*(step+1)//2, commit_interval_s=step,
                     wall_ns=step*2000000000, peak_allocated_bytes=(31 if heavy else 24)*GIB,
                     peak_reserved_bytes=36*GIB, **extra)
    result = memory_report(tmp_path)
    if t0:
        assert result["model"] == model and result["median_s"] == 12 and result["cv"] > 0
        assert len(result["intervals"]) == 20 and (folder / "t0.json").is_file()
        assert result["cards"][0]["reserved_headroom_36_gib"] == 0
        assert result["windows"]["from_2"]["peak"]["max_allocated_bytes"] == 24*GIB
        assert result["windows"]["all"]["median_s"] == 10.5
        _publish_t0(tmp_path, spec, result)
        m1 = config.read_json(tmp_path / "m1.json")
        assert m1["median_s"] == 11 and m1["lower_s"] == pytest.approx(10.45)
        assert m1["upper_s"] == pytest.approx(11.55)
        assert config.read_json(tmp_path / "layout.json") == raw
        assert config.read_json(tmp_path / "rank_mapping.json") == contract["rank_mapping"]
        for line in (tmp_path / "SHA256SUMS").read_text().splitlines():
            checksum, name = line.split()
            assert checksum == hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
        record = validate_dp_sync(config.read_json(tmp_path / "dp_sync.json"), world, model=model)
        assert record["max_grad_bytes"] == 2048 and record["mean_grad_bytes"] == 1024 + 1024 / world
        dp = world // 32
        assert record["dp"] == dp and record["gbs"] == gbs
        assert record["exposed_s"] == .25 and record["bandwidth_bytes_per_s"] == 2048 * 2 * (dp - 1) / dp / .25
        if model == "14b":
            assert result["sync14_dp2_check"]["predicted_s"] == 3694469120 / record["bandwidth_bytes_per_s"]
        else:
            assert "sync14_dp2_check" not in result
            with pytest.raises(ValueError, match="execution contract"):
                validate_dp_sync(record, model="14b")
        for override in [dict(samples=record["samples"][1:]), dict(bandwidth_bytes_per_s=1),
                         dict(padded_vocab_size=152064), dict(commit=""), dict(rank_mapping=[])]:
            with pytest.raises(ValueError):
                validate_dp_sync(dict(record, **override), model=model)
    assert len(result["cards"]) == world and result["peak_rank"] == world - 12
    assert result["headroom_30_6_gib"] == pytest.approx(-.4)
    assert result["headroom_36_gib"] == 5 and result["samples"] == 20 * gbs
    path = folder / "events.jsonl"
    path.write_text("\n".join(path.read_text().splitlines()[:-1]))
    with pytest.raises(ValueError, match=f"rank {world - 1}"):
        memory_report(tmp_path)


@pytest.mark.parametrize("world", [64, 128, 256])
def test_t4_dp_exposure_against_t0(world):
    commits = {i: {r: dict(dp_sync=dict(ready_s=1, done_s=1.25 if i >= 4 else 2, grad_bytes=500))
                   for r in range(world)} for i in range(1, 21)}
    result = exposure(commits, world, bandwidth=2000)
    dp = world // 32
    assert result["exposed_s"] == .25
    assert result["predicted_s"] == 500*2*(dp-1)/dp/2000
    assert result["relative_error"] == result["predicted_s"]/.25-1
    commits[3][1]["dp_sync"]["grad_bytes"] = 1
    with pytest.raises(ValueError, match="bytes changed"):
        exposure(commits, world, bandwidth=2000)
    del commits[3][1]
    with pytest.raises(ValueError, match="rank evidence"):
        exposure(commits, world, bandwidth=2000)


def test_first_allocation_skips_only_busy_nodes():
    candidates = sorted(cluster.preflight.BLACKLIST)[:2]
    output = f"{candidates[0]} TRUE_IDLE\n{candidates[1]} BUSY"
    assert cluster.preflight.idle_nodes(output, candidates, 1, excluded=()) == candidates[:1]


def test_excerpt_keeps_primary_rank_despite_shutdown_noise(tmp_path):
    for rank in range(12):
        (tmp_path / f"rank-{rank}.log").write_text("Traceback: remote peer closed\n")
    (tmp_path / "rank-120.log").write_text("Failed to CUDA calloc 2818048 bytes\n" + "noise\n" * 90)
    (tmp_path / "rank-114.log").write_text("ib_plugin.c:998 -> 6\n")
    failure_excerpt(tmp_path)
    rows = json.loads((tmp_path / "failure_excerpt.json").read_text())
    assert len(rows) == 8 and "2818048" in rows[0]["tail"] and "ib_plugin.c" in rows[1]["tail"]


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
