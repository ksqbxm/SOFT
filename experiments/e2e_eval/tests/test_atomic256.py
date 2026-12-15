"""CPU gates for the atomic256 protocol. All observations are synthetic."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atomic_checkpoint import producer_receipt, publish_snapshot, verify_snapshot
from atomic_projection import continuous, monotonicity, timed_projection
from baseline_contract import validate_import
from config import ATOMIC, generate, read_json, snapshot_dir, train_argv, validate_spec, write_json
from eval import main
from launcher import run_spec
from parse_logs import parse_run
from preflight import allocation, idle_nodes
from test_e2e_eval import write_generation
from validate_contract import CONTRACT, validate_document


def test_soft_14b_single_gpu_gate(tmp_path):
    manifest = read_json(
        generate(tmp_path, 256, 1, ATOMIC, models=("14b",), methods=("soft",), cases=("single_gpu",))
    )
    path = Path(manifest["runs"][0])
    spec = read_json(path)
    assert spec["train_iters"] == 7 and spec["gbs"] == 128
    assert (spec["model"]["tp"], spec["model"]["pp"]) == (4, 8)
    assert spec["faults"] == [dict(event_id=0, inject_step=3, iteration=2, kill_ranks=[13])]
    dry = run_spec(path, None, None, dry_run=True)
    assert "--overlap" in dry["preflight_argv"] and len(dry["nodes"]) == 32
    run = Path(spec["output_dir"])
    assert not run.exists()
    write_json(run / "spec.json", spec)
    write_generation(spec, 0, list(range(256)), 0, 7, final=True)
    logs = run / "attempts/0/ranks"
    for rank in range(256):
        with (logs / f"rank-{rank}.log").open("a") as stream:
            stream.write("\nNCCL INFO comm rank Init COMPLETE\natomic256 recovery event 0\n")
            if rank != 13:
                stream.write("NCCL INFO comm rank Init COMPLETE\n")
            if rank == 0:
                for step in range(1, 8):
                    stream.write(f"iteration {step}/ 7 elapsed time per iteration (ms): 2000 lm loss : 1.0\n")
    write_json(run / "execution.json", dict(attempt=0, exit_code=0, history=[], exhausted=False))
    write_json(run / "lifecycle.json", dict(init_s=10, teardown_s=1, source="synthetic supervisor"))
    result = parse_run(run)
    assert result["status"] == "ok", result["issues"]
    assert result["progress_highwater"] == 7 and result["split_gate"]["ranks_with_split"] == 0
    assert result["steps"][2]["recovery"] and result["recoveries"][0]["recovery_credit_steps"] == 1
    assert [s["window_iterations"] for s in result["stages"]] == [[], [5, 6, 7]]
    assert result["stages"][1]["t_s"] == 2
    (logs / "rank-254.log").write_text("NCCL INFO nocolor split\n")
    rejected = parse_run(run)
    assert rejected["status"] == "incomplete" and rejected["split_gate"]["ranks_with_split"] == 1


def test_cli_matrix_and_empty_coverage(tmp_path):
    main(["generate", "--output-dir", str(tmp_path)])
    manifest = read_json(tmp_path / "manifest.json")
    assert manifest["schema_version"] == 4 and len(manifest["runs"]) == 10
    for filename in manifest["runs"]:
        spec = read_json(filename)
        model = spec["model_name"]
        assert (spec["model"]["tp"], spec["model"]["pp"], spec["gbs"]) == {
            "8b": (4, 4, 256),
            "14b": (4, 8, 128),
            "32b": (8, 8, 64),
        }[model]
        assert spec["train_iters"] == (5 if not spec["faults"] else 18 if len(spec["faults"]) == 4 else 7)
        assert spec["recompute"] == (model != "8b")
        dry = run_spec(Path(filename), None, None, dry_run=True)
        argv = dry["training_argv"]
        assert (
            argv[argv.index("--eval-iters") + 1] == "0"
            and argv[argv.index("--eval-interval") + 1] == "100000"
        )
        assert "--lr-decay-iters" in argv
        assert "--override-opt_param-scheduler" not in argv
        if spec["method"] == "ckpt_restart":
            assert ("--save" in argv) == (spec["case_id"] == "no_fault")
            if spec["faults"]:
                restart = train_argv(spec, Path(filename).parent, Path(spec["output_dir"]), load=True)
                assert Path(restart[restart.index("--load") + 1]) == snapshot_dir(spec)
                assert "--override-opt_param-scheduler" in restart
        if len(spec["faults"]) == 4:
            assert [f["kill_ranks"] for f in spec["faults"]] == [[22], [39], [64], [101]]
    main(["simulate", "--manifest", str(tmp_path / "manifest.json")])
    rows = read_json(tmp_path / "simulation/results.json")["rows"]
    assert len(rows) == 12 * 4 * 6 and all(r["samples_per_s"] is None for r in rows)
    assert read_json(tmp_path / "measurements.json")["records"] == []
    assert "insufficient_data" in (tmp_path / "simulation/monotonicity.csv").read_text()


def test_frozen_examples_and_real_import(tmp_path):
    pytest.importorskip("jsonschema")
    manifest = read_json(generate(tmp_path, 256, 1, ATOMIC, models=("14b",), cases=("no_fault",)))
    spec = read_json(manifest["runs"][0])
    validate_document("spec", spec)
    example = read_json(CONTRACT / "examples/spec.json")
    validate_document("spec", example)
    validate_spec(example)
    record = read_json(CONTRACT / "examples/measurements.json")
    validate_document("measurements", record)
    validate_import(record, spec, record["evidence_identity"])
    local = dict(
        record,
        method="soft",
        run_id=spec["run_id"],
        config_id=spec["config_id"],
        source_run=spec["output_dir"],
        parallel_identity=dict(tp=4, pp=8, dp=8, recompute=True),
    )
    del local["applicable_intervals_s"]
    write_json(Path(spec["output_dir"]) / "measurements/measurements.json", local)
    main(
        [
            "import-measurements",
            "--manifest",
            str(tmp_path / "manifest.json"),
            "--input",
            str(CONTRACT / "examples/measurements.json"),
        ]
    )
    ckpt_record = dict(deepcopy(local), method="ckpt_restart", producer="resihp", config_id="e" * 64)
    ckpt_record["stages"][0]["save_s"] = 4.0
    write_json(tmp_path / "ckpt.json", ckpt_record)
    main(["import-measurements", "--manifest", str(tmp_path / "manifest.json"), "--input", str(tmp_path / "ckpt.json")])
    resihp = dict(ckpt_record, method="resihp", source_run="synthetic external producer")
    write_json(tmp_path / "resihp.json", resihp)
    main(
        [
            "import-measurements",
            "--manifest",
            str(tmp_path / "manifest.json"),
            "--input",
            str(tmp_path / "resihp.json"),
        ]
    )
    main(["report", "--no-plots", "--manifest", str(tmp_path / "manifest.json")])
    combined = read_json(tmp_path / "measurements.json")
    validate_document("measurements", combined)
    for ranges, issue in ((None, "initial_layout_undeclared"), ([[0, 40]], "initial_layout_mismatch")):
        archived = dict(record, source_run=issue)
        if ranges is None:
            del archived["initial_layer_ranges"]
        else:
            archived["initial_layer_ranges"] = ranges
        write_json(tmp_path / "archived.json", archived)
        main(["import-measurements", "--manifest", str(tmp_path / "manifest.json"), "--input", str(tmp_path / "archived.json")])
    main(["report", "--no-plots", "--manifest", str(tmp_path / "manifest.json")])
    exclusions = (tmp_path / "simulation/baseline_layout_exclusions.csv").read_text(encoding="utf8")
    assert "initial_layout_undeclared" in exclusions and "initial_layout_mismatch" in exclusions
    assert read_json(tmp_path / "measurements.json") == combined
    assert {r["method"] for r in combined["records"]} == {"soft", "ckpt_restart", "chameleon", "resihp"}
    for invalid in (
        dict(record, schema_version=3),
        dict(record, lifecycle={}),
        dict(record, workload_id="broken"),
    ):
        with pytest.raises(ValueError):
            validate_document("measurements", invalid)
    bad = deepcopy(record)
    bad["stages"][0]["window_iterations"] = [2, 3, 4]
    with pytest.raises(ValueError, match="window"):
        validate_import(bad, spec, record["evidence_identity"])


def test_job_and_node_selection():
    assert allocation("9999 8 a\n9 60 b\n10 60 c\n11 32 d", 32) == ("10", 60, "c")
    assert allocation("99 31 a\n2 32 b", 32)[0] == "2"
    with pytest.raises(ValueError, match="RUNNING"):
        allocation("9 31 a", 32)
    rows = ["c TRUE_IDLE docker=1", "a12r1n09 TRUE_IDLE", "a TRUE_IDLE", "x BUSY", "b DOCKER_ERR"]
    nodes = [r.split()[0] for r in rows]
    assert idle_nodes("\n".join(rows), nodes, 2) == ["a", "c"]
    for output in (rows + rows[:1], rows[:-1], rows[1:]):
        with pytest.raises(ValueError):
            idle_nodes("\n".join(output), nodes, 2)
    with pytest.raises(ValueError, match="eligible"):
        idle_nodes("\n".join(rows), nodes, 3)


def test_optional_save_interval_in_training_loops():
    import ast
    from types import SimpleNamespace

    from config import ROOT

    # Exercise the production conditions without importing the GPU training runtime.
    def save_interval_guard(filename, function):
        path = ROOT / "hcu_megatron/training" / filename
        tree = ast.parse(path.read_bytes())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function)
        guards = [node.test for node in ast.walk(fn) if isinstance(node, ast.If)]
        condition, = [guard for guard in guards if any(
            getattr(attr, "attr", None) == "save_interval" for attr in ast.walk(guard)
        )]
        return compile(ast.Expression(condition), str(path), "eval")

    sample_time = save_interval_guard("training.py", "train_step")
    for enabled, interval, step, expected in (
        (False, None, 10, False), (True, None, 10, False), (True, 0, 10, False),
        (False, 20, 30, False), (True, 20, 30, True), (True, 20, 31, False),
    ):
        args = SimpleNamespace(enable_dynamic_grad_comp=enabled, save_interval=interval, curr_iteration=step)
        assert bool(eval(sample_time, {"args": args})) == expected

    final_save = save_interval_guard("training_nu.py", "pretrain")
    for interval, step, expected in ((None, 5, False), (0, 5, False), (2, 4, False), (2, 5, True)):
        cfg = SimpleNamespace(validation=SimpleNamespace(skip_train=False),
                              checkpoint=SimpleNamespace(save="checkpoints", save_interval=interval))
        assert bool(eval(final_save, {"cfg_container": cfg, "iteration": step})) == expected


@pytest.mark.parametrize("method", ["ckpt_restart", "soft"])
def test_host_creates_only_enabled_checkpoint_directory_before_slurm(tmp_path, monkeypatch, method):
    import launcher

    manifest = read_json(generate(tmp_path, 32, 1, ATOMIC, models=("8b",), methods=(method,), cases=("no_fault",)))
    path = Path(manifest["runs"][0])
    run = Path(read_json(path)["output_dir"])
    preview = run_spec(path, None, None, dry_run=True)
    assert not run.exists()

    def select_idle(*args):
        if method == "ckpt_restart":
            argv = preview["training_argv"]
            directory = Path(argv[argv.index("--save") + 1])
            assert directory == run / "checkpoints" and directory.is_dir()
            write_json(directory / "snapshot.json", {"iteration": 2})
        else:
            assert not (run / "checkpoints").exists()
        raise ValueError("synthetic preflight stop")

    monkeypatch.setattr(Path, "is_relative_to", lambda *args: True)
    monkeypatch.setattr(launcher.preflight, "select_idle", select_idle)
    assert run_spec(path, None, None)["issues"] == ["synthetic preflight stop"]


def test_late_fault_refresh(tmp_path, monkeypatch):
    import launcher

    clock = [0]

    def refresh(path):
        if clock[0] >= 0.2:
            write_json(path / "fault_request.json", {"event_id": 0})

    monkeypatch.setattr(launcher.os, "listdir", refresh)
    monkeypatch.setattr(launcher.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(launcher.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    assert launcher.late_fault_request(tmp_path) == {"event_id": 0}
    (tmp_path / "fault_request.json").unlink()
    monkeypatch.setattr(launcher.os, "listdir", lambda _: [])
    assert launcher.late_fault_request(tmp_path) is None
    assert clock[0] == pytest.approx(5.2)


@pytest.mark.parametrize(
    "visibility_delay,mtime_age,expected", [(0, -1, 0.05), (0.2, 0.25, 0.25), (None, 0, None)],
    ids=["visible-at-exit", "delayed-visibility", "missing-marker"],
)
def test_fast_srun_exit_terminal_timing(tmp_path, monkeypatch, visibility_delay, mtime_age, expected):
    import launcher

    manifest = read_json(
        generate(tmp_path, 32, 1, ATOMIC, models=("8b",), methods=("soft",), cases=("no_fault",))
    )
    spec_path = Path(manifest["runs"][0])
    spec = read_json(spec_path)
    run = Path(spec["output_dir"])
    directory = run / "attempts/0"
    write_json(run / "spec.json", spec)
    write_generation(spec, 0, list(range(32)), 0, 5, final=True)
    write_json(directory / "ready.json", {"iteration": 0})
    (directory / "ranks").mkdir()
    (directory / "ranks/rank-0.log").write_text("".join(
        f"iteration {i}/ 5 elapsed time per iteration (ms): 2000 lm loss : 1.0\n" for i in range(1, 6)
    ))

    marker = directory / "terminal_commit.json"
    pending = marker.with_suffix(".pending")
    clock = [0.0]
    epoch = 1_700_000_000

    def sleep(dt):
        clock[0] += dt
        if visibility_delay is not None and clock[0] >= visibility_delay and pending.exists():
            pending.replace(marker)

    class Process:
        returncode = None

        def poll(self):
            if self.returncode is None:
                target = marker if visibility_delay == 0 else pending
                write_json(target, {"iteration": 5})
                launcher.os.utime(target, (epoch - mtime_age, epoch - mtime_age))
                self.returncode = 0
            return self.returncode

    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *args, **kwargs: Process())
    monkeypatch.setattr(launcher.time, "time", lambda: epoch + clock[0])
    monkeypatch.setattr(launcher.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(launcher.time, "sleep", sleep)
    nodes = [f"node{i}" for i in range(4)]
    monkeypatch.setattr(launcher, "verify_cleanup", lambda *args: None)
    result = launcher._run_attempts(spec, spec_path, run, nodes, "7", ",".join(nodes), False, 0, 10)
    lifecycle = read_json(run / "lifecycle.json")
    if expected is None:
        assert result["status"] == "incomplete" and "missing supervisor lifecycle timing" in result["issues"]
        assert "teardown_s" not in lifecycle and 1 <= clock[0] <= 2
    else:
        assert result["status"] == "ok", result["issues"]
        assert lifecycle["teardown_s"] == pytest.approx(expected)
        assert "mtime" in lifecycle["source"]
        assert read_json(run / "measurements/measurements.json")["lifecycle"] == lifecycle


def test_shared_snapshot_rejects_changed_prefix_or_shards(tmp_path):
    manifest = read_json(
        generate(
            tmp_path,
            256,
            1,
            ATOMIC,
            models=("14b",),
            methods=("ckpt_restart",),
            cases=("no_fault", "single_gpu"),
        )
    )
    producer, consumer = [read_json(p) for p in manifest["runs"]]
    root = snapshot_dir(producer)
    for tp in range(4):
        for pp in range(8):
            shard = root / f"iter_0000002/mp_rank_{tp:02d}_{pp:03d}/model_optim_rng.pt"
            shard.parent.mkdir(parents=True)
            shard.write_bytes(b"fixture")
    (root / "latest_checkpointed_iteration.txt").write_text("2")
    write_json(root.parent / "spec.json", producer)
    run = Path(consumer["output_dir"])
    write_generation(consumer, 0, list(range(256)), 0, 2, final=False)
    from parse_logs import read_events

    events, issues = read_events(run)
    assert not issues
    measured = dict(
        status="ok", stages=[dict(save_s=4.0)], evidence_identity=read_json(run / "evidence.json")
    )
    receipt = publish_snapshot(producer, measured, events)
    write_json(root.parent / "measurements/measurements.json", dict(measured, snapshot=receipt))
    assert verify_snapshot(consumer, run) == receipt
    file = run / "attempts/0/events/rank-0.jsonl"
    file.write_text(file.read_text().replace("0" * 64, "a" * 64))
    with pytest.raises(ValueError, match="warmup"):
        verify_snapshot(consumer, run)
    shard.write_bytes(b"changed")
    with pytest.raises(ValueError, match="snapshot"):
        producer_receipt(consumer)
    for invalid in ("1", "release"):
        (root / "latest_checkpointed_iteration.txt").write_text(invalid)
        with pytest.raises(ValueError, match="tracker"):
            producer_receipt(consumer)
    (root / "latest_checkpointed_iteration.txt").write_text("5")
    shard.write_bytes(b"")
    with pytest.raises(ValueError, match="shards"):
        producer_receipt(consumer)
    shard.unlink()
    with pytest.raises(ValueError, match="shards"):
        producer_receipt(consumer)


def test_projection_uses_one_clock_and_physical_transitions():
    ref = read_json(CONTRACT / "examples/measurements.json")
    ref["method"] = "soft"
    ref.pop("applicable_intervals_s")
    post = dict(ref["stages"][0], t_s=4.0)
    rec = dict(
        wall_s=12.0,
        rollback_s=0.0,
        recovery_credit_steps=1,
        failed_ranks=[13],
        active_ranks=[r for r in range(256) if r != 13],
    )
    single = dict(ref, case_id="single_gpu", recoveries=[rec], stages=[dict(post, t_s=None), post])
    row = timed_projection(single, ref, 600)
    assert row["samples_per_s"] == pytest.approx(148 * 128 / 612)
    assert row["ettr"] == pytest.approx(148 * 2 / 612)
    assert row["effective_tokens_per_s_alive_gpu"] == pytest.approx(148 * 128 * 2047 / (10 * 256 + 602 * 255))
    assert row["timeline"][-1]["time_s"] == 612
    spec = read_json(CONTRACT / "examples/spec.json")
    for method in ("soft", "ckpt_restart"):
        ref["method"] = single["method"] = method
        if method == "ckpt_restart":
            rec.update(recovery_credit_steps=0, wall_s=8.0, active_ranks=list(range(32, 160)))
            ref["stages"][0]["save_s"] = 20.0
            assert timed_projection(single, ref, 600)["status"] == "missing_resihp_measurement"
            assert timed_projection(single, ref, 600, appendix=True)["samples_per_s"] == pytest.approx(110 * 128 / 612)
        modeled = continuous(spec, single, ref)
        counts = [len(r["active_ranks"]) for r in modeled["recoveries"]]
        assert counts == ([255, 254, 253, 252] if method == "soft" else [128, 64, 32, 0])
        assert modeled["stages"][2]["t_s"] == pytest.approx(4 * counts[0] / counts[1])
        projected = timed_projection(modeled, ref, 600, appendix=(method == "ckpt_restart"))
        assert projected["total_time_s"] == 3012
        if method == "ckpt_restart":
            abort = next(p for p in projected["timeline"] if p["event"] == "abort")
            assert abort["samples"] == projected["timeline"][-1]["samples"]


@pytest.mark.parametrize(
    "rates,status",
    [([1, 2, 3], "pass"), ([1, 2, 2], "fail"), ([1, 3, 2], "fail"), ([1, None, 3], "insufficient_data")],
)
def test_strict_monotonicity(rates, status):
    rows = [
        dict(method=method, model_name=model, case_id="single_gpu", interval_s=600, ettr=value)
        for model, rate in zip(("8b", "14b", "32b"), rates)
        for method, value in (("soft", rate), ("ckpt_restart", 1))
    ]
    check = next(
        c
        for c in monotonicity(rows)
        if (c["baseline"], c["case_id"], c["interval_s"], c["metric"])
        == ("ckpt_restart", "single_gpu", 600, "ettr")
    )
    assert check["status"] == status


@pytest.mark.parametrize("failure", ["timeout", "abort", "shutdown", None])
def test_pg_rebuild_drains_retired_groups_before_allocation(failure):
    import ast
    from types import SimpleNamespace

    from config import ROOT

    # Execute the production teardown and WORLD replacement with fake workers.
    filename = ROOT / "Megatron-LM/megatron/core/nonuniform_parallel.py"
    tree = ast.parse(filename.read_bytes(), filename=str(filename))
    names = {"_retire_process_groups", "reinitialize_nonuniform_distributed_world"}
    tree.body = [n for n in tree.body if getattr(n, "name", None) in names
                 or isinstance(n, ast.ImportFrom) and n.module == "__future__"]
    calls = []

    class Worker:
        def __init__(self, target, args, daemon):
            self.start = lambda: target(*args)

        def join(self, timeout):
            calls.append(("join", timeout))

        def is_alive(self):
            return failure == "timeout"

    def run(stage):
        calls.append(stage)
        if failure == stage:
            raise RuntimeError(stage)

    pg = SimpleNamespace(abort=lambda: run("abort"), shutdown=lambda: run("shutdown"))
    store = SimpleNamespace(set=lambda *a: run("ack"), wait=lambda keys: calls.append(keys))
    scope = dict(
        NonuniformParallelRankMapping=lambda ranks: SimpleNamespace(
            logical_ranks=ranks, world_size=len(ranks), distributed_rank=ranks.index),
        _NONUNIFORM_PARALLEL_PROCESS_GROUP_CACHE={}, _REUSABLE_GROUPS={},
        _detach_all_process_groups_from_registry=lambda: [pg], _env_flag=lambda name: False,
        _default_world_device_kwargs=lambda rank: {}, json=json,
        threading=SimpleNamespace(Thread=Worker, current_thread=lambda: 0, main_thread=lambda: 0),
        time=SimpleNamespace(monotonic=lambda: 0, perf_counter_ns=lambda: 0),
        torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False, set_device=lambda i: None)),
        dist=SimpleNamespace(is_initialized=lambda: True, destroy_process_group=lambda: run("destroy"),
                             PrefixStore=lambda prefix, parent: store,
                             ProcessGroupNCCL=SimpleNamespace(Options=SimpleNamespace),
                             init_process_group=lambda **kw: run("new")),
    )
    exec(compile(tree, str(filename), "exec"), scope)
    rebuild = scope["reinitialize_nonuniform_distributed_world"]
    kwargs = dict(rendezvous_id="f3", logical_rank=0, local_rank=0, store=store)
    if failure:
        with pytest.raises(RuntimeError, match="25s" if failure == "timeout" else failure):
            rebuild((0, 2), **kwargs)
        assert "ack" not in calls and "new" not in calls
    else:
        rebuild((0, 2), **kwargs)
        assert calls == ["abort", ("join", 25.0), "shutdown", "destroy", "ack", ["retired/0", "retired/2"], "new"]


def test_atomic_restart_restores_scheduler_progress_with_consumer_horizon(tmp_path, monkeypatch):
    import runpy
    from types import SimpleNamespace

    from config import ROOT

    # Use Megatron's scheduler on CPU, replacing only its distributed logger.
    monkeypatch.setitem(sys.modules, "megatron.core.utils", SimpleNamespace(log_single_rank=lambda *args: None))
    module = runpy.run_path(str(ROOT / "Megatron-LM/megatron/core/optimizer_param_scheduler.py"))
    scheduler = module["OptimizerParamScheduler"]
    manifest = read_json(generate(tmp_path, 32, 1, ATOMIC, models=("8b",), methods=("ckpt_restart",),
                                  cases=("no_fault", "single_gpu")))
    producer, consumer = map(Path, manifest["runs"])

    def make_scheduler(path, load):
        spec = read_json(path)
        argv = train_argv(spec, path.parent, Path(spec["output_dir"]), load=load)
        batch = int(argv[argv.index("--global-batch-size") + 1])
        return scheduler(optimizer=SimpleNamespace(param_groups=[{}]), init_lr=0, max_lr=1e-5, min_lr=1e-6,
                         lr_warmup_steps=0, lr_decay_style="cosine", start_wd=0.01, end_wd=0.01,
                         lr_decay_steps=int(argv[argv.index("--lr-decay-iters") + 1]) * batch,
                         wd_incr_steps=int(argv[argv.index("--train-iters") + 1]) * batch, wd_incr_style="constant",
                         use_checkpoint_opt_param_scheduler=False,
                         override_opt_param_scheduler="--override-opt_param-scheduler" in argv)

    source = make_scheduler(producer, load=False)
    source.step(2 * 32)
    restart = make_scheduler(consumer, load=True)
    restart.load_state_dict(source.state_dict())
    assert (source.wd_incr_steps, restart.wd_incr_steps) == (160, 224)
    assert source.num_steps == restart.num_steps == 64
    assert source.lr_decay_steps == restart.lr_decay_steps == 18 * 32
    assert source.optimizer.param_groups == restart.optimizer.param_groups


@pytest.mark.parametrize(
    "world,model,latest,fail_load", [(256, "14b", 2, False), (32, "8b", 5, False), (32, "8b", 5, True)]
)
def test_ckpt_fault_from_shared_snapshot_to_verified_commit(tmp_path, monkeypatch, world, model, latest, fail_load):
    import launcher

    manifest = read_json(
        generate(
            tmp_path,
            world,
            1,
            ATOMIC,
            models=(model,),
            methods=("ckpt_restart",),
            cases=("no_fault", "single_gpu"),
        )
    )
    producer_path, consumer_path = map(Path, manifest["runs"])
    producer, consumer = map(read_json, (producer_path, consumer_path))
    run = Path(producer["output_dir"])
    write_json(run / "spec.json", producer)
    write_generation(producer, 0, list(range(world)), 0, 5, final=True)

    def print_losses(directory, start, stop):
        logs = directory / "ranks"
        logs.mkdir(exist_ok=True)
        (logs / "rank-0.log").write_text(
            "".join(
                f"iteration {i}/ {stop} elapsed time per iteration (ms): 2000 lm loss : 1.0\n"
                for i in range(start, stop + 1)
            )
        )

    def adjust_events(directory, producer=False):
        for path in (directory / "events").glob("*.jsonl"):
            events = [json.loads(line) for line in path.read_text().splitlines()]
            if producer:
                at = next(i for i, e in enumerate(events) if e["event"] == "commit" and e["iteration"] == 2)
                events.insert(at + 1, dict(events[at], event="checkpoint_end", duration_s=1.0))
            else:
                next(e for e in events if e["event"] == "train_ready")["peak_allocated_bytes"] = 1234
            path.write_text("".join(json.dumps(dict(e, sequence=i)) + "\n" for i, e in enumerate(events, 1)))

    attempt_dir = run / "attempts/0"
    adjust_events(attempt_dir, producer=True)
    print_losses(attempt_dir, 1, 5)
    root = snapshot_dir(producer)
    for step in sorted({2, latest}):
        for tp in range(producer["model"]["tp"]):
            for pp in range(producer["model"]["pp"]):
                shard = root / f"iter_{step:07d}/mp_rank_{tp:02d}_{pp:03d}/model_optim_rng.pt"
                shard.parent.mkdir(parents=True)
                shard.write_text(str(step))
    tracker = root / "latest_checkpointed_iteration.txt"
    tracker.write_text(str(latest))
    write_json(run / "lifecycle.json", dict(init_s=10, teardown_s=2, source="synthetic supervisor"))
    write_json(run / "execution.json", dict(attempt=0, history=[], exhausted=False, exit_code=0))
    main(["parse", "--run-dir", str(run)])
    observed = read_json(run / "measurements/measurements.json")
    assert observed["status"] == "ok", observed["issues"]
    assert read_json(root / "snapshot.json") == observed["snapshot"]
    assert observed["snapshot"]["iteration"] == 2
    assert observed["snapshot"]["save_s"] == 1.0

    commands = []
    clock = [0.0]
    monkeypatch.setattr(launcher.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(launcher.time, "sleep", lambda dt: clock.__setitem__(0, clock[0] + dt))
    monkeypatch.setattr(Path, "is_relative_to", lambda *args: True)
    monkeypatch.setattr(
        launcher.preflight, "select_idle", lambda *args: ("7", [f"node{i:02}" for i in range(world // 8)], [])
    )
    monkeypatch.setattr(launcher, "source_identity", lambda: {})

    class Process:
        def __init__(self, cmd, **kwargs):
            plan = read_json(cmd[-1])
            commands.append(plan)
            directory = Path(plan["directory"])
            n = plan["attempt"]
            write_json(plan["endpoint"], dict(port=40010+n))
            for i in range(len(plan["nodes"])):
                write_json(directory / f"node-{i}.cleanup.json", dict(exited=True, port=40010+n, released=True))
            argv = read_json(directory / "commands.json")["torchrun"]
            assert argv[argv.index("--master-port") + 1] == "0" and plan["endpoint"] in argv
            if n:
                load_dir = Path(argv[argv.index("--load") + 1])
                step = int(argv[argv.index("--ckpt-step") + 1])
                assert load_dir == root and step == 2
                if fail_load:
                    self.returncode = 1
                    (directory / "events").mkdir()
                    error = dict(event="error", rank=0, attempt=n, sequence=1, clock_id="fixture",
                                 monotonic_ns=1, wall_ns=1, status="failed", message="scheduler load failed")
                    (directory / "events/rank-0.jsonl").write_text(json.dumps(error) + "\n")
                    return
                a = int((load_dir / f"iter_{step:07d}/mp_rank_00_000/model_optim_rng.pt").read_text())
                b = 7
            else:
                assert "--load" not in argv and "--ckpt-step" not in argv
                assert "--override-opt_param-scheduler" not in argv
                a, b = 0, 2
            write_generation(consumer, n, plan["physical_ranks"], a, b, final=bool(n))
            print_losses(directory, a + 1, b)
            write_json(directory / "ready.json", {"iteration": a})
            if n:
                adjust_events(directory)
                write_json(directory / "terminal_commit.json", {"iteration": 7})
            else:
                write_json(directory / "fault_request.json", consumer["faults"][0])
            self.returncode = 0 if n else 1
            clock[0] += 10.0

        def wait(self, **kwargs):
            return self.returncode

        def poll(self):
            return self.returncode

    monkeypatch.setattr(launcher.subprocess, "Popen", Process)
    result = run_spec(consumer_path, None, None)
    assert [p["port"] for p in commands] == [0, 0]
    assert commands[0]["endpoint"] != commands[1]["endpoint"]
    consumer_run = Path(consumer["output_dir"])
    execution = read_json(consumer_run / "execution.json")
    history = execution["history"]
    assert not (consumer_run / "checkpoints").exists()
    assert tracker.read_text() == str(latest)
    measured = read_json(consumer_run / "measurements/measurements.json")
    assert measured["snapshot"] == observed["snapshot"]
    rec = measured["recoveries"][0]
    if world == 32:
        assert rec["failed_ranks"] == [13]
        assert rec["active_ranks"] == history[0]["active_ranks"] == commands[1]["physical_ranks"]
        assert rec["active_ranks"] == list(range(16, 32))
        main(["report", "--manifest", str(tmp_path / "manifest.json"), "--no-plots"])
        rows = [r for r in read_json(tmp_path / "simulation/results.json")["rows"] if r["method"] == "ckpt_restart"]
        assert len(rows) == 6
        for row in rows:
            if fail_load:
                assert row["status"] == "failed" and row["effective_tokens_per_s"] is None and row["ettr"] is None
            else:
                assert row["reason"] == "missing_resihp_measurement" and row["samples_per_s"] is None
    if fail_load:
        assert result["status"] == "failed" and "loaded_iteration" not in history[0]
        assert rec["wall_s"] is None and rec["rollback_s"] is None and rec["load_s"] is None
        assert measured["progress_highwater"] == 2
        assert measured["error_evidence"][0]["message"] == "scheduler load failed"
        assert any("loaded_iteration" in issue for issue in result["issues"])
        assert not any("invalid active_ranks" in issue for issue in result["issues"])
        return
    assert result["status"] == "ok", result["issues"]
    assert history[0]["loaded_iteration"] == history[0]["checkpoint_iteration"] == 2
    assert rec["rollback_steps"] == 0 and rec["load_s"] == 4 and rec["restart_init_s"] == 6
    assert rec["recovery_peak_bytes"] == 1234 and measured["progress_highwater"] == 7
    assert measured["stages"][1]["window_iterations"] == [5, 6, 7]
    if world == 32:
        assert (measured["stages"][1]["alive_gpus"], measured["stages"][1]["active_gpus"]) == (31, 16)
        # This set excludes rank 13 but mixes two incomplete TP x PP replicas.
        history[0]["active_ranks"][0] = 0
        write_json(consumer_run / "execution.json", execution)
        rejected = parse_run(consumer_run)
        assert rejected["status"] == "incomplete"
        assert "event 0: invalid active_ranks after physical fault" in rejected["issues"]
        assert rejected["recoveries"][0]["active_ranks"] is None
        history[0]["active_ranks"] = list(range(16, 32))
        history[0]["loaded_iteration"] = history[0]["checkpoint_iteration"] = 1
        write_json(consumer_run / "execution.json", execution)
        assert "checkpoint fault evidence differs from trace at event 0" in parse_run(consumer_run)["issues"]
