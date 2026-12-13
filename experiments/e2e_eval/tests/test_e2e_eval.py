"""CPU behavioral tests; no Megatron/CUDA runtime is imported."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline_contract import validate_import
from config import (ENV, MODELS, ROOT, contract, external_dir, generate,
                    read_json, train_argv, validate_spec, write_json)
from entrypoint import observe
from launcher import run_spec, surviving_ranks
from parse_logs import parse_run
from simulate import simulate, sweep


@pytest.fixture(scope="module")
def production_schema():
    # Only distributed/group dependencies are stubbed. Both production YAML
    # readers and their dataclass validation execute unmodified.
    def load(filename):
        name = "megatron.core." + filename
        spec = importlib.util.spec_from_file_location(name, ROOT / "Megatron-LM/megatron/core" / (filename + ".py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    with patch.dict(
        sys.modules,
        {
            "megatron.core.parallel_state": SimpleNamespace(
                default_embedding_ranks=None, default_position_embedding_ranks=None
            ),
            "megatron.core.transformer.enums": SimpleNamespace(LayerType=None),
        },
    ):
        yield load("nonuniform_parallel_layout"), load("nonuniform_parallel_recovery_policy")


@pytest.mark.parametrize("world", [64, 128, 256])
def test_matrix_and_production_layout(world, tmp_path, production_schema):
    manifest = read_json(generate(tmp_path / str(world), world))
    assert len(manifest["runs"]) == 36
    for filename in manifest["runs"]:
        spec = read_json(filename)
        m = spec["model"]
        v2 = read_json(Path(filename).with_name("layout.json"))
        parser, policy = production_schema
        parsed = parser.NonuniformParallelLayout.from_file(Path(filename).with_name("layout.json"))
        replicas = parsed.replicas
        assert parsed.to_dict() == v2
        parsed.validate_stage_local_model_dims(
            hidden_size=m["hidden"],
            num_attention_heads=m["heads"],
            ffn_hidden_size=m["ffn"],
            num_query_groups=m["groups"],
        )
        if spec["faults"]:
            schedule = policy.load_nonuniform_parallel_prototype_elastic_config(
                Path(filename).with_name("faults.json"), source_layout=parsed
            )
            assert [(e.iteration, list(e.kill_ranks)) for e in schedule.faults] == [
                (e["iteration"], e["kill_ranks"]) for e in spec["faults"]
            ]
            policy.validate_fault_schedule(schedule.faults, iterations_to_skip=[], eval_iters=0, eval_interval=None)
        ranks = [r for replica in v2["replicas"] for stage in replica["stages"] for r in stage["ranks"]]
        assert ranks == list(range(world))
        assert spec["gbs"] == len(replicas) * 16
        if world == 256:
            assert (m["tp"], m["pp"], len(replicas), spec["gbs"]) == {
                "8b": (8, 4, 8, 128), "14b": (4, 8, 8, 128), "32b": (8, 8, 4, 64)
            }[spec["model_name"]]
        assert all(len({r // 8 for r in s["ranks"]}) == 1 for rep in v2["replicas"] for s in rep["stages"])
        trace = [r for e in spec["faults"] for r in e["kill_ranks"]]
        assert len(trace) == len(set(trace)) and all(8 <= r < world for r in trace)
        args = train_argv(spec, Path(filename).parent, Path(spec["output_dir"]))
        assert args[args.index("--kv-channels") + 1] == "128"
        assert "--save" not in args if spec["method"] == "soft" else "--nonuniform-parallel-layout" not in args
        assert bool("--recompute-granularity" in args) == (spec["model_name"] != "8b")
        if spec["case_id"] == "no_fault":
            assert not Path(filename).with_name("faults.json").exists()


def test_trace_is_shared_across_methods(tmp_path):
    m = read_json(generate(tmp_path / "x", models=("32b",), methods=("soft", "ckpt_restart"), cases=("continuous4",), repeats=1, world=64))
    specs = [read_json(p) for p in m["runs"]]
    assert specs[0]["faults"] == specs[1]["faults"]
    assert [e["iteration"] for e in specs[0]["faults"]] == [6, 14, 22, 30]
    assert len({e["kill_ranks"][0] // 32 for e in specs[0]["faults"]}) == 2


def test_outputs_cannot_enter_repo():
    for path in (ROOT, ROOT / "experiments/out", Path("relative")):
        with pytest.raises(ValueError):
            external_dir(path)


def test_generate_does_not_overwrite(tmp_path):
    generate(tmp_path / "x", repeats=1)
    with pytest.raises(FileExistsError):
        generate(tmp_path / "x")


@pytest.mark.parametrize("world,name,expected", [(128, "14b", 64), (64, "14b", 32), (128, "32b", 64), (64, "32b", 32)])
def test_checkpoint_shrink_preserves_batch(world, name, expected):
    model = MODELS[name]
    spec = dict(model=model, gbs=16 * world // (model["tp"] * model["pp"]))
    active = surviving_ranks(spec, list(range(world)), [13])
    assert len(active) == expected and 13 not in active
    assert spec["gbs"] % (len(active) // (model["tp"] * model["pp"])) == 0


def test_continuous_shrink_aborts_without_retargeting():
    spec = dict(model=MODELS["14b"], gbs=128)
    active = list(range(128))
    sizes = []
    for victim in [13, 29, 45, 61]:
        active = surviving_ranks(spec, active, [victim])
        sizes.append(len(active))
    assert sizes == [64, 32, 16, 0]


def test_dry_run_uses_required_environment_and_no_side_effects(tmp_path):
    m = read_json(generate(tmp_path / "x", models=("14b",), cases=("single_gpu",), repeats=1))
    spec_path = Path(m["runs"][0])
    with pytest.raises(ValueError, match="fixed --port"):
        run_spec(spec_path, "123", "node[01-16]", dry_run=True, port=29500)
    result = run_spec(spec_path, "123", "node[01-16]", dry_run=True)
    assert result["attempt"]["port"] == 0 and result["attempt"]["endpoint"] in result["torchrun_argv"]
    assert not Path(result["output_dir"]).exists()
    assert result["environment"] == ENV
    for flag in [
        "--rm",
        "--init",
        "--privileged",
        "--device=/dev/kfd",
        "--device=/dev/mkfd",
        "--device=/dev/dri",
        "--shm-size=64G",
        "--ipc=host",
        "--network=host",
    ]:
        assert flag in result["docker_argv"]
    assert "--jobid=123" in result["srun"] and "--overlap" in result["srun"]
    assert "--ntasks-per-node=1" in result["srun"]


def test_observation_preserves_return_and_exception():
    calls, events = [], []
    recorder = SimpleNamespace(emit=lambda *a, **kw: events.append((a, kw)))

    def original(value, *, fail=False):
        calls.append(value)
        if fail:
            raise LookupError("original error")
        return value

    wrapped = observe(original, recorder, "probe")
    token = object()
    assert wrapped(token) is token
    with pytest.raises(LookupError, match="original error"):
        wrapped(token, fail=True)
    assert calls == [token, token]
    assert [e[0][0] for e in events] == ["probe_start", "probe_end", "probe_start"]


def measured(case="single_gpu", method="soft"):
    faults = 4 if case == "continuous4" else 1
    return dict(
        schema_version=3,
        method=method,
        model_name="14b",
        world_size=128,
        case_id=case,
        repeat_id=0,
        config_id="fixture",
        producer="resihp" if method == "ckpt_restart" else method,
        parallel_identity={"tp": 4, "pp": 4, "dp": 8},
        mode="formal",
        status="ok",
        checkpoint_interval=20,
        contract={"gbs": 128, "seq_length": 2048, "recompute": False},
        stages=[dict(t_s=2.0, save_s=20.0) for _ in range(faults + 1)],
        recoveries=[
            dict(event_id=k, wall_s=12.0, net_s=10.0, rollback_s=0.0, recovery_credit_steps=1) for k in range(faults)
        ],
    )


def test_simulation_floor_and_no_double_counted_catchup():
    m = measured()
    result = simulate(m, 31, False)
    assert result["samples_per_s"] == 10 * 128 / 31
    assert result["timeline"][0]["time_s"] == 12
    assert [p["time_s"] for p in result["timeline"]] == sorted(p["time_s"] for p in result["timeline"])
    assert result["sequence_tokens_per_s"] == result["samples_per_s"] * 2048


def test_save_cost_accounted_once_and_rollback():
    m = measured(method="ckpt_restart")
    m["recoveries"][0].update(wall_s=10, net_s=10, recovery_credit_steps=0, rollback_s=6)
    m["checkpoint_interval"] = 4
    assert simulate(m, 40, True)["samples_per_s"] == 3 * 128 / 40
    assert simulate(m, 40, False)["samples_per_s"] == 5 * 128 / 40


def test_overlap_short_window_missing_and_abort():
    assert simulate(measured(), 1)["samples_per_s"] == 0
    m = measured("continuous4")
    assert simulate(m, 10)["status"] == "unmeasured_overlapping_faults"
    m["status"] = "aborted"
    m["recoveries"][1] = dict(event_id=1, aborted=True)
    result = simulate(m, 100, False)
    # 50 initial steps + 45 after first fault; then no new progress.
    assert result["samples_per_s"] == (50 + 45) * 128 / 500
    m["status"] = "oom"
    assert simulate(m, 100)["samples_per_s"] is None
    m["mode"] = "smoke"
    assert simulate(m, 100)["status"] == "smoke_excluded"


def test_repeat_statistics():
    a, b = measured(), measured()
    b["repeat_id"] = 1
    b["stages"][1]["t_s"] = 4
    rows, summary = sweep([a, b])
    row = next(r for r in summary if r["interval_s"] == 600 and r["accounting"] == "document_formula")
    expected = [(1 + (600 - 12) // t) * 128 / 600 for t in (2, 4)]
    assert row["n"] == 2
    assert row["mean_samples_per_s"] == pytest.approx(sum(expected) / 2)
    assert row["std_samples_per_s"] > 0
    _, mixed = sweep([a, dict(a, mode="smoke")])
    assert all(r["n"] == (1 if r["mode"] == "formal" else 0) for r in mixed)


def external_commits(m, end):
    m["progress_highwater"] = end
    m["steps"] = []
    lo, alive, active = 0, m["world_size"], m["world_size"]
    for i, stage in enumerate(m["stages"]):
        previous = m["recoveries"][i-1] if i else {}
        if previous:
            alive -= len(previous["failed_ranks"])
            active = len(previous["active_ranks"])
        hi = m["recoveries"][i]["iteration"] if i < len(m["recoveries"]) else end
        ordinary = []
        for n in range(lo + 1, hi + 1):
            transition = previous and n == lo + 1 and (m["method"] == "resihp" or not previous.get("no_active_target"))
            m["steps"].append(dict(iteration=n, compute_s=None if transition else stage["t_s"],
                                   commit_interval_s=stage["t_s"] + (10 if transition else 0)))
            if not transition:
                ordinary.append(n)
        sample = ordinary[2:][-5:] if m["mode"] == "formal" else ordinary[5:10] if len(ordinary) >= 10 else ordinary
        stage.update(initial_gpus=m["world_size"], alive_gpus=alive, active_gpus=active,
                     gbs=m["contract"]["gbs"], gbs_consistent=True,
                     gpu_retention_ratio=active/alive, active_fraction_of_initial=active/m["world_size"],
                     valid_steps=len(ordinary), window_iterations=sample)
        lo = hi


def external_record(method="chameleon", status="ok"):
    m = measured(method=method)
    m.update(
        status=status,
        evidence_identity={
            "input_sha256": {"dataset": "synthetic"},
            "effective_model": {"layers": "40"},
            "sample_anchors": {"0": "synthetic"},
        },
        parallel_identity={"tp": 1, "pp": 16, "dp": 8},
    )
    if method == "chameleon":
        m["applicable_intervals_s"] = [600]
    f = dict(event_id=0, iteration=6, kill_ranks=[13])
    m["recoveries"][0].update(iteration=6, failed_ranks=[13], active_ranks=[r for r in range(128) if r != 13])
    m["contract"]["steady_window"] = dict(skip=2, take_last=5, minimum=3)
    external_commits(m, 12)
    if status == "oom":
        m.update(recoveries=[], stages=[], error_evidence=dict(device=0, stage="setup", log="oom.log"))
    spec = {k: m[k] for k in ("mode", "model_name", "world_size", "repeat_id", "case_id", "contract")}
    return m, dict(spec, faults=[f], train_iters=12)


def test_external_parallel_is_not_a_comparison_requirement():
    m, spec = external_record(status="oom")
    validate_import(m, spec)
    m["contract"] = dict(m["contract"], gbs=64)
    with pytest.raises(ValueError, match="gbs"):
        validate_import(m, spec)


def write_generation(spec, attempt, ranks, start, stop, *, final):
    run = Path(spec["output_dir"])
    write_json(
        run / "evidence.json", {"input_sha256": {"fixture": "synthetic"}, "effective_model": {"num_layers": "40"}}
    )
    directory = run / "attempts" / str(attempt)
    (directory / "events").mkdir(parents=True, exist_ok=True)
    write_json(directory / "attempt.json", dict(attempt=attempt, physical_ranks=ranks))
    soft = spec["method"] == "soft"
    fault = spec["faults"][attempt] if attempt < len(spec["faults"]) else None
    when = fault["iteration"] if fault else None
    killed = fault["kill_ranks"] if fault else []
    if soft and when is not None:
        native = directory / "ranks"
        native.mkdir()
        (native / "rank-0.log").write_text(
            "\n".join(
                json.dumps(e)
                for e in [
                    dict(event="recovery_decision_timing", iteration=when, decide_ms=100, world_rebuild_ms=500),
                    dict(
                        event="recovery_decision",
                        failed_ranks=killed,
                        active_ranks=[r for r in ranks if r not in killed],
                    ),
                    dict(event="recovery_peak_memory", iteration=when + 2, max_allocated_bytes=123456),
                ]
            )
        )
        for rank in killed:
            (native / f"rank-{rank}.log").write_text(f"fault injection exiting rank {rank} at iteration {when}\n")
    gbs = spec["gbs"]
    for rank, physical in enumerate(ranks):
        rows = []

        def add(event, t, **kw):
            rows.append(
                dict(
                    event=event,
                    rank=rank,
                    attempt=attempt,
                    sequence=len(rows) + 1,
                    wall_ns=int(t * 1e9),
                    monotonic_ns=int(t * 1e9),
                    clock_id=f"host:{rank}",
                    **kw,
                )
            )

        if attempt:
            add("load_end", 0, duration_s=4)
        add("train_ready", 0, iteration=start, consumed_samples=start * gbs)
        for i in range(start + 1, stop + 1):
            recovery = soft and when is not None and i == when + 1
            now = 2 * i + (10 if soft and when is not None and i > when else 0)
            # One first-stage TP reader per replica; the new DP can repartition the batch.
            width = spec["model"]["tp"] * spec["model"]["pp"]
            owners = [r for r in ranks if r % width == 0]
            ids = range((i - 1) * gbs + owners.index(physical), i * gbs, len(owners)) if physical in owners else ()
            add(
                "commit",
                now,
                iteration=i,
                consumed_samples=i * gbs,
                duration_s=2 if not attempt else 3,
                commit_interval_s=(2 if not attempt else 3) + (
                    (6 if attempt else 4) if not soft and i > start + 1 and (i-1) % spec["checkpoint_interval"] == 0
                    else 10 if recovery else 0
                ),
                skipped=False,
                recovery=recovery,
                peak_allocated_bytes=123,
                samples=[[j, 2047, f"{j:064x}"] for j in ids],
            )
            if recovery:
                add("recovery_commit", now, iteration=i, valid=True)
            if not soft and i % spec["checkpoint_interval"] == 0:
                add("checkpoint_end", now, iteration=i, duration_s=6 if attempt else 4)
            if i == when:
                add("fault_start", now, iteration=i, event_id=fault["event_id"])
                if physical in killed:
                    add("victim_exit", now, event_id=fault["event_id"], physical_rank=physical)
                    break
                if soft:
                    add("training_groups_end", now, iteration=i, duration_s=0.75)
        if final and not (soft and physical in killed):
            add("process_complete", max(stop * 3, now + 1))
        (directory / "events" / f"rank-{rank}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def make_run(tmp_path, method="soft"):
    manifest = read_json(
        generate(tmp_path / "suite", repeats=1, models=("14b",), methods=(method,), cases=("single_gpu",))
    )
    spec = read_json(manifest["runs"][0])
    run = Path(spec["output_dir"])
    write_json(run / "spec.json", spec)
    ranks = list(range(spec["world_size"]))
    history = []
    if method == "soft":
        write_generation(spec, 0, ranks, 0, 12, final=True)
    else:
        survivors = surviving_ranks(spec, ranks, [13])
        write_generation(spec, 0, ranks, 0, 6, final=False)
        write_generation(spec, 1, survivors, 4, 12, final=True)
        history = [
            dict(
                event_id=0,
                iteration=6,
                checkpoint_iteration=4,
                loaded_iteration=4,
                restart_attempt=1,
                active_ranks=survivors,
                failed_ranks=[13],
                recovery_wall_s=8,
                timing_source="synthetic",
                launch_to_ready_s=7,
            )
        ]
    write_json(run / "execution.json", dict(attempt=len(history), exit_code=0, history=history, exhausted=False))
    return run


def test_parse_measured_recovery_and_truncated_evidence(tmp_path):
    run = make_run(tmp_path)
    m = parse_run(run)
    assert m["status"] == "ok" and m["stages"][1]["t_s"] == 2
    assert m["recoveries"][0]["wall_s"] == 12 and m["recoveries"][0]["net_s"] == 10
    assert m["stages"][1]["effective_tokens_per_sample"] == 2047
    with (run / "attempts/0/events/rank-0.jsonl").open("a") as stream:
        stream.write('{"truncated":')
    assert parse_run(run)["status"] == "incomplete"


def test_supervisor_restart_uses_actual_checkpoint_and_maps_nodes(tmp_path, monkeypatch):
    import launcher

    manifest = read_json(
        generate(
            tmp_path / "supervisor",
            repeats=1,
            models=("14b",),
            methods=("ckpt_restart",),
            cases=("single_gpu",),
            world=64,
        )
    )
    spec_path = Path(manifest["runs"][0])
    spec = read_json(spec_path)
    run = Path(spec["output_dir"])
    commands = []
    monkeypatch.setattr(launcher.preflight, "inspect_all", lambda *args: [])
    monkeypatch.setattr(launcher, "source_identity", lambda: {"commit": "fixture", "dirty": False})
    monkeypatch.setattr(Path, "is_relative_to", lambda *_args: True)
    monkeypatch.setattr(launcher.subprocess, "check_output", lambda *_a, **_k: "\n".join(f"node{i}" for i in range(8)))

    class Process:
        def __init__(self, command, **_kwargs):
            commands.append(command)
            attempt = read_json(command[-1])
            directory = Path(attempt["directory"])
            write_json(attempt["endpoint"], dict(port=40123))
            for i in range(len(attempt["nodes"])):
                write_json(directory / f"node-{i}.cleanup.json", dict(exited=True, port=40123, released=True))
            self.returncode = 1 if attempt["attempt"] == 0 else 0
            if attempt["attempt"] == 0:
                write_generation(spec, 0, attempt["physical_ranks"], 0, 6, final=False)
                assert (run / "checkpoints").is_dir()
                (run / "checkpoints/latest_checkpointed_iteration.txt").write_text("4")
                write_json(directory / "fault_request.json", spec["faults"][0])
                write_json(directory / "ready.json", {"iteration": 0})
            else:
                write_generation(spec, 1, attempt["physical_ranks"], 4, 12, final=True)
                assert attempt["physical_ranks"] == list(range(16, 48))
                assert attempt["nodes"] == ["node2", "node3", "node4", "node5"]
                assert attempt["port"] == 0 and Path(attempt["endpoint"]).parent == directory
                assert attempt["next_event"] == 1
                write_json(directory / "ready.json", {"iteration": 4})

        def poll(self):
            return self.returncode

        def wait(self, **_kwargs):
            return self.returncode

    monkeypatch.setattr(launcher.subprocess, "Popen", Process)
    result = launcher.run_spec(spec_path, "testjob", "nodes")
    assert result["status"] == "ok" and len(commands) == 2
    history = read_json(run / "execution.json")["history"]
    assert history[0]["checkpoint_iteration"] == history[0]["loaded_iteration"] == 4
    assert history[0]["recovery_wall_s"] >= 0
    assert history[0]["restart_attempt"] == 1


def test_cli_end_to_end_with_missing_measurements_and_dry_runs(tmp_path):
    import subprocess

    cli = Path(__file__).resolve().parents[1] / "eval.py"
    output = tmp_path / "cli-output"

    def invoke(*args):
        result = subprocess.run(
            [sys.executable, str(cli), *map(str, args)], capture_output=True, text=True, encoding="utf-8"
        )
        assert result.returncode == 0, result.stderr
        return result.stdout

    invoke("generate", "--world-size", "64", "--mode", "formal", "--output-dir", output)
    manifest = output / "manifest.json"
    lines = invoke("run", "--manifest", manifest, "--jobid", "123", "--nodelist", "nodes", "--dry-run").splitlines()
    assert len(lines) == 36
    assert all(json.loads(s)["environment"]["LAUNCH_BACKEND"] == "torchrun" for s in lines)
    invoke("simulate", "--manifest", manifest)
    results = read_json(output / "simulation/results.json")
    assert results["rows"] and all(r["samples_per_s"] is None for r in results["rows"])
    assert (output / "simulation/summary.csv").exists()
    invoke("report", "--manifest", manifest, "--no-plots")


def test_symlink_output_rejection(tmp_path, monkeypatch):
    import config

    repo = tmp_path / "repository"
    repo.mkdir()
    monkeypatch.setattr(config, "ROOT", repo)
    link = tmp_path / "repo-link"
    try:
        link.symlink_to(repo, target_is_directory=True)
    except OSError:
        if sys.platform != "win32":
            raise
        import _winapi

        try:
            _winapi.CreateJunction(str(repo), str(link))
        except PermissionError:
            pytest.skip("host denies both directory symlinks and junctions")
    with pytest.raises(ValueError):
        external_dir(link / "outputs")


def test_different_clocks_are_not_subtracted(tmp_path):
    run = make_run(tmp_path)
    path = run / "attempts/0/events/rank-0.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    next(e for e in rows if e["event"] == "recovery_commit")["clock_id"] = "other-host"
    path.write_text("\n".join(json.dumps(e) for e in rows) + "\n")
    assert parse_run(run)["status"] == "incomplete"


@pytest.mark.parametrize("world", [64, 128, 256])
def test_every_spec_renders_machine_and_worker_argv(tmp_path, world):
    manifest = read_json(generate(tmp_path / "suite", world=world))
    for path in manifest["runs"]:
        r = run_spec(Path(path), "17", "allocated-nodes", dry_run=True)
        assert len(r["nodes"]) == world // 8 and r["srun"][r["srun"].index("-w") + 1] == "allocated-nodes"
        assert r["torchrun_argv"][r["torchrun_argv"].index("--nnodes") + 1] == str(world // 8)
        assert r["torchrun_argv"][r["torchrun_argv"].index("--nproc-per-node") + 1] == "8"


def test_reject_legacy_256_topology_even_when_batch_divides(tmp_path):
    manifest = read_json(generate(tmp_path / "suite", world=256, models=("14b",),
                                  methods=("soft",), cases=("no_fault",), repeats=1))
    spec = read_json(manifest["runs"][0])
    spec["model"]["pp"], spec["gbs"] = 4, 256
    spec["contract"] = contract(spec)
    with pytest.raises(ValueError, match="reference topology"):
        validate_spec(spec)


@pytest.mark.parametrize("field,value", [("kill_ranks", [13]), ("kill_ranks", [57.0]), ("event_id", 7)])
def test_reject_noncanonical_fault_even_with_matching_contract(tmp_path, field, value):
    manifest = read_json(generate(tmp_path / "suite", world=256, models=("32b",),
                                  methods=("soft",), cases=("continuous4",), repeats=1))
    spec = read_json(manifest["runs"][0])
    spec["faults"][0][field] = value
    spec["contract"] = contract(spec)
    with pytest.raises(ValueError, match="physical fault trace"):
        validate_spec(spec)


def test_missing_workload_contract_is_rejected(tmp_path):
    manifest = read_json(generate(tmp_path / "suite", models=("8b",), methods=("soft",), cases=("no_fault",), repeats=1))
    spec = read_json(manifest["runs"][0])
    del spec["contract"]
    with pytest.raises(ValueError, match="workload contract"):
        validate_spec(spec)


def test_world_size_mismatch_blocks_offline_evaluation(tmp_path):
    from eval import main

    path = generate(tmp_path / "suite", world=256, models=("32b",), methods=("soft",), cases=("no_fault",), repeats=1)
    write_json(path, dict(read_json(path), world_size=128))
    with pytest.raises(ValueError, match="world size differs from manifest"):
        main(["simulate", "--manifest", str(path)])


def test_stale_spec_is_rejected(tmp_path):
    m = read_json(generate(tmp_path / "x", repeats=1, models=("8b",), cases=("single_gpu",)))
    path = Path(m["runs"][0])
    spec = read_json(path)
    spec["train_iters"] += 1
    write_json(path, spec)
    with pytest.raises(ValueError, match="fingerprint"):
        run_spec(path, "1", "n", dry_run=True)


def test_consumption_observation_excludes_prefetch_and_preserves_batch(monkeypatch):
    import torch
    from entrypoint import observe_forward, tag_training_samples

    monkeypatch.setitem(sys.modules, "megatron.core.utils", SimpleNamespace(get_attr_wrapped_model=getattr))

    class Data:
        index_split = SimpleNamespace(name="train")

        def __getitem__(self, i):
            return {
                "tokens": torch.tensor([1, i]),
                "labels": torch.tensor([i, 2]),
                "loss_mask": torch.tensor([1.0, 0.0]),
            }

    tag_training_samples(Data)
    batches = [torch.utils.data.default_collate([Data()[i]]) for i in range(3)]
    seen = []

    # Production RerunDataIterator only implements __next__.
    class Reader:
        __next__ = iter(batches).__next__

    forward = observe_forward(lambda iterator, model: next(iterator), seen)
    reader = Reader()
    returned = forward(reader, SimpleNamespace(pre_process=True))
    forward(reader, SimpleNamespace(pre_process=True))
    output_stage_batch = forward(reader, SimpleNamespace(pre_process=False))
    assert "_e2e_sample_id" not in output_stage_batch
    assert "_e2e_sample_id" not in returned and "_e2e_sample_id" in batches[0]
    assert torch.equal(returned["tokens"], batches[0]["tokens"])
    assert [r[:2] for r in seen] == [[0, 1], [1, 1]] and seen[0][2] != seen[1][2]


def test_report_measured_pipeline_with_plots(tmp_path):
    from report import report

    run = make_run(tmp_path)
    measurement = parse_run(run)
    base = dict(measurement, case_id="no_fault", recoveries=[], stages=measurement["stages"][:1])
    plain = dict(base, method="ckpt_restart", producer="resihp", stages=[dict(base["stages"][0], save_s=4)])
    rows, summary = sweep([measurement, base, plain])
    output = tmp_path / "report"
    # Retain one interval here; the separate matrix tests cover all intervals.
    rows = [r for r in rows if r["interval_s"] in (1800, 3600)]
    summary = [s for s in summary if s["interval_s"] in (1800, 3600)]
    report(output, rows, summary, plots=True, measurements=[measurement, base, plain])
    assert (output / "simulation/stages.csv").is_file()
    assert "2047" in (output / "simulation/stages.csv").read_text()
    assert next((output / "figures").glob("*.pdf")).read_bytes().startswith(b"%PDF")
    assert next((output / "figures").glob("*.png")).read_bytes().startswith(b"\x89PNG")
    fault_row = next(r for r in rows if r["case_id"] == "single_gpu" and r["interval_s"] == 3600)
    assert fault_row["effective_tokens_per_s"] == pytest.approx(fault_row["samples_per_s"] * 2047)
    for pattern in ("*ettr.png", "*throughput_retention.png", "*no_fault_overhead_pct.png", "gpu-hours-*.png"):
        assert next((output / "figures").glob(pattern)).stat().st_size > 0
    # This synthetic log has no setup-start timestamp to locate the native timing.
    assert not measurement["recoveries"][0]["phases_disjoint"]
    assert not list((output / "figures").glob("breakdown-*.png"))
    assert "n_decision_s" in (output / "simulation/recovery_breakdown_summary.csv").read_text()
    assert "allocated_gpu_hours" in (output / "simulation/timeline.csv").read_text()


def test_checkpoint_replay_evidence(tmp_path):
    run = make_run(tmp_path, "ckpt_restart")
    m = parse_run(run)
    assert m["status"] == "ok", m["issues"]
    assert m["recoveries"][0]["rollback_steps"] == 2 and m["recoveries"][0]["rollback_s"] == 6
    assert m["recoveries"][0]["state_transfer_s"] == 4 and m["recoveries"][0]["restart_init_s"] == 3
    assert m["recoveries"][0]["document_rollback_estimate_s"] == 10*m["stages"][0]["t_s"]
    assert m["stages"][1]["t_s"] == 3 and m["stages"][1]["save_s"] == 6
    after_save = next(s for s in m["steps"] if s["attempt"] == 1 and s["iteration"] == 9)
    assert (after_save["compute_s"], after_save["commit_interval_s"]) == (3, 9)
    assert after_save["effective_tokens_per_s"] == pytest.approx(128 * 2047 / 9)
    assert simulate(m, 100, True)["status"] == "missing_resihp_measurement"
    assert simulate(m, 100, True, appendix=True)["samples_per_s"] == (int((100 - 8 - 30) // 3.3) * 128) / 100


def test_preexisting_run_remains_untouched(tmp_path, monkeypatch):
    import eval as cli

    manifest = generate(tmp_path / "suite", models=("8b",), cases=("single_gpu",), methods=("soft",), repeats=1)
    run = Path(read_json(read_json(manifest)["runs"][0])["output_dir"])
    write_json(run / "execution.json", {"status": "completed"})

    def refuse(*args, **kwargs):
        raise FileExistsError(run)

    monkeypatch.setattr(cli, "run_spec", refuse)
    with pytest.raises(FileExistsError):
        cli.main(["run", "--manifest", str(manifest), "--jobid", "1", "--nodelist", "node"])
    assert read_json(run / "execution.json") == {"status": "completed"}


def test_report_rejects_actual_sample_mismatch():
    from eval import check_cohort

    a, _ = external_record()
    b = dict(a, method="resihp", evidence_identity=dict(a["evidence_identity"], sample_anchors={"0": "different"}))
    with pytest.raises(ValueError, match="sample evidence differs"):
        check_cohort([a, b])


def test_controller_timeout_only_terminates_owned_group(monkeypatch, tmp_path):
    import launcher

    manifest = read_json(
        generate(tmp_path / "timeout", models=("8b",), methods=("soft",), cases=("no_fault",), repeats=1, world=64)
    )
    monkeypatch.setattr(Path, "is_relative_to", lambda *a: True)
    monkeypatch.setattr(launcher.preflight, "inspect_all", lambda *args: [])
    monkeypatch.setattr(launcher, "source_identity", lambda: {})
    monkeypatch.setattr(launcher.subprocess, "check_output", lambda *a, **k: "\n".join(f"n{i}" for i in range(8)))
    marks = iter([1, 5])
    monkeypatch.setattr(launcher.time, "monotonic", lambda: next(marks))
    killed = []
    monkeypatch.setattr(launcher.os, "killpg", lambda *args: killed.append(args), raising=False)

    class Process:
        pid = 9837
        returncode = -15

        def __init__(self, *args, **kwargs):
            assert kwargs["start_new_session"]

        def poll(self):
            return None

        def wait(self, timeout):
            return -15

    monkeypatch.setattr(launcher.subprocess, "Popen", Process)
    monkeypatch.setattr(launcher, "verify_cleanup", lambda *args: None)
    with pytest.raises(TimeoutError):
        run_spec(Path(manifest["runs"][0]), "1", "n", timeout=2)
    assert killed == [(9837, launcher.signal.SIGTERM)]


def test_controller_propagates_failed_exit(monkeypatch, tmp_path):
    import launcher

    manifest = read_json(
        generate(tmp_path / "failed", models=("8b",), methods=("soft",), cases=("no_fault",), repeats=1, world=64)
    )
    monkeypatch.setattr(Path, "is_relative_to", lambda *a: True)
    monkeypatch.setattr(launcher.preflight, "inspect_all", lambda *args: [])
    monkeypatch.setattr(launcher, "source_identity", lambda: {})
    monkeypatch.setattr(launcher.subprocess, "check_output", lambda *a, **k: "\n".join(f"n{i}" for i in range(8)))
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *a, **k: SimpleNamespace(poll=lambda: 23, returncode=23))
    monkeypatch.setattr(launcher, "verify_cleanup", lambda *args: None)
    r = run_spec(Path(manifest["runs"][0]), "1", "n")
    assert r["status"] == "failed" and read_json(Path(r["run_dir"]) / "execution.json")["exit_code"] == 23


def test_external_costs_and_chameleon_D(tmp_path):
    m, spec = external_record()
    validate_import(m, spec, m["evidence_identity"])
    assert simulate(m, 600)["samples_per_s"] is not None
    assert simulate(m, 1800)["status"] == "missing_D_measurement"
    m["recoveries"][0]["wall_s"] = float("nan")
    with pytest.raises(ValueError, match="timing"):
        validate_import(m, spec, m["evidence_identity"])


def test_observe_training_preserves_optimizer_update_and_return(monkeypatch, tmp_path):
    import entrypoint
    import torch

    monkeypatch.setitem(sys.modules, "megatron.core.utils", SimpleNamespace(get_attr_wrapped_model=getattr))
    effective = SimpleNamespace(consumed_train_samples=0)
    monkeypatch.setitem(sys.modules, "megatron.training", SimpleNamespace(get_args=lambda: effective))
    monkeypatch.setattr(entrypoint, "fingerprint_inputs", lambda: {"fixture": "sha256"})
    source = """
def train_step(weight, forward_step_func, iteration=None, recovery_step_state=None):
    loss = (weight * 3 - 1).square()
    loss.backward()
    optimizer.step()
    return (loss.detach().item(), False)
def training_log(iteration):
    return iteration
def _maybe_setup_nonuniform_parallel_prototype_fault_injection(event):
    return event
def launch_async_segments(*args): pass
def reconfigure_nonuniform_parallel_process_groups(*args, **kwargs): return "rebuilt"
def get_or_create_nonuniform_parallel_group(*args, **kwargs): return "group"
def _run_nonuniform_parallel_prototype_elastic_recovery():
    pass
def train():
    pass
"""

    def setup():
        w = torch.nn.Parameter(torch.tensor(1.0))
        namespace = {"optimizer": torch.optim.Adam([w], lr=0.01)}
        exec(source, namespace)
        return w, namespace

    w, wrapped = setup()
    ref, plain = setup()
    trace = []
    recorder = SimpleNamespace(rank=0, runtime_identity={}, emit=lambda name, **kw: trace.append((name, kw)))
    spec = dict(method="soft", mode=entrypoint.ATOMIC, train_iters=2, gbs=1, faults=[],
                contract={"recompute":None}, output_dir=str(tmp_path))
    attempt = dict(physical_ranks=[0], next_event=0, attempt=0, directory=str(tmp_path / "attempts/0"))
    marker = Path(attempt["directory"]) / "terminal_commit.json"
    fsync = entrypoint.os.fsync

    def check_flushed_marker(fd):
        assert not marker.exists()
        assert read_json(marker.with_suffix(".json.tmp")) == {"iteration": 2}
        fsync(fd)

    entrypoint.install_hooks(wrapped, spec, attempt, recorder)
    for i in range(2):
        assert wrapped["train_step"](w, None, iteration=i) == plain["train_step"](ref, None, iteration=i)
        effective.consumed_train_samples = i + 1
        with patch.object(entrypoint.os, "fsync", side_effect=check_flushed_marker) as sync:
            assert wrapped["training_log"](i + 1) == plain["training_log"](i + 1)
            assert sync.call_count == int(i + 1 == spec["train_iters"])
        assert torch.equal(w, ref)
    assert read_json(marker) == {"iteration": 2}
    assert [e["consumed_samples"] for name, e in trace if name == "commit"] == [1, 2]
    # The native path launches donor and local waves on the same handle, awaiting each.
    fault = SimpleNamespace(iteration=6, kill_ranks=[13])
    spec["faults"].append(dict(iteration=6, event_id=0))
    wrapped["_maybe_setup_nonuniform_parallel_prototype_fault_injection"](fault)
    assert wrapped["get_or_create_nonuniform_parallel_group"]() == "group"
    assert wrapped["reconfigure_nonuniform_parallel_process_groups"](force_recreate=True) == "rebuilt"
    assert wrapped["get_or_create_nonuniform_parallel_group"]() == "group"
    assert [(e["iteration"], e["duration_s"] >= 0) for k, e in trace if k == "training_groups_end"] == [(6, True)]

    class Handle:
        def wait(self):
            return "landed"

    handle = Handle()
    for _ in range(2):
        wrapped["launch_async_segments"](handle)
        assert handle.wait() == "landed"
    assert handle.wait() == "landed"
    assert [e["iteration"] for name, e in trace if name == "transfer_end"] == [6, 6]


def edit_jsonl(path, change):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(e) + "\n" for e in change(rows)))


def test_zero_exit_without_training_is_not_success(tmp_path, monkeypatch):
    import launcher

    p = read_json(
        generate(
            tmp_path / "empty", world=64, models=("8b",), cases=("single_gpu",), methods=("ckpt_restart",), repeats=1
        )
    )["runs"][0]
    monkeypatch.setattr(Path, "is_relative_to", lambda *args: True)
    monkeypatch.setattr(launcher.preflight, "inspect_all", lambda *args: [])
    monkeypatch.setattr(launcher, "source_identity", lambda: {})
    monkeypatch.setattr(launcher.subprocess, "check_output", lambda *a, **kw: " ".join(f"n{i}" for i in range(8)))
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *a, **kw: SimpleNamespace(poll=lambda: 0, returncode=0))
    monkeypatch.setattr(launcher, "verify_cleanup", lambda *args: None)
    result = run_spec(Path(p), "1", "nodes")
    assert result["status"] == "incomplete"
    assert any("final commit" in msg for msg in result["issues"])
    m = read_json(Path(result["run_dir"]) / "measurements/measurements.json")
    assert m["recoveries"] == m["stages"] == []


@pytest.mark.parametrize("damage", ["missing_final", "missing_fault", "wrong_samples"])
def test_zero_exit_requires_terminal_workers_and_fault_trace(tmp_path, damage):
    run = make_run(tmp_path)
    p = run / "attempts/0/events/rank-2.jsonl"

    def change(rows):
        if damage == "missing_fault":
            return [e for e in rows if e["event"] != "victim_exit"]
        if damage == "missing_final":
            return [e for e in rows if e["event"] != "process_complete"]
        next(e for e in rows if e["event"] == "commit" and e["iteration"] == 12)["consumed_samples"] -= 1
        return rows

    if damage == "missing_fault":
        p = run / "attempts/0/events/rank-13.jsonl"
    edit_jsonl(p, change)
    assert parse_run(run)["status"] == "incomplete"


@pytest.mark.parametrize("damage", ["missing", "duplicate", "other_id", "different_tokens", "swapped"])
def test_replay_must_prove_its_own_batch(tmp_path, damage):
    run = make_run(tmp_path, "ckpt_restart")
    path = run / "attempts/1/events/rank-0.jsonl"

    def change(rows):
        batch = next(e["samples"] for e in rows if e["event"] == "commit" and e["iteration"] == 5)
        if damage == "missing":
            batch.clear()
        elif damage == "duplicate":
            batch.append(batch[0])
        elif damage == "other_id":
            batch[0][0] += 128
        elif damage == "different_tokens":
            batch[0][2] = "f" * 64
        else:
            batch.reverse()
        return rows

    edit_jsonl(path, change)
    m = parse_run(run)
    assert m["status"] == "incomplete" and any("attempt 1, step 5" in msg for msg in m["issues"])
    assert m["recoveries"][0]["rollback_s"] is None
    assert m["progress_highwater"] == 6


@pytest.mark.parametrize(
    ("field", "value"),
    [("iteration", 3), ("failed_ranks", [0]), ("event_id", 1), ("failed_ranks", [13, 13]), ("no_active_target", True)],
)
def test_external_fault_must_match_actual_trace(field, value):
    m, spec = external_record()
    m["recoveries"][0][field] = value
    with pytest.raises(ValueError):
        validate_import(m, spec, m["evidence_identity"])


def test_external_abort_and_noop_verify_physical_state():
    m, spec = external_record()
    m["case_id"] = spec["case_id"] = "continuous4"
    second = dict(event_id=1, iteration=14, kill_ranks=[29])
    spec["faults"] += [
        second,
        dict(event_id=2, iteration=22, kill_ranks=[42]),
        dict(event_id=3, iteration=30, kill_ranks=[70]),
    ]
    for stage in m["stages"]:
        stage["effective_tokens_per_sample"] = 100
    m["recoveries"][0]["active_ranks"] = [0, 1]
    m["recoveries"].extend(
        [
            dict(
                event_id=1,
                iteration=14,
                failed_ranks=[29],
                active_ranks=[0, 1],
                no_active_target=True,
                recovery_credit_steps=0,
                wall_s=0,
                rollback_s=0,
            ),
            dict(event_id=2, iteration=22, failed_ranks=[42], active_ranks=[], aborted=True),
        ]
    )
    # The third physical fault must strike an active worker for this abort.
    m["recoveries"][0]["active_ranks"].append(42)
    m["recoveries"][1]["active_ranks"].append(42)
    m["stages"].append(m["stages"][-1].copy())
    m["status"] = "aborted"
    external_commits(m, 22)
    validate_import(m, spec, m["evidence_identity"])
    with pytest.raises(ValueError, match="terminal iteration"):
        validate_import(dict(m, progress_highwater=36), spec, m["evidence_identity"])
    result = simulate(m, 600)
    assert result["status"] == "aborted" and result["window_s"] == 3000
    from report import points

    projected = list(points(result))
    abort, end = projected[-2:]
    assert abort["event"] == "abort" and abort["allocated_gpu_hours"] == 3 * 600 * 128 / 3600
    assert end["active_gpu_hours"] == abort["active_gpu_hours"]
    assert end["allocated_gpu_hours"] > abort["allocated_gpu_hours"]
    assert end["samples"] == abort["samples"] and end["effective_tokens"] == abort["effective_tokens"]
    m["recoveries"][1]["active_ranks"] = [0, 29, 42]
    with pytest.raises(ValueError):
        validate_import(m, spec, m["evidence_identity"])


def test_timeline_uses_observed_recovery_commit_then_normal_steps():
    from report import points

    m, spec = external_record()
    r = m["recoveries"][0]
    r.update(wall_s=50, net_s=0)
    with pytest.raises(ValueError, match="net_s"):
        validate_import(m, spec, m["evidence_identity"])
    del r["net_s"]
    validate_import(m, spec, m["evidence_identity"])
    projection = simulate(m, 600, False)
    times = [p["time_s"] for p in points(projection) if p["event"] == "commit"]
    assert r["net_s"] == 48 and times[:3] == [50, 52, 54] and times[-1] == 600
    assert times == sorted(times) and projection["samples_per_s"] == len(times) * 128 / 600
    # A faster-than-normal recovery really committed its first batch.
    r.update(wall_s=0.5)
    m.pop("applicable_intervals_s")
    early = simulate(dict(m, method="soft"), 1, False)
    assert early["samples_per_s"] == 128 and early["timeline"][0]["time_s"] == 0.5


def test_method_specific_repeat_identity_and_D_coverage():
    from copy import deepcopy

    a, spec = external_record(method="resihp")
    a["applicable_intervals_s"] = [600]
    validate_import(a, spec, a["evidence_identity"])
    rows, _ = sweep([a])
    assert all(r["status"] == ("ok" if r["interval_s"] == 600 else "missing_D_measurement") for r in rows)
    del a["applicable_intervals_s"]
    with pytest.raises(ValueError, match="duplicate"):
        sweep([a, dict(a, config_id="different file")])
    oom, spec = external_record(status="oom")
    ok, _ = external_record()
    ok["applicable_intervals_s"] = [1800]
    validate_import(oom, spec)
    validate_import(ok, spec, ok["evidence_identity"])
    for inputs in ([oom, ok], [ok, oom]):
        rows, summary = sweep(inputs)
        by_d = {r["interval_s"]: r for r in rows if r["accounting"] == "document_formula"}
        assert [by_d[d]["status"] for d in (600, 1800, 3600)] == ["oom", "ok", "missing_D_measurement"]
        assert all(s["attempted"] == int(s["interval_s"] in (600, 1800)) for s in summary)
        assert by_d[3600]["samples_per_s"] is None and by_d[3600]["config_id"] is None
    with pytest.raises(ValueError, match="duplicate"):
        sweep([oom, deepcopy(oom)])


def test_cli_import_repeat_idempotence_and_conflict(tmp_path):
    from eval import main

    run = make_run(tmp_path)
    local = parse_run(run)
    manifest = run.parent / "manifest.json"
    assert local["status"] == "ok"
    external = dict(
        local,
        method="resihp",
        parallel_identity={"tp": 1, "pp": 16, "dp": 8},
        evidence_identity=dict(local["evidence_identity"], runtime={"engine": "resihp"}),
        checkpoint_interval=1,
    )
    for stage in external["stages"]:
        stage["save_s"] = 0.25
    path = tmp_path / "resihp.json"
    args = ["import-measurements", "--manifest", str(manifest), "--input", str(path)]
    write_json(path, external)
    main(args)
    main(args)
    write_json(path, dict(external, applicable_intervals_s=[1800]))
    with pytest.raises(ValueError, match="duplicate"):
        main(args)
    write_json(path, dict(external, config_id="second-config"))
    with pytest.raises(ValueError, match="duplicate"):
        main(args)
    main(["simulate", "--manifest", str(manifest)])
    summary = read_json(run.parent / "simulation/results.json")["summary"]
    assert all(r["n"] == 1 for r in summary if r["method"] == "resihp")
    assert len(list((run.parent / "imports").glob("*.json"))) == 1
    cached = next((run.parent / "imports").glob("*.json"))
    changed = read_json(cached)
    changed["progress_highwater"] -= 1
    write_json(cached, changed)
    with pytest.raises(ValueError, match="terminal iteration"):
        main(["simulate", "--manifest", str(manifest)])


@pytest.mark.parametrize("method", ["soft", "ckpt_restart"])
def test_no_fault_verified_terminal_attempt(tmp_path, method):
    manifest = read_json(
        generate(tmp_path / "suite", world=64, models=("8b",), methods=(method,), cases=("no_fault",), repeats=1)
    )
    spec = read_json(manifest["runs"][0])
    run = Path(spec["output_dir"])
    write_json(run / "spec.json", spec)
    write_generation(spec, 0, list(range(64)), 0, spec["train_iters"], final=True)
    write_json(run / "execution.json", dict(attempt=0, history=[], exhausted=False, exit_code=0))
    assert parse_run(run)["status"] == "ok"


@pytest.mark.parametrize("world,active_counts", [(64, [32, 0]), (256, [128, 64, 0])])
def test_checkpoint_abort_uses_exhausted_physical_replicas(tmp_path, world, active_counts):
    manifest = read_json(
        generate(
            tmp_path / "suite", world=world, models=("32b",), methods=("ckpt_restart",), cases=("continuous4",), repeats=1
        )
    )
    spec = read_json(manifest["runs"][0])
    run = Path(spec["output_dir"])
    write_json(run / "spec.json", spec)
    active, history = list(range(world)), []
    if world == 256:
        assert [f["kill_ranks"] for f in spec["faults"]] == [[57], [120], [142], [192]]
    for n, f in enumerate(spec["faults"][:len(active_counts)]):
        assert active
        write_generation(spec, n, active, history[-1]["checkpoint_iteration"] if history else 0, f["iteration"], final=False)
        active = surviving_ranks(spec, active, f["kill_ranks"])
        history.append(
            dict(
                event_id=n,
                iteration=f["iteration"],
                failed_ranks=f["kill_ranks"],
                checkpoint_iteration=f["iteration"] - 2,
                restart_attempt=n + 1,
                active_ranks=active,
                timing_source="fixture",
            )
        )
        assert len(active) == active_counts[n]
        if active:
            history[-1].update(loaded_iteration=f["iteration"] - 2, recovery_wall_s=8)
    status = dict(attempt=len(history)-1, history=history, exit_code=1, exhausted=True)
    write_json(run / "execution.json", status)
    m = parse_run(run)
    assert m["status"] == "aborted", m["issues"]
    assert len(m["stages"]) == len(m["recoveries"]) == len(history)
    projection = simulate(m, 1800, appendix=True)
    assert projection["window_s"] == 9000 and projection["samples_per_s"] > 0
    abort, = (point for point in projection["timeline"] if point["event"] == "abort")
    assert abort["time_s"] == len(history) * 1800
    assert projection["timeline"][-1]["effective_tokens"] == abort["effective_tokens"]
    write_json(run / "execution.json", dict(status, exhausted=False))
    assert parse_run(run)["status"] not in ("ok", "aborted")


@pytest.mark.parametrize("active", [list(range(128)), [1, 1], [128], [-1]])
def test_active_workers_must_be_unique_physical_survivors(tmp_path, active):
    run = make_run(tmp_path)
    path = run / "attempts/0/ranks/rank-0.log"

    def change(rows):
        next(r for r in rows if r["event"] == "recovery_decision")["active_ranks"] = active
        return rows

    edit_jsonl(path, change)
    m = parse_run(run)
    assert m["status"] == "incomplete" and m["recoveries"][0]["active_ranks"] is None


@pytest.mark.parametrize(
    ("event", "field", "damage"),
    [
        ("recovery_commit", "clock_id", "missing"),
        ("fault_start", "event_id", "missing"),
        ("commit", "duration_s", "wrong_type"),
    ],
)
def test_invalid_event_fields_have_source_line_and_no_metrics(tmp_path, event, field, damage):
    run = make_run(tmp_path)
    path = run / "attempts/0/events/rank-0.jsonl"

    def change(rows):
        row = next(r for r in rows if r["event"] == event)
        if damage == "missing":
            del row[field]
        else:
            row[field] = "2 seconds"
        return rows

    edit_jsonl(path, change)
    m = parse_run(run)
    assert m["status"] == "incomplete" and any(f"{path}:" in msg and field in msg for msg in m["issues"])
    assert simulate(m, 1800)["samples_per_s"] is None


def test_ready_to_first_replay_commit_includes_training_log(tmp_path, monkeypatch):
    import entrypoint

    clock = [0.0]
    effective = SimpleNamespace(consumed_train_samples=20)
    monkeypatch.setitem(sys.modules, "megatron.training", SimpleNamespace(get_args=lambda: effective))
    monkeypatch.setitem(sys.modules, "megatron.core.utils", SimpleNamespace(get_attr_wrapped_model=getattr))
    monkeypatch.setattr(entrypoint.time, "perf_counter", lambda: clock[0])
    ns = {"clock": clock}
    exec(
        """
def train(): pass
def train_step(forward_step_func, iteration):
    clock[0]+=2
    return (None,False)
def training_log(iteration):
    clock[0]+=3
def checkpoint_and_decide_exit(): pass
def save_checkpoint_and_time(iteration): clock[0]+=3
def setup_model_and_optimizer(): pass
def load_checkpoint(): pass
""",
        ns,
    )
    events = []
    recorder = SimpleNamespace(rank=0, emit=lambda kind, **kw: events.append((kind, kw)))
    spec = dict(method="ckpt_restart", gbs=1, faults=[], contract={"recompute":None})
    attempt = dict(physical_ranks=[16], next_event=1, attempt=1, directory=str(tmp_path))
    entrypoint.install_hooks(ns, spec, attempt, recorder)
    for i in (20, 21):
        ns["train_step"](None, i)
        effective.consumed_train_samples += 1
        ns["training_log"](i + 1)
        ns["save_checkpoint_and_time"](i + 1)
    assert [r["duration_s"] for k, r in events if k == "commit"] == [5, 5]
    assert [r["commit_interval_s"] for k, r in events if k == "commit"] == [5, 8]


def test_compact_matrix_and_recompute(tmp_path):
    for mode, single, continuous, plain, interval in (
        ("formal", [6], [6, 14, 22, 30], 8, 4),
        ("smoke", [3], [3, 7, 11, 15], 20, 2),
    ):
        manifest = read_json(generate(tmp_path / mode, world=64, mode=mode, repeats=1))
        total = 0
        for file in manifest["runs"]:
            spec = read_json(file)
            times = [r["iteration"] for r in spec["faults"]]
            assert times == (
                [] if spec["case_id"] == "no_fault" else continuous if spec["case_id"] == "continuous4" else single
            )
            assert spec["train_iters"] == (times[-1] + (6 if mode == "formal" else 11) if times else plain)
            total += spec["train_iters"] if spec["method"] == "soft" else 0
            assert spec["checkpoint_interval"] == interval
            argv = train_argv(spec, Path(file).parent, Path(spec["output_dir"]))
            if spec["model_name"] != "8b":
                i = argv.index("--recompute-granularity")
                assert argv[i : i + 6] == [
                    "--recompute-granularity",
                    "full",
                    "--recompute-method",
                    "uniform",
                    "--recompute-num-layers",
                    "1",
                ]
            assert "expandable_segments:True" not in str(spec["env"])
        if mode == "formal":
            assert total == 204


@pytest.mark.parametrize(
    "damage", ["busy", "all_zero", "missing", "duplicate", "failed", "missing_node", "bad_percent"]
)
def test_preflight_bare_hy_smi(tmp_path, monkeypatch, damage):
    import preflight

    snapshot = read_json(Path(__file__).resolve().parents[3] / "multi/check_nodes/matmul_peak.json")[
        "hy_smi_at_measure"
    ]
    import re

    idle = re.sub(r"[0-9.]+%", "0.0%", snapshot)
    argv = preflight.command("42", "node[1-2]", 2, tmp_path / "preflight")

    def srun(args, **kwargs):
        assert args == argv and args[args.index("/opt/hyhal/bin/hy-smi") :] == ["/opt/hyhal/bin/hy-smi"]
        for node in ("node1", "node2"):
            if node == "node2" and damage == "missing_node":
                continue
            table = idle
            if node == "node2":
                if damage == "busy":
                    table = snapshot
                if damage == "missing":
                    table = re.sub(r"(?m)^7 +.*$", "", table)
                if damage == "duplicate":
                    table = re.sub(r"(?m)^7 +", "6 ", table)
                if damage == "bad_percent":
                    table = table.replace("0.0%", "N/A", 1)
            (tmp_path / "preflight" / (node + ".log")).write_text(table)
        return SimpleNamespace(returncode=int(damage == "failed"), stderr="fixture")

    monkeypatch.setattr(preflight.subprocess, "run", srun)
    issues = preflight.inspect_all(tmp_path, ["node1", "node2"], argv)
    assert bool(issues) == (damage != "all_zero")
    assert read_json(tmp_path / "preflight/result.json")["status"] == ("blocked" if issues else "ok")
    if damage == "busy":
        assert "node2 HCU 3: VRAM%=0% HCU%=63.8%" in issues
        assert "node2 HCU 5: VRAM%=37% HCU%=0%" in issues


def test_blocked_probe_never_launches_training(tmp_path, monkeypatch):
    import launcher

    file = Path(read_json(generate(tmp_path / "blocked", world=64, repeats=1, cases=("continuous4",)))["runs"][0])
    monkeypatch.setattr(Path, "is_relative_to", lambda *a: True)
    monkeypatch.setattr(launcher.subprocess, "check_output", lambda *a, **kw: " ".join(f"n{i}" for i in range(8)))

    def busy(run, *args):
        write_json(run / "preflight/result.json", dict(status="blocked", issues=["n1 HCU 5: VRAM%=37% HCU%=0%"]))
        return ["busy"]

    monkeypatch.setattr(launcher.preflight, "inspect_all", busy)
    monkeypatch.setattr(launcher, "_run_attempts", lambda *a: pytest.fail("started training on occupied device"))
    assert launcher.run_spec(file, "42", "nodes")["status"] == "blocked"
    m = parse_run(Path(read_json(file)["output_dir"]))
    assert m["issues"] == ["n1 HCU 5: VRAM%=37% HCU%=0%"]
    assert not (Path(read_json(file)["output_dir"]) / "execution.json").exists()
    assert m["progress_highwater"] == 0 and m["stages"] == m["recoveries"] == m["steps"] == []


def test_compact_witnesses_metrics_and_loss(tmp_path):
    run = make_run(tmp_path)
    log = run / "attempts/0/ranks/rank-0.log"
    with log.open("a") as out:
        out.write("\niteration 6/ 12 | elapsed time per iteration (ms): 2000 | lm loss: 2.75E+00 |\n")
    m = parse_run(run)
    assert m["status"] == "ok", m["issues"]
    assert [s["window_iterations"] for s in m["stages"]] == [[3, 4, 5, 6], [10, 11, 12]]
    assert m["stages"][1]["alive_gpus"] == 127 and m["stages"][1]["gbs_consistent"]
    assert len(m["evidence_identity"]["sample_anchors"]) == 8
    assert m["steps"][5]["loss"] == 2.75 and m["steps"][6]["loss"] is None
    assert m["steps"][-1]["effective_tokens_per_s_alive_gpu"] == pytest.approx(128 * 2047 / 2 / 127)
    r = m["recoveries"][0]
    assert r["comm_rebuild_s"] == 1.25
    assert r["detection_s"] is None and r["decision_s"] == 0.1 and r["recovery_peak_bytes"] == 123456
    edit_jsonl(run / "attempts/0/events/rank-0.jsonl",
               lambda rows: [e for e in rows if e["event"] != "training_groups_end"])
    partial = parse_run(run)
    assert partial["status"] == "incomplete" and partial["recoveries"][0]["comm_rebuild_s"] is None


def test_matched_efficiency_and_allocated_hours():
    from report import points

    m = measured(method="ckpt_restart")
    m["checkpoint_interval"] = 4
    m["evidence_identity"] = external_record()[0]["evidence_identity"]
    ref = dict(m, case_id="no_fault", recoveries=[], stages=[dict(t_s=2.0, save_s=20.0)])
    m["recoveries"][0].update(
        wall_s=8, rollback_s=6, recovery_credit_steps=0, failed_ranks=[13], active_ranks=list(range(13))
    )
    m["stages"][1].update(t_s=3.0, save_s=6.0)
    rows, _ = sweep([m, ref])
    plain, row = [
        next(
            r
            for r in rows
            if r["case_id"] == case and r["interval_s"] == 1800 and r["accounting"] == "with_checkpoint_saves"
        )
        for case in ("no_fault", "single_gpu")
    ]
    period = (2 * 20 * 1800) ** 0.5 / 2
    assert plain["no_fault_overhead_pct"] == pytest.approx(100 * 20 / period / 2)
    assert row["segments"][0]["projected_rollback_s"] == pytest.approx(period / 2 * 3)
    assert row["ettr"] == row["samples_per_s"] * 2 / 128
    assert row["throughput_retention"] == pytest.approx((2 + 20 / period) / (3 + 6 / period))
    end = list(points(row))[-1]
    assert (end["allocated_gpu_hours"], end["alive_gpu_hours"], end["active_gpu_hours"]) == (64, 63.5, 6.5)
    assert sweep([m])[0][0]["ettr"] is None


def test_recovery_breakdown_does_not_double_charge_load_or_unknown_phases():
    from report import breakdown

    restart = dict(wall_s=8, net_s=8, state_transfer_s=3, restart_init_s=4, rollback_s=6, phases_disjoint=True)
    costs = breakdown(restart)
    assert costs["stackable"] and costs["unattributed_s"] == 1 and costs["net_overhead_s"] == 14
    assert costs["detection_s"] is None
    assert not breakdown(dict(restart, phases_disjoint=False))["stackable"]
    assert not breakdown(dict(restart, restart_init_s=6))["stackable"]


def test_paper_projection_charges_no_rollback_for_idle_target():
    m = measured(method="ckpt_restart")
    m["recoveries"][0].update(no_active_target=True, wall_s=0, rollback_s=0, recovery_credit_steps=0)
    projected = simulate(m, 100)
    assert projected["segments"][0]["projected_rollback_s"] == 0
    assert projected["timeline"][0]["time_s"] == pytest.approx(2 + 20 / ((2 * 20 * 100) ** 0.5 / 2))


@pytest.mark.parametrize("invalid", [{"active_gpus": 128}, {"gbs_consistent": False}, {"gbs": 64},
                                     {"gpu_retention_ratio": 2}, {"active_fraction_of_initial": False}])
def test_import_rejects_contradictory_resource_or_batch_evidence(invalid):
    measurement, spec = external_record()
    measurement["stages"][1].update(invalid)
    with pytest.raises(ValueError, match="stage"):
        validate_import(measurement, spec, measurement["evidence_identity"])


@pytest.mark.parametrize("field,value", [
    ("progress_highwater", 1), ("valid_steps", 1), ("window_iterations", [999]),
    ("window_iterations", [3, 4, 4, 6]), ("window_iterations", [2, 3, 4, 5]), ("t_s", 42),
    ("steps", []),
])
def test_import_checks_committed_prefix_and_window(field, value):
    m, spec = external_record()
    target = m if field in ("progress_highwater", "steps") else m["stages"][0]
    target[field] = value
    with pytest.raises(ValueError):
        validate_import(m, spec, m["evidence_identity"])


def test_external_smoke_retains_short_observed_windows():
    m, spec = external_record()
    m["mode"] = spec["mode"] = "smoke"
    m["contract"]["steady_window"] = None
    spec["faults"][0]["iteration"] = m["recoveries"][0]["iteration"] = 3
    spec["train_iters"] = 14
    external_commits(m, 14)
    validate_import(m, spec, m["evidence_identity"])
    assert [s["window_iterations"] for s in m["stages"]] == [[1, 2, 3], [10, 11, 12, 13, 14]]


@pytest.mark.parametrize("field", ["input_sha256", "effective_model", "sample_anchors", None])
def test_independent_reference_requires_matching_observations(field):
    m = measured()
    evidence = external_record()[0]["evidence_identity"]
    m["evidence_identity"] = dict(evidence, **{field: {"different": "value"}}) if field else None
    ref = dict(m, case_id="no_fault", recoveries=[], stages=m["stages"][:1], evidence_identity=evidence)
    plain = dict(ref, method="ckpt_restart", evidence_identity=m["evidence_identity"])
    rows, summary = sweep([m, ref, plain])
    for r in rows:
        if r["case_id"] != "no_fault":
            assert r["ettr"] is r["relative_to_nofault_1800s"] is r["throughput_retention"] is None
        elif r["method"] == "soft":
            assert r["no_fault_overhead_pct"] is None
    assert all(s["n_ettr"] == 0 for s in summary if s["case_id"] != "no_fault")
