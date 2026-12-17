"""Controller preview, live window timing, paused training and shared-batch checks on CPU."""
import sys
import tarfile
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest

from experiments.e2e_eval.config import (MODELS, digest, layout, read_json,
                                         write_json)
from experiments.e2e_eval.faults.gen_sequences import FROZEN, resolve_event
from scripts import chain_run, chain_suite, t3_fast


@pytest.mark.parametrize("level", t3_fast.ABLATIONS)
def test_ablation_suite_reuses_t0_and_requires_current_smoke(tmp_path, monkeypatch, level):
    monkeypatch.setattr(chain_suite, "RUNS", tmp_path)
    calls = []
    head = "b" * 40
    monkeypatch.setattr(chain_suite.subprocess, "check_output", lambda cmd, **kw: head if "HEAD" in cmd else "")
    monkeypatch.setattr(chain_suite.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(chain_suite, "run_controller", calls.append)
    argv = ["chain_suite", "2", "--jobid", "1234", "--commit", head, "--ablation", level]
    monkeypatch.setattr(sys, "argv", argv)
    chain_suite.main()
    t3, main = [cmd for cmd in calls if cmd[0] == sys.executable]
    assert [cmd[2:4] for cmd in (t3, main)] == [["scripts/chain_run.py", "t3"], ["scripts/chain_run.py", "main"]]
    for cmd in (t3, main):
        assert cmd[cmd.index("--world-size")+1] == "64" and cmd[cmd.index("--ablation")+1] == level
        assert level in cmd[cmd.index("--output")+1]
    assert t3[t3.index("--dp-sync")+1] == chain_suite.RUNS / "soft_chain_w64_5358fc6_t0/t0-14b/dp_sync.json"
    assert main[main.index("--smoke")+1] == chain_suite.RUNS / "soft_chain_smoke_bbbbbbb"
    assert calls[-1] == ["sha256sum", "-c", "A-11-w64.tar.gz.sha256"]
    calls.clear()
    paths = tmp_path / t3[t3.index("--output")+1] / "report"
    paths.mkdir(parents=True)
    event = dict(fault_index=4, feasible=False, stop_reason="recovery_memory",
                 predicted_recovery_peak_bytes=1001, recovery_peak_ranks=[0, 1])
    write_json(paths / "p.json", dict(events=[dict(fault_index=i, feasible=True) for i in (1, 2, 3)] + [event],
                                      sequence_id="A-11-w64", recovery_limit_bytes=1000))
    row = dict(gate_ok=False, runtime_blocked_events=[], recovery_overflow_events=[], low_headroom_events=[],
               file="p.json")
    assert t3_fast._record_infeasible(paths, row, level) == 4
    summary = read_json(paths / "chain_summary.json")
    assert summary["infeasible_at_event"] == 4 and summary["status"] == "infeasible"
    assert summary["total_samples"] == 0 and summary["predicted_recovery_peak_bytes"] == 1001
    chain_suite.main()
    assert [cmd for cmd in calls if cmd[0] == sys.executable] == [t3]
    assert calls[-1] == ["sha256sum", "-c", paths.parent.name + ".tar.gz.sha256"]
    argv[1] = "3"
    with pytest.raises(SystemExit):
        chain_suite.main()


def test_preflight_packages_only_known_ablation_rejections(tmp_path):
    root = tmp_path / "blocked"
    level = "flex_heuristic"
    suite = NS(root=root, step=lambda *a, **kw: None, plan=[], dry=False)
    report = root / "report"
    write_json(report / "summary.json", dict(gate_ok=False, path_count=1, event_count=8,
                                             ablation=level, infeasible_at_event=4))
    with pytest.raises(ValueError, match="blocked paths"):
        chain_run.fast_paths(suite, tmp_path, False, world_size=64, ablation=level)
    write_json(report / "chain_summary.json", dict(status="infeasible", infeasible_at_event=4))
    assert chain_run.fast_paths(suite, tmp_path, False, world_size=64, ablation=level) == report
    with tarfile.open(tmp_path / "blocked.tar.gz") as archive:
        assert "blocked/report/chain_summary.json" in archive.getnames()
    assert (tmp_path / "blocked.tar.gz.sha256").is_file()


def test_two_node_launch_preview(tmp_path, monkeypatch):
    monkeypatch.setattr(t3_fast, "checked_probe", lambda _: True)
    out = tmp_path / "paths"
    t3_fast.run(out, None, None, True)
    table = t3_fast.load_path(out, "smoke", 600, None)
    job = NS(root=tmp_path, job="1234", nodes=["n0", "n1"], dry=True)
    chain_run.measure(job, "smoke", table, None)
    preview = read_json(tmp_path / "smoke/preview.json")
    argv = preview["training_argv"]
    assert argv[argv.index("--nonuniform-overlap-grad-reduce")+1] == "off"
    assert argv[argv.index("--global-batch-size")+1] == "256"
    assert argv[argv.index("--make-vocab-size-divisible-by")+1] == "256"
    assert argv[argv.index("--train-iters")+1] == "38"
    assert argv[argv.index("--hidden-size")+1] == "5120"
    assert argv[argv.index("--num-attention-heads")+1] == "40"
    assert argv[argv.index("--ffn-hidden-size")+1] == "17408"
    assert preview["environment"]["NU_RECOVERY_WAVE_MB"] == "32"
    assert "SOFT_CHAIN_NODE0_RECEIPT" in preview["environment"]
    assert "--nonuniform-parallel-prototype-elastic-config" in argv
    assert not any("profile" in arg or "timing-log" in arg for arg in argv)
    assert preview["environment"]["TORCH_COMPILE_DISABLE"] == "1"
    assert preview["environment"]["NU_PREALLOC_VRAM_GB"] == "36"
    assert len(preview["attempt"]["physical_ranks"]) == 16
    with pytest.raises(FileExistsError):
        chain_run.measure(job, "smoke", table, None)


def test_chain_host_creates_shared_dirs_before_launch(tmp_path, monkeypatch):
    import launcher
    import shared_samples

    monkeypatch.setattr(t3_fast, "checked_probe", lambda _: True)
    t3_fast.run(tmp_path / "paths", None, None, True)
    table = t3_fast.load_path(tmp_path / "paths", "smoke", 600, None)
    path = chain_run.manifest(tmp_path / "smoke", table, None)
    run = tmp_path / "smoke/run"
    launcher.run_spec(path, "1234", "n0,n1", dry_run=True)
    assert {p.name for p in run.iterdir()} == {"table.json"}

    monkeypatch.setattr(launcher.Path, "is_relative_to", lambda *a: True)
    monkeypatch.setattr(shared_samples, "CACHE", tmp_path)
    monkeypatch.setattr(shared_samples, "verify", lambda _: "verified")
    write_json(tmp_path / "cache.json", {"batch_sha256": []})
    monkeypatch.setattr(launcher.preflight, "nodes_for", lambda *a: ["n0", "n1"])
    monkeypatch.setattr(launcher.preflight, "inspect_all", lambda *a: [])

    def launch(*args):
        for directory in ("measurements", "measurements/online", "online"):
            assert (run / directory).is_dir()
        return "launched"

    monkeypatch.setattr(launcher, "_run_attempts", launch)
    assert launcher.run_spec(path, "1234", "n0,n1") == "launched"
    with pytest.raises(FileExistsError, match="chain output must be fresh"):
        launcher.run_spec(path, "1234", "n0,n1")


def test_t3_parallel_and_import(tmp_path, monkeypatch):
    batch = chain_run.batch
    monkeypatch.setitem(batch.NODE_COUNTS, "chain", 1)
    monkeypatch.setitem(batch.CHAIN_PARTS, "chain", 1)
    suite = batch.Collection(NS(only=("chain",), output=tmp_path / "out", dry_run=True))
    chain_run.fast_paths(suite, tmp_path / "lib", False, dp_sync=tmp_path / "dp_sync.json")
    check, work = (x["argv"] for x in suite.plan)
    assert check[-2:] == ["scripts/cpu_import_smoke.py", "chain"]
    assert "--cpus-per-task=4" in work
    for cmd in (check, work):
        assert "--gres=none" in cmd and "--privileged" not in cmd
        assert "/opt/hyhal:/opt/hyhal:ro" in cmd and all(x+"=" in cmd for x in batch.CPU_ENV)


def test_t5_checks_the_frozen_prefix_and_train_limit(tmp_path, monkeypatch):
    trace, _ = t3_fast._trace("A-11")
    alive = set(range(256))
    for i, raw in enumerate(trace["events"]):
        trace["events"][i] = resolve_event(raw, alive, alive, 256)
        alive.difference_update(trace["events"][i]["failed_ranks"])
    table = dict(trace, tp=4, pp=8, model="14b", gbs=1024, padded_vocab_size=152576, budget_gib=30.6, mtti_s=600,
                 calibration_digest=digest("library"),
                 initial_layout=layout(dict(MODELS["14b"], tp=4, pp=8), 256, gbs=1024))
    monkeypatch.setattr(chain_run, "load_path", lambda *a: table)
    library = tmp_path / "library"
    cut = chain_run.timed_path(tmp_path, library)
    assert cut["interval_s"] == 600 and cut["source_table_sha256"] == digest(table)
    assert cut["events"] == table["events"][:4] and cut["events"][0]["failed_ranks"] == [33]
    assert len(table["events"]) == 32
    job = NS(root=tmp_path, job="1234", nodes=[f"n{i}" for i in range(32)], dry=True)
    chain_run.measure(job, "T5", cut, library)
    preview = read_json(tmp_path / "T5/preview.json")
    argv = preview["training_argv"]
    assert argv[argv.index("--train-iters")+1] == "1500"
    assert len(preview["attempt"]["physical_ranks"]) == 256
    table["events"][2]["offset"] = 0.
    with pytest.raises(ValueError, match="prefix"):
        chain_run.timed_path(tmp_path, library)


@pytest.mark.parametrize("phase,labels", [("t5", ["T5"]), ("t4", ["T4-64", "T4-128", "T4-256"])])
def test_one_package_per_validation_run(tmp_path, monkeypatch, phase, labels):
    paths = tmp_path / "previous/report"
    write_json(paths / "summary.json", {"gate_ok": True, "dp_sync_digest": digest({"a": 1})})
    write_json(paths.parent / "inputs.json", {"library": str(tmp_path), "dp_sync": "x"})
    write_json(paths.parent / "source.json", {"source": {"commit": "same"}})
    monkeypatch.setattr(chain_run, "checked_dp", lambda _, *, ablation: {"a": 1})
    root = tmp_path / ("soft_chain_" + phase)
    monkeypatch.setattr(chain_run, "RUNS", tmp_path)
    monkeypatch.setattr(chain_run, "source_identity", lambda: dict(dirty=False, commit="same"))
    monkeypatch.setattr(chain_run, "load_path", lambda *a: t3_fast._trace("A-11")[0])
    monkeypatch.setattr(chain_run, "fast_paths", lambda *a, **kw: paths)
    monkeypatch.setattr(chain_run.shutil, "disk_usage", lambda _: NS(free=30_000_000_000))
    monkeypatch.setattr(chain_run.batch, "Collection", lambda args: NS(root=args.output, dry=False))
    monkeypatch.setitem(chain_run.batch.NODE_COUNTS, "chain", 32)
    monkeypatch.setitem(chain_run.batch.CHAIN_PARTS, "chain", 32)
    calls = []

    def measure(suite, name, table, library, *, defer_package):
        assert defer_package and library == tmp_path
        calls.append(name)
        run = suite.root / name / "run"
        write_json(run / "chain_summary.json", {"status": "ok"})
        write_json(run / "measurements/decision_table.json", table)
        (run / "large.log").write_text("not evidence")

    monkeypatch.setattr(chain_run, "measure", measure)
    monkeypatch.setattr(sys, "argv", ["chain_run", phase, "--paths", str(paths), "--output", root.name,
                                     "--jobid", "1234"])
    chain_run.main()
    assert calls == labels
    archive = root.with_suffix(".tar.gz")
    assert root.with_suffix(".tar.gz.sha256").read_text().split() == [chain_run.sha(archive), archive.name]
    with tarfile.open(archive) as bundle:
        for name in labels:
            prefix = f"{root.name}/{name}/run/"
            assert prefix + "chain_summary.json" in bundle.getnames()
            assert prefix + "measurements/decision_table.json" in bundle.getnames()
        assert not any(path.endswith(".log") for path in bundle.getnames())


def test_scale_preview_reserves_three_cpu_workers(tmp_path, monkeypatch):
    batch = chain_run.batch
    monkeypatch.setitem(batch.NODE_COUNTS, "chain", 32)
    monkeypatch.setitem(batch.CHAIN_PARTS, "chain", 32)
    suite = batch.Collection(NS(only=("chain",), output=tmp_path / "out", dry_run=True))
    chain_run.fast_paths(suite, tmp_path / "lib", False, scale=True, dp_sync=tmp_path / "dp_sync.json")
    cmd = suite.plan[-1]["argv"]
    assert "--scale" in cmd and "--cpus-per-task=3" in cmd and "--gres=none" in cmd


def test_observer_checks_margin_against_actual_device(tmp_path):
    import chain_observer as observer

    table = dict(events=[dict(active_ranks=[0], predicted_recovery_peak_bytes=200)],
                 recovery_margin_bytes=6, recovery_external_bytes=4)
    write_json(tmp_path / "table.json", table)
    write_json(tmp_path / "shared_samples.json", dict(batch_sha256=[]))
    spec = dict(output_dir=str(tmp_path), env={"SOFT_CHAIN_TABLE": str(tmp_path / "table.json")},
                table_digest=digest(table))
    with pytest.raises(ValueError, match="safety margin"):
        observer.ChainObserver(spec, NS(runtime_identity=dict(memory_bytes=209)), {})
    observer.ChainObserver(spec, NS(runtime_identity=dict(memory_bytes=210)), {})
    table["recovery_external_bytes"] = 29
    write_json(tmp_path / "table.json", table)
    spec["table_digest"] = digest(table)
    with pytest.raises(ValueError, match="safety margin"):
        observer.ChainObserver(spec, NS(runtime_identity=dict(memory_bytes=234)), {})
    observer.ChainObserver(spec, NS(runtime_identity=dict(memory_bytes=235)), {})


def test_hbm_uses_paired_current_reservation(monkeypatch):
    import entrypoint

    cuda = NS(is_available=lambda: True, memory_reserved=lambda: 300,
              memory_allocated=lambda: 200, mem_get_info=lambda: (100, 900))
    monkeypatch.setitem(sys.modules, "torch", NS(cuda=cuda))
    rows = []
    entrypoint.record_hbm(NS(emit=lambda event, **kw: rows.append((event, kw))), "groups_ready", 21)
    (event, row), = rows
    assert event == "recovery_hbm" and row["phase"] == "groups_ready" and row["iteration"] == 21
    assert row["allocated_bytes"] == 200 and row["outside_allocator_bytes"] == 500


@pytest.mark.parametrize("timed,interrupt", [(False, False), (True, False), (False, True)])
def test_prefix_and_commit_hooks(tmp_path, monkeypatch, timed, interrupt):
    """Drive two transitions through the real recorder hooks, using a simulated rank and clocks."""
    import chain_observer as observer
    import entrypoint
    import torch
    from megatron.core.rerun_state_machine import (RerunMode, RerunState,
                                                   RerunStateMachine)

    machine = RerunStateMachine(mode=RerunMode.VALIDATE_RESULTS)
    machine.current_iteration = 19
    events = [dict(offset=.25, predicted_recovery_peak_bytes=200, active_victims=[13]),
              dict(offset=.6, predicted_recovery_peak_bytes=200, active_victims=[10])]
    table = dict(events=events, mtti_s=600, initial_layout=dict(replicas=[dict(stages=[dict(ranks=[1])])]))
    if timed:
        table["interval_s"] = 600
        events[:] = [dict(row, active_victims=row["failed_ranks"], predicted_recovery_peak_bytes=200)
                     for row in chain_run.read_sequence(FROZEN / "A-11-short.json")["events"]]
    events[-1]["active_ranks"] = [1, 3]
    write_json(tmp_path / "table.json", table)
    gbs = 1024 if timed else 256
    batches = [[[j % 192000, 2048, "a" * 64] for j in range(gbs*i, gbs*(i+1))] for i in range(270 if timed else 40)]
    hashes = [digest(batch[j:j+128]) for batch in batches for j in range(0, gbs, 128)][:1500]
    write_json(tmp_path / "shared_samples.json", dict(batch_sha256=hashes))
    with pytest.raises(ValueError, match="step 2"):
        block = gbs // 128
        observer.check_initial([batches], hashes[:block]+["wrong"]+hashes[block+1:], gbs)
    spec = dict(output_dir=str(tmp_path), env={"SOFT_CHAIN_TABLE": str(tmp_path / "table.json")},
                table_digest=digest(table), mode="chain", method="soft", gbs=gbs, case_id="smoke",
                faults=[], contract=dict(recompute=None, padded_vocab_size=152576, rank_mapping=[None, [0, 0, 0]]),
                overlap_grad_reduce=False)
    emitted = []
    rec = NS(rank=1, runtime_identity=dict(memory_bytes=512),
             emit=lambda ev, **kw: emitted.append(dict(event=ev, **kw)))
    cfg = NS(consumed_train_samples=0, timing_log_level=0, overlap_grad_reduce=False, global_batch_size=gbs,
             nonuniform_parallel_rank=NS(replica_id=0, stage_id=0, tp_rank=0),
             micro_batch_size=1, padded_vocab_size=152576, sequence_parallel=False, recovery_mtti_seconds=600,
             seq_length=2048, decoder_seq_length=2048, finalize_model_grads_func="finalize",
             no_sync_func="no_sync", grad_sync_func="sync")
    clock = NS(now=10.)
    clock.perf_counter = lambda: clock.now
    clock.perf_counter_ns = lambda: int(clock.now*1e9)
    monkeypatch.setattr(observer, "time", clock)
    monkeypatch.setattr(entrypoint, "time", clock)
    store = {}
    monkeypatch.setattr(torch.distributed.distributed_c10d, "_get_default_store", lambda: None)
    monkeypatch.setattr(torch.distributed, "PrefixStore", lambda *a: NS(set=store.__setitem__, get=store.__getitem__))
    monkeypatch.setattr(torch.distributed, "barrier", lambda **kw: None)
    for name in ("synchronize", "reset_peak_memory_stats", "current_device", "max_memory_reserved", "max_memory_allocated"):
        monkeypatch.setattr(torch.cuda, name, lambda: 300)
    monkeypatch.setitem(sys.modules, "megatron.training", NS(get_args=lambda: cfg))
    restored = []
    monkeypatch.setitem(sys.modules, "megatron.core.tensor_parallel.random",
                        NS(_get_all_rng_states=lambda: (7,), _set_all_rng_states=restored.append))
    monkeypatch.setattr(entrypoint, "observe_forward", lambda fn, samples: samples)
    cursor = NS(duration=10. if timed else 2.)
    space = dict(get_rerun_state_machine=lambda: machine, RerunMode=RerunMode,
                 batches=batches, clock=clock, cursor=cursor, torch=torch, get_num_microbatches=lambda: 16,
                 get_active_nonuniform_parallel_runtime=lambda: NS(advance_membership_epoch=lambda **k: None,
                                                                    assert_grad_sync_idle=lambda: None))
    exec("""
def train(): pass
def train_step(forward_step_func, iteration, recovery_step_state, config):
    forward_step_func.extend(batches[iteration])
    clock.now += cursor.duration
    return ({"lm loss": torch.tensor(2.)}, False)
def training_log(iteration): pass
def _maybe_setup_nonuniform_parallel_prototype_fault_injection(event): pass
def reconfigure_nonuniform_parallel_process_groups(): pass
def get_or_create_nonuniform_parallel_group(): pass
def launch_async_segments(): pass
def _run_nonuniform_parallel_prototype_elastic_recovery(): pass
""", space)
    entrypoint.install_hooks(space, spec, dict(physical_ranks=[0, 1], next_event=0, attempt=0), rec)
    controller = space["train_step"].chain

    def timer(delay, signal):
        def start():
            assert 0 <= delay <= controller.reference
            clock.now += delay
            signal()
        return NS(start=start, join=lambda: None)

    monkeypatch.setattr(observer, "threading", NS(Timer=timer))
    prefix = []

    def partial(**kw):
        assert cfg.finalize_model_grads_func is cfg.no_sync_func is cfg.grad_sync_func is None
        # The last pipeline stage runs loss validation even on an interrupted prefix.
        machine.validate_result(torch.tensor(1.), rejection_func=torch.isnan, message="NaN loss",
                                tolerance=0, fatal=True)
        machine.is_unexpectedly_large(torch.tensor(1.), threshold=10, context="loss")
        prefix.append(kw["num_microbatches"])
        if interrupt:
            raise RuntimeError("prefix failed")

    for i in range(len(batches)):
        state = None
        if i == controller.next_iteration:
            inputs = (i, object(), [NS(recovery_prefix=lambda step: nullcontext())], NS(zero_grad=lambda: None),
                      cfg, None, None, partial, None, None, cfg)
            if interrupt:
                with pytest.raises(RuntimeError, match="prefix failed"):
                    controller.before_iteration(*inputs)
            else:
                controller.before_iteration(*inputs)
            assert cfg.finalize_model_grads_func == "finalize"
            assert (cfg.no_sync_func, cfg.grad_sync_func) == ("no_sync", "sync")
            assert machine.get_mode() is RerunMode.VALIDATE_RESULTS
            assert machine.state is RerunState.NOT_RUNNING_YET and machine.current_iteration == 19
            assert not machine.large_value_counts and not machine.max_values
            if interrupt:
                assert restored == [7] and not any(e["event"] == "chain_fault" for e in emitted)
                return
            state = NS(timings_ns=dict.fromkeys(("abort_start_ns", "abort_end_ns", "decision_start_ns",
                "decision_end_ns", "world_start_ns", "world_end_ns", "groups_end_ns"), clock.perf_counter_ns()))
            t = state.timings_ns["world_start_ns"]
            state.timings_ns.update(donor=0, transfer_ns=0, barrier_ns=0, abort_start_ns=t-10**9,
                                    world_end_ns=t+2*10**9, groups_end_ns=t+5*10**9)
        space["train_step"](None, i, state, cfg)
        cfg.consumed_train_samples += gbs
        space["training_log"](i+1)
        if controller.done:
            break
    assert controller.done and restored == [7] * len(events)
    assert prefix == [int(16 * e["offset"]) for e in events]
    marks = [e for e in emitted if e["event"] == "chain_fault"]
    commits = [e for e in emitted if e["event"] == "commit"]
    if timed:
        origin = commits[19]["interval_end_s"]
        assert len(commits) == 262
        assert [m["injection_s"] - origin for m in marks] == [600, 1200, 1800, 2400]
        assert all(m["scheduled_injection_s"] == m["injection_s"] for m in marks)
    else:
        assert len(commits) == 32 and [e["iteration"] for e in marks] == [21, 27]
    recoveries = [e for e in emitted if e["event"] == "chain_recovery"]
    assert [e["fault_index"] for e in recoveries] == list(range(1, len(events)+1))
    assert all((e["abort_s"], e["world_rebuild_s"], e["group_build_s"]) == (1, 2, 3) for e in recoveries)
    assert [e["samples"] for e in commits] == batches[:len(commits)]
    assert observer.next_window([1., 1.], False) is None
    assert observer.next_window([1., 1., 1.], False) == 1.
    assert observer.next_window([1., 2., 1., 1., 1.], False) is None
    assert observer.next_window([1., 2.] * 3, True) < 0


def test_scale_paths_and_256_groups(monkeypatch):
    monkeypatch.setattr(chain_run, "load_path", lambda _, name, mtti, library: mtti)
    jobs = chain_run.chain_jobs(None, None)
    assert jobs == {name: 600 for name in t3_fast.FORMAL}
    assert list(chain_run.chain_jobs(None, None, group=1)) == ["A-11", "B-11"]
    assert list(chain_run.chain_jobs(None, None, group=2)) == ["A-22", "A-33"]
    assert chain_run.chain_jobs(None, None, "A-11-w64", 64) == {"A-11-w64": 2400}
    assert chain_run.chain_jobs(None, None, "B-11-w128", 128) == {"B-11-w128": 1200}
    with pytest.raises(ValueError, match="wrong stream"):
        chain_run.chain_jobs(None, None, "A-11-1200")


def test_w64_pinned_dp_still_checks_commit_hash_and_shared_samples(tmp_path, monkeypatch):
    path = tmp_path / "dp_sync.json"
    commit, _ = chain_run.W64_DP
    monkeypatch.setattr(chain_run, "source_identity", lambda: dict(commit="a" * 40))
    monkeypatch.setattr(chain_run, "CACHE", tmp_path)
    monkeypatch.setattr(chain_run, "validate_dp_sync", lambda data, world: data)
    write_json(tmp_path / "cache.json", {"id": 1234})
    record = dict(commit=commit, cache_sha256=chain_run.sha(tmp_path / "cache.json"))

    def seal():
        write_json(path, record)
        (tmp_path / "SHA256SUMS").write_text(f"{chain_run.sha(path)}  dp_sync.json\n")

    seal()
    monkeypatch.setattr(chain_run, "W64_DP", (commit, chain_run.sha(path)))
    assert chain_run.checked_dp(path) == record
    write_json(tmp_path / "cache.json", {"id": 5678})
    with pytest.raises(ValueError, match="shared samples"):
        chain_run.checked_dp(path)
    write_json(tmp_path / "cache.json", {"id": 1234})
    record["other"] = True
    seal()
    with pytest.raises(ValueError, match="commit"):
        chain_run.checked_dp(path)
    record["commit"] = "b" * 40
    seal()
    monkeypatch.setattr(chain_run, "W64_DP", (commit, chain_run.sha(path)))
    with pytest.raises(ValueError, match="commit"):
        chain_run.checked_dp(path)


def test_reuse_w64_checks_both_archives_and_runs_only_new_t3_main(tmp_path, monkeypatch):
    calls = []
    head = "a" * 40
    monkeypatch.setattr(chain_suite, "RUNS", tmp_path)
    monkeypatch.setattr(chain_suite.subprocess, "check_output", lambda cmd, **kw: head if "HEAD" in cmd else "")
    monkeypatch.setattr(chain_suite.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(chain_suite, "run_controller", calls.append)
    argv = ["chain_suite", "2", "--jobid", "1234", "--commit", head, "--reuse-w64"]
    monkeypatch.setattr(sys, "argv", argv)
    root = tmp_path / "soft_chain_w64_aaaaaaa_main"
    root.mkdir()
    for label in ("A", "B"):
        (root / f"{label}-11-w64.tar.gz.sha256").touch()
    for suffix, part, checksum in chain_suite.W64_PACKAGES:
        old = tmp_path / f"soft_chain_w64_5358fc6_{suffix}"
        (old / part).mkdir(parents=True)
        receipt = old / part / "SHA256SUMS"
        receipt.write_text("original")
        with tarfile.open(old / (part + ".tar.gz"), "w:gz") as archive:
            archive.add(receipt, arcname=part + "/SHA256SUMS")
        sidecar = old / (part + ".tar.gz.sha256")
        sidecar.write_text(f"{checksum}  {part}.tar.gz\n")
    chain_suite.main()
    t3, main = [cmd for cmd in calls if cmd[0] == sys.executable]
    assert [t3[3], main[3]] == ["t3", "main"]
    assert t3[t3.index("--dp-sync")+1] == tmp_path / "soft_chain_w64_5358fc6_t0/t0-14b/dp_sync.json"
    assert main[main.index("--smoke")+1] == tmp_path / "soft_chain_smoke_aaaaaaa"
    assert main[main.index("--paths")+1] == tmp_path / "soft_chain_w64_aaaaaaa_t3/report"
    assert [cmd[-1] for cmd in calls if cmd[0] == "sha256sum"][:4] == [
        "t0-14b.tar.gz.sha256", "SHA256SUMS", "reference-14b.tar.gz.sha256", "SHA256SUMS"]
    receipt.write_text("other")
    with pytest.raises(ValueError, match="manifest"):
        chain_suite.main()
    sidecar.write_text("other")
    with pytest.raises(ValueError, match="checksum"):
        chain_suite.main()
    argv[1] = "3"
    with pytest.raises(SystemExit):
        chain_suite.main()


def test_resume_needs_matching_table_samples_and_verified_archive(tmp_path, monkeypatch):
    import chain_report

    root = tmp_path / "A-11"
    run = root / "run"
    cache = tmp_path / "cache"
    write_json(cache / "cache.json", {"id": 1234})
    monkeypatch.setattr(chain_run, "CACHE", cache)
    monkeypatch.setattr(chain_run, "source_identity", lambda: dict(commit="same"))
    monkeypatch.setattr(chain_run, "chain_spec", lambda run, table, library: dict(digest=digest(table)))
    table = {"mtti_s": 600}
    write_json(run / "spec.json", dict(digest=digest(table)))
    write_json(run / "provenance.json", dict(source=dict(commit="same")))
    write_json(run / "shared_samples.json", dict(cache_sha256=chain_run.sha(cache / "cache.json")))
    write_json(run / "measurements/decision_table.json", table)
    write_json(run / "table.json", table)
    write_json(run / "chain_summary.json", dict(status="ok"))
    monkeypatch.setattr(chain_report, "verify", lambda run: read_json(run / "chain_summary.json"))
    assert not chain_run.completed(tmp_path, "A-11", table, None)
    chain_run.package(root, chain_run.EVIDENCE)
    assert chain_run.completed(tmp_path, "A-11", table, None)["sha256"] == chain_run.sha(tmp_path / "A-11.tar.gz")
    assert not chain_run.completed(tmp_path, "A-11", {"mtti_s": 1200}, None)
    write_json(run / "chain_summary.json", dict(status="failed"))
    assert not chain_run.completed(tmp_path, "A-11", table, None)
    write_json(run / "chain_summary.json", dict(status="ok"))
    (tmp_path / "A-11.tar.gz.sha256").write_text("bad")
    assert not chain_run.completed(tmp_path, "A-11", table, None)
    with pytest.raises(FileExistsError):
        chain_run.package(root, chain_run.EVIDENCE)


def test_split_smoke_launch_uses_one_world_and_two_probes(tmp_path, monkeypatch):
    import allocation_pool
    import launcher
    import shared_samples

    monkeypatch.setattr(t3_fast, "checked_probe", lambda _: True)
    t3_fast.run(tmp_path / "paths", None, None, True)
    table = t3_fast.load_path(tmp_path / "paths", "smoke", 600, None)
    path = chain_run.manifest(tmp_path / "smoke", table, None)
    run = tmp_path / "smoke/run"
    nodes = ["a", "z"]
    pool = dict(nodes=nodes, by_node={"a": "22", "z": "11"}, jobids=["11", "22"], minutes=15, margin=30,
                remaining_s={"11": 4000, "22": 4500}, placement=allocation_pool.placement(nodes, [], []))
    plan = launcher.run_spec(path, "22", "a,z", dry_run=True, pool=pool)
    assert plan["nodes"] == nodes and set(plan["sruns"]) == {"11", "22"}
    assert all(cmd[-1] == str(run / "attempts/0/attempt.json") for cmd in plan["sruns"].values())
    assert plan["training_argv"] == launcher.run_spec(path, "22", "a,z", dry_run=True)["training_argv"]
    monkeypatch.setattr(launcher.Path, "is_relative_to", lambda *a: True)
    monkeypatch.setattr(shared_samples, "CACHE", tmp_path)
    monkeypatch.setattr(shared_samples, "verify", lambda _: "verified")
    write_json(tmp_path / "cache.json", {"batch_sha256": []})
    probed = []

    def check(_run, hosts, cmd):
        job = pool["by_node"][hosts[0]]
        assert "--jobid=" + job in cmd and cmd[cmd.index("-w")+1] == hosts[0]
        probed.append(job)
        return []

    def current(job, required):
        assert required == 2700
        return 3850, [n for n in nodes if pool["by_node"][n] == job]

    def supervise(selected, commands, cids, out, timeout, provenance):
        assert probed == ["22", "11"] and list(cids) == nodes
        assert commands == plan["sruns"] and selected["remaining_s"] == {"11": 3850, "22": 3850}
        assert read_json(provenance)["jobids"] == ["22", "11"]
        for i in range(2):
            cmd = launcher.torch_argv(path, run / "attempts/0/attempt.json", i)
            assert cmd[cmd.index("--master-addr")+1] == "a"
            assert cmd[cmd.index("--nnodes")+1] == "2"
            assert cmd[cmd.index("--node-rank")+1] == str(i)
            assert str(run / "attempts/0/rendezvous.json") in cmd
        return 0

    monkeypatch.setattr(launcher.preflight, "inspect_all", check)
    monkeypatch.setattr(allocation_pool, "read_job", current)
    monkeypatch.setattr(launcher.slurm_steps, "supervise", supervise)
    clean = []
    monkeypatch.setattr(launcher, "verify_cleanup", lambda *a: clean.append(a))
    assert launcher.run_spec(path, "22", "a,z", pool=pool)["status"] == "exited"
    assert clean == [([run / f"attempts/0/node-{i}.cid" for i in range(2)], run / "attempts/0/rendezvous.json", True)]


def test_jobids_forwarded_to_reference_main_and_smoke(tmp_path, monkeypatch):
    calls = []
    head = "a" * 40
    monkeypatch.setattr(chain_suite, "RUNS", tmp_path)
    monkeypatch.setattr(chain_suite.subprocess, "check_output", lambda cmd, **kw: head if "HEAD" in cmd else "")
    monkeypatch.setattr(chain_suite.subprocess, "run", lambda *a, **kw: None)
    monkeypatch.setattr(chain_suite, "run_controller", calls.append)
    root = tmp_path / "soft_chain_w128_aaaaaaa_main"
    root.mkdir()
    for label in ("A", "B"):
        (root / f"{label}-11-w128.tar.gz.sha256").touch()
    argv = ["chain_suite", "3", "--commit", head, "--jobids", "22,11", "--margin-minutes", "45",
            "--exclude-nodes", "a14r4n15,a14r4n16"]
    monkeypatch.setattr(sys, "argv", argv)
    chain_suite.main()
    assert len(calls) == 4 and all(cmd[-6:] == argv[-6:] for cmd in calls)
    assert calls[1][calls[1].index("--t0-source")+1] == tmp_path / "soft_chain_w128_aaaaaaa_t0/source.json"
    argv.append("--split-smoke")
    with pytest.raises(SystemExit):
        chain_suite.main()
    argv[1] = "1"
    chain_suite.main()
    assert calls[-1][3] == "smoke" and calls[-1][-3:] == argv[-3:]
    argv[-2] = "a14r4n[15-16]"
    with pytest.raises(SystemExit):
        chain_suite.main()


def test_changed_nodes_rebuild_with_report(tmp_path):
    import allocation_pool
    import chain_report

    run = tmp_path / "smoke"
    chain_report.synthetic(run)
    placement = allocation_pool.placement(["n1", "n2"], ["n2", "n3"], ["n1", "n2"])
    assert placement["changed_from_t0"] and not placement["changed_from_previous"]
    write_json(run / "provenance.json", dict(placement=placement))
    table = read_json(run / "measurements/decision_table.json")
    assert chain_report.aggregate(run, table)["placement"] == placement
    assert chain_report.verify(run)["placement"] == placement
