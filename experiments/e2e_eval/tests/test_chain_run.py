"""Controller preview, live window timing, paused training and shared-batch checks on CPU."""
import sys
from types import SimpleNamespace as NS

import pytest

from experiments.e2e_eval.config import digest, read_json, write_json
from scripts import chain_run, t3_fast


def test_two_node_launch_preview(tmp_path):
    out = tmp_path / "paths"
    t3_fast.run(out, None, None, True)
    table = t3_fast.load_path(out, "smoke", 600, None)
    job = NS(root=tmp_path, job="1234", nodes=["n0", "n1"], dry=True)
    chain_run.measure(job, "smoke", table, None)
    preview = read_json(tmp_path / "smoke/preview.json")
    argv = preview["training_argv"]
    assert argv[argv.index("--nonuniform-overlap-grad-reduce")+1] == "off"
    assert argv[argv.index("--global-batch-size")+1] == "128"
    assert "--nonuniform-parallel-prototype-elastic-config" in argv
    assert not any("profile" in arg or "timing-log" in arg for arg in argv)
    assert preview["environment"]["TORCH_COMPILE_DISABLE"] == "1"
    assert preview["environment"]["NU_PREALLOC_VRAM_GB"] == "36"
    assert len(preview["attempt"]["physical_ranks"]) == 16
    with pytest.raises(FileExistsError):
        chain_run.measure(job, "smoke", table, None)


def test_t3_parallel_and_import(tmp_path, monkeypatch):
    batch = chain_run.batch
    monkeypatch.setitem(batch.NODE_COUNTS, "chain", 1)
    monkeypatch.setitem(batch.CHAIN_PARTS, "chain", 1)
    suite = batch.Collection(NS(only=("chain",), output=tmp_path / "out", dry_run=True))
    chain_run.fast_paths(suite, tmp_path / "lib", False)
    check, work = (x["argv"] for x in suite.plan)
    assert check[-2:] == ["scripts/cpu_import_smoke.py", "chain"]
    assert "--cpus-per-task=8" in work
    for cmd in (check, work):
        assert "--gres=none" in cmd and "--privileged" not in cmd
        assert "/opt/hyhal:/opt/hyhal:ro" in cmd and all(x+"=" in cmd for x in batch.CPU_ENV)


def test_prefix_and_commit_hooks(tmp_path, monkeypatch):
    """Drive two transitions through the real recorder hooks, using a simulated rank and clocks."""
    import chain_observer as observer
    import entrypoint
    import torch

    events = [dict(offset=.25, predicted_recovery_peak_bytes=200, active_victims=[13]),
              dict(offset=.6, predicted_recovery_peak_bytes=200, active_victims=[10])]
    table = dict(events=events, mtti_s=600, initial_layout=dict(replicas=[dict(stages=[dict(ranks=[1])])]))
    events[-1]["active_ranks"] = [1, 3]
    write_json(tmp_path / "table.json", table)
    batches = [[[j, 2048, digest(j)] for j in range(128*i, 128*i+128)] for i in range(40)]
    hashes = list(map(digest, batches))
    write_json(tmp_path / "shared_samples.json", dict(batch_sha256=hashes))
    with pytest.raises(ValueError, match="step 2"):
        observer.check_initial([batches], hashes[:1]+["wrong"]+hashes[2:])
    spec = dict(output_dir=str(tmp_path), env={"SOFT_CHAIN_TABLE": str(tmp_path / "table.json")},
                table_digest=digest(table), mode="chain", method="soft", gbs=128,
                faults=[], contract=dict(recompute=None), overlap_grad_reduce=False)
    emitted = []
    rec = NS(rank=1, runtime_identity=dict(memory_bytes=512),
             emit=lambda ev, **kw: emitted.append(dict(event=ev, **kw)))
    cfg = NS(consumed_train_samples=0, timing_log_level=0, overlap_grad_reduce=False, global_batch_size=128,
             micro_batch_size=1, padded_vocab_size=152576, sequence_parallel=False, recovery_mtti_seconds=600,
             seq_length=2048, decoder_seq_length=2048, finalize_model_grads_func="finalize")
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
    cursor = NS(duration=2.)
    space = dict(batches=batches, clock=clock, cursor=cursor, torch=torch, get_num_microbatches=lambda: 16,
                 get_active_nonuniform_parallel_runtime=lambda: NS(advance_membership_epoch=lambda **k: None))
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

    def signal():
        clock.now += controller.reference * controller.current["offset"]
        controller._signal()

    monkeypatch.setattr(observer, "threading", NS(Timer=lambda *a: NS(start=signal, join=lambda: None)))
    prefix = []

    def partial(**kw):
        assert cfg.finalize_model_grads_func is None
        prefix.append(kw["num_microbatches"])

    for i in range(36):
        state = None
        if i == controller.next_iteration:
            assert i in (20, 28)
            controller.before_iteration(i, object(), [NS(zero_grad_buffer=lambda: None)],
                                        NS(zero_grad=lambda: None), cfg, None, None, partial, None, None, cfg)
            assert cfg.finalize_model_grads_func == "finalize"
            state = NS(timings_ns=dict.fromkeys(("abort_start_ns", "abort_end_ns", "decision_start_ns",
                "decision_end_ns", "world_start_ns", "world_end_ns", "groups_end_ns"), clock.perf_counter_ns()))
            state.timings_ns.update(donor=0, transfer_ns=0, barrier_ns=0)
        space["train_step"](None, i, state, cfg)
        cfg.consumed_train_samples += 128
        space["training_log"](i+1)
    assert controller.done and restored == [7, 7] and prefix == [4, 9]
    assert [e["iteration"] for e in emitted if e["event"] == "chain_fault"] == [21, 29]
    assert [e["fault_index"] for e in emitted if e["event"] == "chain_recovery"] == [1, 2]
    assert [digest(e["samples"]) for e in emitted if e["event"] == "commit"] == hashes[:36]
    assert observer.next_window([1., 2., 1., 1., 1.], False) is None
    assert observer.next_window([1., 2.] * 5, True) < 0
