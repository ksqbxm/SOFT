"""CPU coverage of paired t0 manifests and HBM comparison."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.e2e_eval import config
from scripts import batch4_cluster as cluster
from scripts.split64 import compare, snapshots


def test_pair_preview_and_production_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("NU_DISABLE_SPLIT_GROUP", "0")
    suite = cluster.Collection(SimpleNamespace(dry_run=True, output=tmp_path / "pair", only=("split64",),
                                               world_size=64, build_missing_index=True))
    cluster.dataset_preflight(suite, ("split64",))
    cluster.run_matrix(suite, ("split64",))
    _, disabled, enabled = suite.plan
    assert len(suite.nodes) == 8
    one, zero = [config.read_json(Path(x["spec"])) for x in (disabled, enabled)]
    assert one["contract"] == zero["contract"]
    assert one["env"] == config.ENV and one["env"]["NU_DISABLE_SPLIT_GROUP"] == "1"
    assert zero["env"] == dict(config.ENV, NU_DISABLE_SPLIT_GROUP="0")
    assert one["config_id"] != zero["config_id"]
    for row, spec in ((disabled, one), (enabled, zero)):
        assert spec["train_iters"] == 20 and spec["gbs"] == 256 and not spec["faults"]
        assert row["result"]["environment"] == spec["env"]
        assert not spec["checkpoint_interval"] and "--save" not in row["result"]["training_argv"]
    for change in (dict(mode="t0-14b"), dict(world_size=128), dict(env=one["env"])):
        with pytest.raises(ValueError):
            config.validate_spec(dict(zero, **change))


@pytest.mark.parametrize("disabled", ("0", "1"))
def test_pair_first_forward_receives_original_train_arguments(monkeypatch, disabled):
    import sys

    import chain_observer
    import entrypoint
    import torch

    cfg = SimpleNamespace(nonuniform_parallel_rank=SimpleNamespace(replica_id=0, stage_id=0, tp_rank=1),
                          global_batch_size=256, micro_batch_size=1, train_iters=20, consumed_train_samples=0,
                          overlap_grad_reduce=False, padded_vocab_size=152576, timing_log_level=0)
    spec = dict(mode="split64-" + disabled, case_id="no_fault", method="soft", gbs=256,
                overlap_grad_reduce=False, faults=[], contract=dict(recompute=None, padded_vocab_size=152576,
                                                                   rank_mapping=[None, [0, 0, 1]]))
    def event(**kwargs):
        return SimpleNamespace(record=lambda: None, elapsed_time=lambda other: 1., query=lambda: True)

    monkeypatch.setenv("NU_DISABLE_SPLIT_GROUP", disabled)
    monkeypatch.setitem(sys.modules, "megatron.training", SimpleNamespace(get_args=lambda: cfg))
    monkeypatch.setattr(torch.distributed, "group", SimpleNamespace(
        WORLD=SimpleNamespace(bound_device_id=None if disabled == "1" else 1)))
    monkeypatch.setattr(torch.distributed, "split_group", lambda: True, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "Event", event)
    for name in ("max_memory_reserved", "max_memory_allocated", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda: 0)
    monkeypatch.setattr(entrypoint, "observe_forward", lambda fn, samples: fn)
    monkeypatch.setattr(chain_observer, "observe_sync", lambda cfg, grad: grad.extend([event()] * 4))
    rows = []
    rec = SimpleNamespace(rank=1, emit=lambda kind, **kw: rows.append((kind, kw)))
    space = {}
    exec("""
def train(): pass
def train_step(forward_step_func, model, iteration, config):
    assert forward_step_func == "fwd" and config == "cfg"
    return {}, False
def training_log(iteration): pass
def _maybe_setup_nonuniform_parallel_prototype_fault_injection(event): pass
def reconfigure_nonuniform_parallel_process_groups(): pass
def get_or_create_nonuniform_parallel_group(): pass
def launch_async_segments(): pass
def _run_nonuniform_parallel_prototype_elastic_recovery(): pass
""", space)
    entrypoint.install_hooks(space, spec, dict(physical_ranks=[0, 1], next_event=0, attempt=0), rec)
    if disabled == "0":
        torch.distributed.split_group()
    space["train_step"]("fwd", [], 0, "cfg")
    assert dict(rows)["split_policy"]["split_calls"] == int(disabled == "0")


@pytest.mark.parametrize("mode,world", [("split64-1", 64), ("split64-0", 64), ("t0-14b", 128)])
def test_rank_logs_survive_controller_validation(tmp_path, mode, world):
    """Start before read_events, not at the already-merged events.jsonl."""
    from entrypoint import Recorder

    from scripts.chain_stages import memory_report

    manifest = config.generate(tmp_path, world, 1, mode, models=("14b",), methods=("soft",),
                               cases=("no_fault",), calibration_mode="build")
    spec = config.read_json(config.read_json(manifest)["runs"][0])
    run = Path(spec["output_dir"])
    attempt = run / "attempts/0"
    config.write_json(run / "spec.json", spec)
    config.write_json(run / "provenance.json", dict(source=dict(commit="a"*40, dirty=False)))
    config.write_json(run / "evidence.json", dict(input_sha256={"dataset": "test"}, effective_model=spec["model"],
                                                   overlap_grad_reduce=False))
    config.write_json(attempt / "attempt.json", dict(attempt=0, physical_ranks=list(range(world))))
    gbs = spec["gbs"]
    batches = [[[i, 2048, f"{i:064x}"] for i in range(start, start+128)] for start in range(0, gbs*20, 128)]
    config.write_json(run / "shared_samples.json",
                      dict(cache_sha256="b"*64, batch_sha256=[config.digest(batch) for batch in batches]))
    disabled = config.SPLIT_T0.get(mode)
    for rank, location in enumerate(spec["contract"]["rank_mapping"]):
        recorder = Recorder(attempt / "events", rank, 0)
        emit = recorder.emit
        hbm = dict(pid=100+rank, allocated_bytes=300, reserved_bytes=500, capacity_bytes=1000,
                   free_bytes=200, outside_allocator_bytes=300)
        with recorder.handle:
            emit("runtime", physical_rank=rank, local_device=rank%8, hostname=str(rank//8), memory_bytes=1000)
            emit("recovery_hbm", iteration=0, phase="training_ready", **hbm)
            if disabled is not None:
                emit("split_policy", disabled=disabled, world_bound=disabled == "0", split_calls=int(disabled == "0"))
            emit("train_ready", iteration=0, consumed_samples=0, setup_peak_allocated_bytes=300,
                 setup_peak_reserved_bytes=500)
            for i in range(20):
                step = dict(iteration=i+1, skipped=False, recovery=False, duration_s=1)
                emit("step_start", iteration=i+1)
                emit("step_end", **step)
                emit("commit", **step, consumed_samples=(i+1)*gbs, interval_start_s=i, interval_end_s=i+1,
                     commit_interval_s=1, peak_allocated_bytes=300, peak_reserved_bytes=500,
                     rank_location=location, padded_vocab_size=152576, loss=2.5 if location[1] == 7 else None,
                     learning_rate=1e-5, dp_sync=dict(ready_s=.25, done_s=.5, grad_bytes=1024),
                     samples=batches[i*(world//32)+location[0]] if location[1:] == [0, 0] else [])
            emit("recovery_hbm", iteration=20, phase="commit", **hbm)
            emit("process_complete")

    result = cluster.launcher.finish(run, 0, [], 0)
    assert result["status"] == "ok", result["issues"][:3]
    report = memory_report(run)
    assert report["steps"] == 20 and report["world_size"] == world
    if disabled is not None:
        assert snapshots(run, disabled, report["cards"])["commit"] == dict.fromkeys(range(world), 300)
    else:
        events = (run / "measurements/events.jsonl").read_text().splitlines()
        assert sum(json.loads(line)["event"] == "recovery_hbm" for line in events) == 2*world


def test_recovery_wave_evidence_and_rejected_records(tmp_path):
    from entrypoint import Recorder
    from parse_logs import read_events

    recorder = Recorder(tmp_path / "attempts/0/events", 0, 0)
    with recorder.handle:
        for phase in ("donor", "intra"):
            recorder.emit("recovery_waves", phase=phase, iteration=21, drained_waves=38,
                          max_staging_bytes=33553920, reused_self_bytes=0, retire_source=True,
                          remaining_source_keys=0)
        recorder.emit("split_policy", disabled="1", world_bound=False, split_calls=-1)
        recorder.emit("recovery_hbm", iteration=0, phase="training_ready")
        recorder.emit("not_a_real_event")
    rows, errors = read_events(tmp_path)
    assert [r["phase"] for r in rows] == ["donor", "intra"]
    assert len(errors) == 3 and "split_calls" in errors[0] and "missing or invalid" in errors[1]
    assert "unknown event" in errors[2]


def test_compare_matched_rank_differences_and_missing_policy(tmp_path):
    folder = tmp_path / "measurements"
    folder.mkdir()
    cards = [dict(capacity_bytes=1000)] * 64
    rows = []
    for rank in range(64):
        rows.append(dict(event="split_policy", rank=rank, attempt=0, disabled="0", world_bound=True, split_calls=13))
        for phase, step in (("training_ready", 0), ("commit", 20)):
            rows.append(dict(event="recovery_hbm", rank=rank, attempt=0, phase=phase, iteration=step,
                             allocated_bytes=300, reserved_bytes=500, free_bytes=200 + rank,
                             capacity_bytes=1000, outside_allocator_bytes=300 - rank))
    file = folder / "events.jsonl"
    file.write_text("".join(json.dumps(row) + "\n" for row in rows))
    on = snapshots(tmp_path, "0", cards)
    off = {k: {r: v + 50 for r, v in vs.items()} for k, vs in on.items()}
    nodes = [str(i) for i in range(8)]
    trials = {"0": dict(hbm=on, identity=nodes), "1": dict(hbm=off, identity=nodes)}
    result = compare(trials, nodes)
    assert result["phases"]["training_ready"]["paired_median_saved_bytes"] == 50
    assert result["phases"]["commit"]["enabled_max_bytes"] == 300
    trials["1"]["identity"] = nodes[::-1]
    with pytest.raises(ValueError, match="placement"):
        compare(trials, nodes)
    with pytest.raises(ValueError, match="policy"):
        snapshots(tmp_path, "1", cards)
    file.write_text("".join(json.dumps(row) + "\n" for row in rows[1:]))
    with pytest.raises(ValueError, match="missing"):
        snapshots(tmp_path, "0", cards)
