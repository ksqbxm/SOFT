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
