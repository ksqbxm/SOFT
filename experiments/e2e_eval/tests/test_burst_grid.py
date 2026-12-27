"""Healthy-start, one-event physical loss. No stochastic re-mapping or extra optimizer steps."""
from types import SimpleNamespace

import pytest

from experiments.e2e_eval import chain_planner as cp
from experiments.e2e_eval.config import (LR_DECAY_ITERS, MODELS, chain_spec,
                                         digest, layout, read_json)
from experiments.e2e_eval.faults.gen_sequences import (BURST_SHA256,
                                                       BURST_V3_SHA256, BURSTS,
                                                       burst_trace,
                                                       registered_burst,
                                                       resolve_event)
from experiments.e2e_eval.shared_samples import applies
from scripts import chain_run, t3_fast

GRID = {64: [1, 2, 4, 8], 128: [1, 4, 8, 16], 256: [1, 8, 16, 32]}


@pytest.mark.parametrize("world,count", [(w, n) for w in GRID for n in [None, *GRID[w]]])
@pytest.mark.parametrize("model", ["8b", "14b", "32b"])
def test_launch_single_burst(tmp_path, world, count, model):
    case = f"S{count}" if count else None
    name = case or BURSTS[world]
    mtti = 153600 // world
    trace, sha = t3_fast._case(name, mtti, model, case)
    assert sha == (BURST_V3_SHA256 if case else BURST_SHA256)
    event, = trace["events"]
    n = count or world//8
    ranks = [r for node in (1, 5, 9, 13) for r in range(node*8, node*8+8)][:n]
    if n == 1:
        ranks = [world//8 + 1]
    assert event["target_ranks"] == ranks and event["offset"] == 0.20239074186485384
    active = set(range(world))
    resolved = resolve_event(event, active, active, world, burst=True)
    assert resolved["failed_ranks"] == resolved["active_victims"] == ranks
    assert resolved["lost_fraction"] == n/world
    assert resolved["cumulative_lost"] == n
    with pytest.raises(ValueError):
        resolve_event(event, active - {ranks[0]}, active, world, burst=True)
    with pytest.raises(ValueError):
        resolve_event(dict(event, target_ranks=ranks[:-1]), active, active, world, burst=True)
    table = dict(sequence_id=name, model=model, world_size=world, gbs=4*world, padded_vocab_size=152576,
                 sequence_sha256=sha, fault_stream_version=3, mtti_s=mtti, budget_gib=30.6,
                 calibration_digest=digest("library"), events=[resolved],
                 initial_layout=layout(dict(MODELS[model], tp=4, pp=8), world, gbs=4*world))
    assert registered_burst(table) == trace
    with pytest.raises(ValueError):
        chain_spec(tmp_path, dict(table, sequence_sha256="0"*64), tmp_path / "lib")
    job = SimpleNamespace(root=tmp_path, job="1234", nodes=[f"n{i}" for i in range(world//8)], dry=True)
    chain_run.measure(job, name, table, tmp_path / "lib")
    spec = read_json(tmp_path / name / "config/spec.json")
    assert applies(spec) and spec["train_iters"] == 29 and spec["checkpoint_interval"] == 0
    assert spec["faults"] == [dict(event_id=0, iteration=20, kill_ranks=ranks, offset=event["offset"])]
    plan = read_json(tmp_path / name / "preview.json")
    args = plan["training_argv"]
    assert args[args.index("--lr-decay-iters")+1] == str(LR_DECAY_ITERS[world])
    assert args[args.index("--num-layers")+1] == str(MODELS[model]["layers"])
    assert args[args.index("--global-batch-size")+1] == str(4*world)
    assert plan["environment"].get("NCCL_MAX_NCHANNELS") == ("16" if world == 256 else None)


def test_burst_calibration_guard():
    trace = burst_trace(128, "32b")
    dp = dict(dp=4, model="32b")
    for change, record in (({}, dict(dp, dp=2)), ({}, dict(dp, model="8b")),
                           (dict(sequence_id="S8"), dp), (dict(events=[]), dp)):
        with pytest.raises(ValueError, match="burst"):
            cp.replay("32b", 8, dict(trace, **change), 1200, 30.6, dict(model_name="32b"),
                      global_uniform=True, dp_sync=record)


@pytest.mark.parametrize("case", [None, "S1", "S8", "S32"])
def test_burst_t3_preview(tmp_path, monkeypatch, case):
    batch = chain_run.batch
    monkeypatch.setitem(batch.NODE_COUNTS, "chain", 1)
    monkeypatch.setitem(batch.CHAIN_PARTS, "chain", 1)
    suite = batch.Collection(SimpleNamespace(only=("chain",), output=tmp_path / "out", dry_run=True))
    chain_run.fast_paths(suite, tmp_path / "library", False, dp_sync=tmp_path / "dp_sync.json",
                         model="32b", world_size=256, burst=case is None, burst_case=case)
    cmd = suite.plan[-1]["argv"]
    assert ("--burst" in cmd) == (case is None)
    if case:
        assert cmd[cmd.index("--burst-case")+1] == case
    assert "--gres=none" in cmd and "--cpus-per-task=1" in cmd
    assert cmd[cmd.index("--model")+1] == "32b"


@pytest.mark.parametrize("world,case", [(64, "S16"), (128, "S2"), (256, "S4")])
def test_wrong_burst_case(world, case):
    with pytest.raises(ValueError, match="invalid burst"):
        t3_fast._case(case, 153600//world, "8b", case)
    with pytest.raises(ValueError, match="burst"):
        registered_burst(dict(sequence_id=case, world_size=world, model="8b",
                              mtti_s=153600//world, sequence_sha256=BURST_SHA256))
