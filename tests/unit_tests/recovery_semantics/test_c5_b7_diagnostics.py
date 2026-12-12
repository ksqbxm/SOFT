import gc
from types import SimpleNamespace

import pytest
import torch

from experiments.e2e_eval.recovery_diagnostics import install_b7_replay
from hcu_megatron.training.recovery_memory import local_state
from scripts.summarize_rccl_first import summarize


def test_old_storage_weak_inventory():
    model = torch.nn.Linear(3, 2)
    state = SimpleNamespace(optimizer=SimpleNamespace(state={}))
    size, old = local_state([model], state)
    assert size["parameters"] == 32
    assert all(not ref.expired() for ref, _, _ in old.values())
    del model
    gc.collect()
    assert all(ref.expired() for ref, _, _ in old.values())


def test_nested_observed_host_intervals():
    events = [dict(event=n, iteration=3, clock_id="host:5", monotonic_ns=t)
              for n,t in [("step_start", 10), ("step_end", 30)]]
    lines = ["begin 1 5 3 ncclAllReduce 0xa", "begin 5 5 3 init 0", "begin 13 5 3 connect 0",
             "end 16 5 3 connect", "end 20 5 3 init", "end 33 5 3 ncclAllReduce"]
    assert summarize(events, lines)[0]["observed_nested_native_host_s"] == 10 / 1e9
    assert summarize(events, [lines[0], lines[-1]])[0]["observed_nested_native_host_s"] is None
    with pytest.raises(ValueError, match="incomplete"):
        summarize(events, lines[:-1])


def test_native_group_end_keeps_queued_ops_and_separate_init():
    events = [dict(event=n, iteration=4, clock_id="host:7", monotonic_ns=t)
              for n, t in [("step_start", 1), ("step_end", 30)]]
    lines = [
        "begin 2 7 1 ncclCommInitRank 0", "begin 3 7 1 connect 0", "end 4 7 1 connect",
        "end 5 7 1 ncclCommInitRank 0xaa 0", "begin 6 7 1 ncclGroupStart 0",
        "end 7 7 1 ncclGroupStart", "begin 8 7 1 ncclAllReduce 0xaa 2048 6",
        "end 9 7 1 ncclAllReduce", "begin 10 7 1 ncclGroupEnd 0",
        "begin 11 7 1 connect 0", "end 14 7 1 connect", "end 16 7 1 ncclGroupEnd",
        "begin 18 7 1 ncclAllReduce 0xaa 2048 6", "end 21 7 1 ncclAllReduce",
    ]
    summary, = summarize(events, list(reversed(lines)))
    assert summary["observed_nested_native_host_s"] == 3e-9
    init, inside = [entry for entry in summary["native_intervals"] if entry["name"] == "connect"]
    assert init["enclosing_init_comm"] == "0xaa" and init["parent_collective"] is None
    assert inside["parent_collective"]["op"] == "ncclAllReduce"
    first, later = summary["collective_calls"]
    assert first["first_after_observed_init"] and first["same_operation_ordinal"] == 1
    assert later["same_operation_ordinal"] == 2 and later["first_after_observed_init"] is False


def test_native_multiple_comms_in_group_are_ambiguous():
    events = [dict(event=n, iteration=3, clock_id="host:7", monotonic_ns=t)
              for n, t in [("step_start", 0), ("step_end", 21)]]
    lines = ["begin 1 7 1 ncclGroupStart 0", "end 2 7 1 ncclGroupStart",
             "begin 3 7 1 ncclSend 0xaa", "end 4 7 1 ncclSend",
             "begin 5 7 1 ncclRecv 0xbb", "end 6 7 1 ncclRecv",
             "begin 7 7 1 ncclGroupEnd 0", "begin 8 7 1 connect 0",
             "end 9 7 1 connect", "end 10 7 1 ncclGroupEnd"]
    summary, = summarize(events, lines)
    interval, = summary["native_intervals"]
    assert interval["parent_collective"] is None
    assert [c["comm"] for c in interval["queued_collectives"]] == ["0xaa", "0xbb"]
    assert summary["collective_calls"][0]["first_after_observed_init"] is None


def test_replay_uses_b2_layout(monkeypatch):
    from hcu_megatron.features_manager.nonuniform import \
        nonuniform_recovery_engine as engine

    spec = dict(mode="smoke", model_name="8b", world_size=32, case_id="single_gpu", diagnostic=True, method="soft")
    from megatron.core.nonuniform_parallel_layout import \
        NonuniformParallelLayout

    from experiments.e2e_eval.config import MODELS, layout

    source = NonuniformParallelLayout.from_dict(layout(MODELS["8b"], 32))
    monkeypatch.setattr(engine, "_planner_decision", engine._planner_decision)
    install_b7_replay(spec)
    result = engine._planner_decision(source, {13}, SimpleNamespace(micro_batch_size=1), {}, 0)
    first, healthy = result.target_layout.replicas
    assert first.stages[-1].tp_ranks == (15,)
    assert (first.num_microbatches, healthy.num_microbatches) == (15, 17)
    with pytest.raises(ValueError, match="diagnostic"):
        install_b7_replay(dict(spec, mode="atomic256", diagnostic=False))


def test_budget_in_gib(monkeypatch):
    from hcu_megatron.features_manager.nonuniform import \
        nonuniform_recovery_engine as engine

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=80 * 2**30))
    monkeypatch.setenv("NU_PREALLOC_VRAM_GB", "36")
    assert engine._recovery_hbm_bytes_per_gpu() == 36 * 2**30

def test_commit_memory_uses_local_stage_and_excludes_reused_storages(monkeypatch, capsys):
    import json

    from megatron.core.nonuniform_parallel_layout import \
        NonuniformParallelLayout

    from experiments.e2e_eval.config import MODELS, layout
    from hcu_megatron.training.recovery_memory import snapshot

    source = NonuniformParallelLayout.from_dict(layout(MODELS["8b"], 32))
    runtime = SimpleNamespace(topology=SimpleNamespace(layout=source),
                              metadata=SimpleNamespace(stage_rank=source.stage_rank(15)),
                              membership_epoch=SimpleNamespace(epoch_id=1))
    for func in ("memory_allocated", "memory_reserved", "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, func, lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (15, 20))
    model = [torch.nn.Linear(3, 2)]
    optimizer = SimpleNamespace(optimizer=SimpleNamespace(state={}))
    old = snapshot("before_fault", 2, 15, runtime, model, optimizer)
    snapshot("after_commit", 3, 15, runtime, model, optimizer, old)
    snapshot("after_commit", 3, 15, runtime, [torch.nn.Linear(3, 2)], optimizer, old)
    before, reused, retired = map(json.loads, capsys.readouterr().out.splitlines())
    assert before["ranks"] == [12, 13, 14, 15] and before["tp"] == 4
    assert before["live_old_only_storage_bytes"] is None
    assert reused["live_old_only_storage_bytes"]["parameters"] == 0
    assert retired["live_old_only_storage_bytes"]["parameters"] == 32
