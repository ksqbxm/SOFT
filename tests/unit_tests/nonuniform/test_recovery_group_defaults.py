"""CPU checks for the production recovery group inventory and scheduling."""

import threading
from types import SimpleNamespace

import pytest
import torch

from megatron.core import nonuniform_parallel as nu


def topology():
    return nu.NonuniformParallelLayout.from_dict(
        dict(version=2, replicas=[
            dict(replica_id=0, num_microbatches=2, stages=[
                dict(layers=[0, 2], ranks=[0, 1], tp_size=2),
                dict(layers=[2, 4], ranks=[3, 4], tp_size=2),
            ]),
        ])
    ).build_topology(untied_embeddings=True)


def test_boundary_groups_follow_sp_and_cold_start(monkeypatch):
    topo = topology()
    runtime = nu.NonuniformParallelRuntime
    assert runtime._boundary_group_specs(topo, False) == ((0, 3),)
    assert runtime._boundary_group_specs(topo, True) == runtime._boundary_group_specs(topo)
    assert set(runtime._boundary_group_specs(topo)) == {(0, 3), (0, 1, 3, 4)}
    monkeypatch.setattr(nu, "_create_ordered_groups", lambda ranks, **kw: dict.fromkeys(ranks))
    args = SimpleNamespace(
        rank=0, nonuniform_parallel_rank=0, nonuniform_parallel_topology=topo,
        sequence_parallel=False, transformer_impl="local",
    )
    assert set(runtime.from_args(args).process_groups.boundary_groups) == {(0, 3)}
    args.sequence_parallel = True
    assert set(runtime.from_args(args).process_groups.boundary_groups) == {(0, 3), (0, 1, 3, 4)}


@pytest.mark.parametrize("serial", [True, False])
def test_abort_once_concurrent_by_default(monkeypatch, serial):
    if serial:
        monkeypatch.setenv("NU_RECOVERY_SERIAL_ABORT", "1")
    else:
        monkeypatch.delenv("NU_RECOVERY_SERIAL_ABORT", raising=False)
    gate = threading.Barrier(3, timeout=3)
    called = []

    def abort(i):
        if not serial:
            gate.wait()
        called.append(i)

    retired = [SimpleNamespace(abort=lambda i=i: abort(i)) for i in range(3)]
    shutdown = []
    def close(i):
        assert sorted(called) == [0, 1, 2]
        assert threading.current_thread() is threading.main_thread()
        shutdown.append(i)

    for i, group in enumerate(retired):
        group.shutdown = lambda i=i: close(i)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    nu._retire_process_groups(retired, timeout_seconds=5)
    assert shutdown == [2, 1, 0]


def test_serial_warmup_skips_singletons_and_validates_reduction(monkeypatch):
    calls = []
    monkeypatch.setattr(nu, "get_nonuniform_parallel_logical_rank", lambda: 3)
    tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda values, **kw: tensor(values))

    def reduce(payload, group):
        assert threading.current_thread() is threading.main_thread()
        calls.append(group)
        payload.add_(group)

    monkeypatch.setattr(nu.dist, "all_reduce", reduce)
    nu._warm_recovery_groups([((0, 3), 1), ((3,), 0), ((3, 4), 5)])
    assert calls == [1, 5]
    with pytest.raises(RuntimeError, match="incorrect recovery group"):
        nu._warm_recovery_groups([((0, 3), 1), ((3, 4), 0)])


@pytest.mark.parametrize("serial,sp", [(True, False), (False, False), (False, True), (False, None)])
def test_ordered_registration_and_local_warmup_after_rank_loss(monkeypatch, serial, sp):
    topo = topology()
    mapping = nu.NonuniformParallelRankMapping((0, 1, 3, 4))
    cache = {}
    calls, warmed, ready = [], [], []
    monkeypatch.setattr(nu, "_NONUNIFORM_PARALLEL_RANK_MAPPING", mapping)
    monkeypatch.setattr(nu, "_NONUNIFORM_PARALLEL_PROCESS_GROUP_CACHE", cache)
    monkeypatch.setattr(nu, "_align_torch_process_group_name_counter", lambda: None)
    monkeypatch.setattr(nu, "nonuniform_split_disabled", lambda: True)
    monkeypatch.setattr(nu.dist, "get_rank", lambda: 2)
    monkeypatch.setattr(nu.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(nu.dist, "get_backend", lambda: "nccl")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(nu.dist, "new_group", lambda **kw: calls.append(kw) or len(calls))
    store = SimpleNamespace(set=lambda *args: None, wait=lambda keys: ready.extend(keys))
    monkeypatch.setattr(nu.dist.distributed_c10d, "_get_default_store", lambda: store)
    trace = []
    monkeypatch.setattr(nu, "_warm_recovery_groups", lambda items, progress=None: warmed.extend(items))
    if serial:
        monkeypatch.setenv("NU_RECOVERY_SERIAL_WARMUP", "1")
    else:
        monkeypatch.delenv("NU_RECOVERY_SERIAL_WARMUP", raising=False)
    nu.reconfigure_nonuniform_parallel_process_groups(
        topo, topo, force_recreate=True, sequence_parallel=sp, progress=lambda *args: trace.append(args)
    )
    assert trace[-1] == ("registered", ())
    assert trace[:-1] == [(phase, ranks, ns) for ns, ranks in cache for phase in ("creating", "created")]
    assert ("nonuniform-parallel-boundary", (0, 3)) in cache
    assert (("nonuniform-parallel-boundary", (0, 1, 3, 4)) in cache) == (sp is not False)
    assert all(call["use_local_synchronization"] is False for call in calls)
    assert all("device_id" not in call for call in calls)
    assert ready == [f"nu-warm-ready/{r}" for r in mapping.logical_ranks]
    assert warmed == [(ranks, handle) for (_, ranks), handle in cache.items() if 3 in ranks]
    assert all(calls[handle - 1]["ranks"] == list(mapping.distributed_ranks(ranks)) for ranks, handle in warmed)
