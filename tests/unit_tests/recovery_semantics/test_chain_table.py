"""Replay the live physical-rank adapter and isolated CPU observer without devices."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch.distributed as dist
from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout
from megatron.core.recovery_decision.stack import _model_fingerprint

from experiments.e2e_eval.chain_planner import model_args
from hcu_megatron.features_manager.nonuniform import chain_table as chain
from hcu_megatron.features_manager.nonuniform.nonuniform_recovery_engine import \
    decide_recovery_via_store


def scenario():
    args = model_args("14b", 600)
    args.num_layers = 4
    args.global_batch_size = 12

    def layout(start):
        return dict(version=2, replicas=[
            dict(replica_id=i, num_microbatches=12 // (3 - start), stages=[
                dict(layers=[2*j, 2*j+2], tp_size=2, ranks=[4*i+2*j, 4*i+2*j+1])
                for j in range(2)]) for i in range(start, 3)])

    table = dict(initial_layout=layout(0), mtti_s=600, gbs=12, budget_gib=30.6,
                 recovery_margin_bytes=2**30, recovery_limit_bytes=63 * 2**30,
                 model_fingerprint=_model_fingerprint(args), calibration_digest=None, events=[])
    faults = []
    for i, (rank, start) in enumerate(((1, 1), (2, 1), (5, 2)), 1):
        faults.append(SimpleNamespace(kill_ranks=[rank]))
        table["events"].append(dict(fault_index=i, failed_ranks=[rank], feasible=True, headroom_gib=2,
                                    active_victims=[] if i == 2 else [rank], active_ranks=list(range(4*start, 12)),
                                    layout=layout(start), predicted_recovery_peak_bytes=52 * 2**30))
    return table, NonuniformParallelLayout.from_dict(layout(0)), args, faults


def test_retired_controller_idle_victim_and_noncontiguous_ranks(tmp_path):
    table, source, args, faults = scenario()
    choices, coordinator = chain.validate_table(table, source, args, faults, 64 * 2**30)
    assert coordinator == 8 and len(choices) == 2
    for i in (0, 2):
        row = table["events"][i]
        store = dist.FileStore(str(tmp_path / f"store-{i}"), -1)
        members = set(source.active_ranks) - set(row["failed_ranks"])

        def decide(rank):
            context = SimpleNamespace(rank=rank, _chain_targets=choices)
            return decide_recovery_via_store(source, row["active_victims"], None, context, store)

        with ThreadPoolExecutor(max_workers=len(members)) as pool:
            decisions = list(pool.map(decide, members))
        assert all(d.target_layout.to_dict() == row["layout"] for d in decisions)
        source = decisions[0].target_layout


@pytest.mark.parametrize("bad", ["margin", "peak", "reserve", "library", "schedule", "source", "resurrection"])
def test_reject_stale_or_unsafe_path(bad):
    table, source, args, faults = scenario()
    if bad == "margin":
        table["events"][0]["headroom_gib"] = .95
    if bad == "reserve":
        table["events"][0]["predicted_recovery_peak_bytes"] = 63 * 2**30 + 1
    if bad == "peak":
        table["events"][0]["predicted_recovery_peak_bytes"] = 65 * 2**30
    if bad == "library":
        args.recovery_calibration_data = {"another": True}
    if bad == "schedule":
        faults[0].kill_ranks = [7]
    if bad == "source":
        table["initial_layout"]["replicas"][0]["num_microbatches"] = 3
    if bad == "resurrection":
        table["events"][2]["layout"] = table["initial_layout"]
    with pytest.raises(ValueError, match="T3"):
        chain.validate_table(table, source, args, faults, 64 * 2**30)


@pytest.mark.parametrize("timed", [False, True])
def test_live_cpu_observer_and_release_of_rank_zero(tmp_path, monkeypatch, timed):
    from experiments.e2e_eval.chain_planner import parameter_schema

    table, source, args, faults = scenario()
    args.rank = 8
    if timed:
        table["interval_s"] = 600
    path = tmp_path / "table.json"
    path.write_text(json.dumps(table), encoding="utf-8")
    monkeypatch.setenv("SOFT_CHAIN_TABLE", str(path))
    monkeypatch.setattr(dist.distributed_c10d, "_get_default_store", lambda: dist.FileStore(str(tmp_path / "store"), -1))
    chain.install(args, source, faults, parameter_schema(args), 64 * 2**30, 30.6 * 2**30)
    observer = chain._worker
    try:
        chain._notify(1)
        chain.record_chain_idle(2)
        chain._notify(3)
    finally:
        chain.finish_chain_shadow()
    if timed:
        assert observer is None and not (tmp_path / "online").exists()
        assert chain._control.check(["complete"])
        return
    assert observer.returncode == 0
    chain.park_chain_controller()
    for i, row in enumerate(table["events"], 1):
        record = json.loads((tmp_path / "online" / f"{i}.json").read_text(encoding="utf-8"))
        assert record["executed_layout"] == row["layout"]
        assert record["online_match"] == (record["online_layout"] == row["layout"])
        if i == 2:
            assert record["online_match"] and record["status"] == "idle_only"
        else:
            assert record["online_elapsed_s"] > 0 and "evaluated" in record


def test_parked_rank_zero_acknowledges_end_of_timed_chain(tmp_path, monkeypatch):
    from experiments.e2e_eval.chain_planner import parameter_schema

    table, source, args, faults = scenario()
    table.update(interval_s=600, allow_node0_idle=True)
    path = tmp_path / "table.json"
    path.write_text(json.dumps(table), encoding="utf-8")
    monkeypatch.setenv("SOFT_CHAIN_TABLE", str(path))
    store = dist.FileStore(str(tmp_path / "store"), -1)
    monkeypatch.setattr(dist.distributed_c10d, "_get_default_store", lambda: store)
    args.rank = 8
    chain.install(args, source, faults, parameter_schema(args), 64 * 2**30, 30.6 * 2**30)
    chain._notify(1)
    with ThreadPoolExecutor(1) as pool:
        parked = pool.submit(chain.park_chain_controller)
        chain._control.wait(["parked"])
        assert not parked.done()
        chain.record_chain_idle(2)
        chain._notify(3)
        chain.finish_chain_shadow()
        parked.result()
    record = json.loads((tmp_path / "measurements/control_plane.json").read_text(encoding="utf-8"))
    assert record == dict(status="ok", parked_after_fault=1, coordinator=8, rank=0,
                          pid=os.getpid(), completed_faults=3)


def test_interrupted_prefix_release_before_first_grad_sync():
    from megatron.core.nonuniform_parallel import (MembershipEpoch,
                                                   NonuniformParallelRuntime)

    _, source, _, _ = scenario()
    runtime = object.__new__(NonuniformParallelRuntime)
    runtime.topology = SimpleNamespace(layout=source)
    runtime._membership_epoch = MembershipEpoch(epoch_id=20, step=19, active_ranks=source.active_ranks)
    runtime._bucket_sync_started = False
    runtime._bucket_sync_epoch = None
    runtime._plan_dispatch = {}
    runtime._next_grad_exchange_window_idx = 0
    runtime._plan_to_param = {"old": object()}
    assert runtime.advance_membership_epoch(step=20).epoch_id == 21
    # With overlap off, the forward/backward prefix never enters finalize_model_grads.
    runtime.release_grad_sync_plan()
    assert not runtime._plan_to_param
    runtime._enter_bucket_sync_epoch()
    with pytest.raises(RuntimeError, match="collective"):
        runtime.release_grad_sync_plan()


def test_repeated_world_compaction_preserves_physical_rank(monkeypatch):
    from megatron.core import nonuniform_parallel as nu

    launches = []
    monkeypatch.setenv("NU_DISABLE_SPLIT_GROUP", "1")
    monkeypatch.setattr(nu, "_NONUNIFORM_PARALLEL_RENDEZVOUS_STORE", "agent")
    monkeypatch.setattr(nu, "_NONUNIFORM_PARALLEL_RANK_MAPPING", None)
    monkeypatch.setattr(nu, "_detach_all_process_groups_from_registry", lambda: [])
    monkeypatch.setattr(nu, "_NONUNIFORM_PARALLEL_PROCESS_GROUP_CACHE", {})
    monkeypatch.setattr(nu.torch.cuda, "set_device", lambda _: None)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "PrefixStore", lambda prefix, store: SimpleNamespace(
        identity=(prefix, store), set=lambda *args: None, wait=lambda keys: None))
    monkeypatch.setattr(dist, "ProcessGroupNCCL", SimpleNamespace(Options=SimpleNamespace), raising=False)
    monkeypatch.setattr(dist, "init_process_group", lambda **kwargs: launches.append(kwargs))
    monkeypatch.setattr(dist, "destroy_process_group", lambda: None)
    for i, ranks in enumerate(((0, 3, 6, 9), (3, 6, 9), (6, 9)), 1):
        nu.reinitialize_nonuniform_distributed_world(ranks, rendezvous_id=f"epoch-{i}", local_rank=1, logical_rank=9)
        assert launches[-1]["rank"] == len(ranks) - 1
        assert nu.get_nonuniform_parallel_logical_rank(launches[-1]["rank"]) == 9
        assert launches[-1]["store"].identity == (f"nonuniform-parallel-recovery/epoch-{i}", "agent")
