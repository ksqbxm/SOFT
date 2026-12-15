"""CPU coverage for the two world bootstraps and the real c10d naming protocol."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from megatron.core import nonuniform_parallel as nu
from test_recovery_semantics import ROOT, load_source


@pytest.fixture(autouse=True)
def isolate_groups(monkeypatch):
    monkeypatch.setattr(nu, "_NONUNIFORM_PARALLEL_PROCESS_GROUP_CACHE", {})
    monkeypatch.setattr(nu, "_NONUNIFORM_PARALLEL_RANK_MAPPING", None)
    monkeypatch.setattr(nu, "_NONUNIFORM_PARALLEL_RENDEZVOUS_STORE", None)


@pytest.mark.parametrize("disable", [False, True])
def test_nccl_world_bindings(monkeypatch, disable):

    monkeypatch.setattr(nu, "parallel_state", Mock())
    monkeypatch.setenv("NU_DISABLE_SPLIT_GROUP", str(int(disable)))
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "2")
    init, select = Mock(), Mock()
    monkeypatch.setattr(dist, "init_process_group", init)
    monkeypatch.setattr(dist, "is_initialized", lambda: init.called)
    monkeypatch.setattr(dist, "destroy_process_group", Mock())
    monkeypatch.setattr(torch.cuda, "set_device", select)
    monkeypatch.setattr(dist, "PrefixStore", lambda prefix, store: SimpleNamespace(
        identity=(prefix, store), set=lambda *args: None, wait=lambda keys: None))
    monkeypatch.setattr(dist, "ProcessGroupNCCL", SimpleNamespace(Options=SimpleNamespace), raising=False)

    def initialize(**kwargs):
        if "pg_options" in kwargs:
            # c10d passes [] as global_ranks_in_group for WORLD and overwrites the supplied options.
            kwargs["pg_options"].global_ranks_in_group = []

    init.side_effect = initialize
    nu.initialize_nonuniform_distributed(local_rank=3, store="store")
    for epoch, ranks in enumerate(((0, 2, 3), (0, 2)), 1):
        nu.reinitialize_nonuniform_distributed_world(ranks, rendezvous_id=str(epoch), local_rank=3, logical_rank=2)
        kwargs = init.call_args.kwargs
        assert kwargs["pg_options"].global_ranks_in_group == list(range(len(ranks)))
        assert (kwargs["store"].identity, kwargs["world_size"], kwargs["rank"]) == (
            (f"nonuniform-parallel-recovery/{epoch}", "store"), len(ranks), 1,
        )
    assert len(init.call_args_list) == select.call_count == 3
    for args in init.call_args_list:
        if disable:
            assert "device_id" not in args.kwargs
        else:
            assert args.kwargs["device_id"] == torch.device("cuda:3")


def test_hcu_unbound_bootstrap_preserves_cuda_warmup(monkeypatch):
    args = SimpleNamespace(local_rank=2, rank=2, world_size=4, distributed_backend="nccl",
                           distributed_timeout_minutes=1, cuda_graph_impl="none", flight_recorder_dump_path=None,
                           fake_process_group=False, overlap_moe_expert_parallel_comm=False)
    restart = Mock()
    hcu = load_source(ROOT / "hcu_megatron/training/initialize.py", {
        "nonuniform_split_disabled": lambda: nu.nonuniform_split_disabled(),
        "get_args": lambda: args, "inprocess_restart": restart, "print_rank_0": Mock(), "mpu": Mock(),
    })
    monkeypatch.setenv("NU_DISABLE_SPLIT_GROUP", "1")
    monkeypatch.setenv("LAUNCH_BACKEND", "torchrun")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(torch.cuda, "set_device", Mock())
    monkeypatch.setattr(dist, "init_process_group", Mock())
    hcu._initialize_distributed(None, None, "store")
    assert "device_id" not in dist.init_process_group.call_args.kwargs
    torch.cuda.set_device.assert_called_once_with(2)
    restart.maybe_force_nccl_backend_init.assert_called_once_with(torch.device("cuda:2"))
    # Embedded launchers may enter HCU with an already-bound WORLD. Reject it before MPU builds groups.
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 2)
    monkeypatch.setattr(dist, "get_world_size", lambda: 4)
    hcu.mpu.model_parallel_is_initialized.return_value = False
    monkeypatch.setattr(dist.distributed_c10d._world, "default_pg", SimpleNamespace(bound_device_id=torch.device("cuda:2")))
    with pytest.raises(RuntimeError, match="unbound default group"):
        hcu._initialize_distributed(None, None, "store")
    hcu.mpu.initialize_model_parallel.assert_not_called()


@pytest.mark.parametrize("bound,torchcomms", [(False, False), (True, False), (False, True)])
def test_disabled_nccl_group_creation(monkeypatch, bound, torchcomms):
    monkeypatch.setenv("NU_DISABLE_SPLIT_GROUP", "1")
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda: "nccl")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(dist.distributed_c10d, "_use_torchcomms_enabled", lambda: torchcomms, raising=False)
    monkeypatch.setattr(dist.distributed_c10d._world, "default_pg",
                        SimpleNamespace(bound_device_id=torch.device("cuda:2") if bound else None))
    monkeypatch.setattr(dist, "split_group", Mock(side_effect=AssertionError("explicit split")))
    create, align = Mock(), Mock()
    monkeypatch.setattr(dist, "new_group", create)
    monkeypatch.setattr(nu, "_align_torch_process_group_name_counter", align)
    groups = ((0, 2), (1,), (0, 2))
    if bound or torchcomms:
        with pytest.raises(RuntimeError, match="unbound default group"):
            nu._create_ordered_groups(groups, namespace="tp", batch_disjoint_groups=True)
        create.assert_not_called()
        align.assert_not_called()
    else:
        for _ in range(2):
            nu._create_ordered_groups(groups, namespace="tp", batch_disjoint_groups=True)
        assert [c.kwargs for c in create.call_args_list] == [
            {"ranks": list(r), "device_id": torch.device("cuda:2"), "use_local_synchronization": False} for r in groups[:2]
        ]
        align.assert_called_once()


def test_enabled_batched_path_keeps_explicit_split(monkeypatch):
    monkeypatch.delenv("NU_DISABLE_SPLIT_GROUP", raising=False)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(nu, "_align_torch_process_group_name_counter", Mock())
    monkeypatch.setattr(dist.distributed_c10d._world, "default_pg",
                        SimpleNamespace(bound_device_id=torch.device("cuda:0")))
    monkeypatch.setattr(dist, "new_group", Mock(side_effect=AssertionError("unexpected new_group")))
    split = Mock()
    monkeypatch.setattr(dist, "split_group", split)
    groups = nu._create_ordered_groups(((0, 1), (2, 3)), namespace="tp", batch_disjoint_groups=True)
    split.assert_called_once_with(split_ranks=[[0, 1], [2, 3]])
    assert groups == {(0, 1): split.return_value, (2, 3): dist.GroupMember.NON_GROUP_MEMBER}


def _gloo_worker(rank, store_path):
    dist.init_process_group("gloo", store=dist.FileStore(store_path, 3), rank=rank, world_size=3,
                            timeout=timedelta(seconds=30))
    try:
        nu._NONUNIFORM_PARALLEL_RANK_MAPPING = nu.NonuniformParallelRankMapping((1, 3, 5))
        reg = dist.distributed_c10d._world
        # Model both forms of drift: high live numeric names and a stale local counter.
        reg.group_count = 8
        dist.new_group([0, 1, 2])
        # A local-sync SHA-1 group name can consist entirely of digits.
        reg.pg_names[dist.group.WORLD] = "7" * 40
        reg.group_count = rank + 1
        groups = ((1, 3), (5,), (3, 5), (1, 3, 5), (1, 3))
        for epoch in range(2):
            handles = nu._create_ordered_groups(groups, namespace=str(epoch), batch_disjoint_groups=True)
            for i, (logical, group) in enumerate(handles.items()):
                if (1, 3, 5)[rank] not in logical:
                    assert group == dist.GroupMember.NON_GROUP_MEMBER
                else:
                    assert reg.pg_names[group] == str(9 + 4 * epoch + i)
                    value = torch.tensor([rank + 1])
                    dist.all_reduce(value, group=group)
                    assert value.item() == sum((1, 3, 5).index(r) + 1 for r in logical)
            assert reg.group_count == 13 + 4 * epoch
    finally:
        dist.destroy_process_group()


def test_gloo_mixed_memberships_and_counter_drift(monkeypatch, tmp_path):
    monkeypatch.setenv("NU_DISABLE_SPLIT_GROUP", "1")
    torch.multiprocessing.spawn(_gloo_worker, args=(str(tmp_path / "store"),), nprocs=3)
