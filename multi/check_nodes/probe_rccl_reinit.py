#!/usr/bin/env python3
"""P0 probe: RCCL destroy-and-rebuild of the default process group.

Measures, per rank, the cost of the destroy+reinit cycle the nonuniform
parallel elastic recovery uses as its only default-world recovery path:
destroy default PG -> rebuild on a PrefixStore over the captured store ->
rebuild one subgroup. Run with torchrun on the target nodes:

    torchrun --nproc_per_node=8 probe_rccl_reinit.py

Green: all ranks report timings and the post-rebuild subgroup all-reduce
matches the reference sum.
"""

import os
import time

import torch
import torch.distributed as dist

RECOVERY_TAG = "probe-rccl-reinit"


def main() -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local_rank}"))
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    # Reference collective before teardown.
    reference = torch.tensor([rank + 1], dtype=torch.float64, device="cuda")
    dist.all_reduce(reference)
    if rank == 0:
        print(f"[{RECOVERY_TAG}] world={world_size} reference sum={reference.item():.0f}")

    captured_store = dist.distributed_c10d._get_default_store()

    t0 = time.perf_counter()
    dist.destroy_process_group()
    t_destroy_ms = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    survivors = tuple(range(world_size))  # probe keeps every rank active
    recovery_store = dist.PrefixStore(f"nonuniform-parallel-recovery/{RECOVERY_TAG}", captured_store)
    dist.init_process_group(
        backend="nccl",
        store=recovery_store,
        rank=rank,
        world_size=world_size,
        device_id=torch.device(f"cuda:{local_rank}"),
    )
    dist.barrier()
    t_reinit_ms = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    subgroup = dist.new_group(ranks=list(range(world_size // 2)))
    t_subgroup_ms = (time.perf_counter() - t0) * 1e3

    # Post-rebuild correctness: the subgroup all-reduce must match the
    # pre-teardown arithmetic on its members.
    if rank < world_size // 2:
        check = torch.tensor([rank + 1], dtype=torch.float64, device="cuda")
        dist.all_reduce(check, group=subgroup)
        expected = sum(range(1, world_size // 2 + 1))
        assert check.item() == float(expected), (check.item(), expected)

    print(
        f"[{RECOVERY_TAG}] rank={rank} destroy={t_destroy_ms:.0f}ms "
        f"reinit+barrier={t_reinit_ms:.0f}ms subgroup({world_size // 2})={t_subgroup_ms:.0f}ms",
        flush=True,
    )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
