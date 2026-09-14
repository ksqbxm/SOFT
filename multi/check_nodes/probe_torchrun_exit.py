#!/usr/bin/env python3
"""P0 probe: torchrun survivor liveness after a partial rank exit.

The elastic recovery path assumes a failing rank can `os._exit(0)` while the
survivors keep running and later rendezvous on the agent-held store. Run with
torchrun (8 ranks); the victim exits at a barrier, the survivors re-barrier
among themselves and exchange a tensor on a survivor-only new group.

    torchrun --nproc_per_node=8 probe_torchrun_exit.py

Green: ranks != VICTIM print "survivor-ok" with matching payload within the
timeout; the agent does not tear the job down when the victim exits 0.
"""

import os
import time

import torch
import torch.distributed as dist

VICTIM = 1


def main() -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local_rank}"))
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    store = dist.distributed_c10d._get_default_store()

    # First full-world barrier, then the victim leaves.
    dist.barrier()
    if rank == VICTIM:
        print(f"[probe-torchrun-exit] rank={rank} victim exiting", flush=True)
        os._exit(0)

    survivors = [r for r in range(world_size) if r != VICTIM]
    survivor_store = dist.PrefixStore("probe-torchrun-exit/survivors", store)
    # The old default group is dead; destroy it and rebuild survivor-only.
    dist.destroy_process_group()
    dist.init_process_group(
        backend="nccl",
        store=survivor_store,
        rank=survivors.index(rank),
        world_size=len(survivors),
        device_id=torch.device(f"cuda:{local_rank}"),
    )
    payload = torch.tensor([rank], dtype=torch.float64, device="cuda")
    dist.all_reduce(payload)
    expected = float(sum(survivors))
    assert payload.item() == expected, (payload.item(), expected)
    print(
        f"[probe-torchrun-exit] rank={rank} survivor-ok payload={payload.item():.0f} "
        f"t={time.time():.0f}",
        flush=True,
    )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
