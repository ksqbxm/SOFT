#!/usr/bin/env python3
"""P0 probe: RCCL process-group creation cost (member-side timing).

Sweeps group member counts and reports the per-rank wall time of one
``new_group`` of that size. The recovery rebuild cost model is
~cost x member-count, so this probe anchors the budget. Run with torchrun
(>= 8 ranks):

    torchrun --nproc_per_node=8 probe_pg_cost.py

Green: every row prints with a finite timing and the gloo control row is
orders of magnitude cheaper (cost lives in the RCCL peer bootstrap).
"""

import os
import time

import torch
import torch.distributed as dist


def timed_new_group(ranks, backend) -> float:
    t0 = time.perf_counter()
    dist.new_group(ranks=ranks, backend=backend)
    return (time.perf_counter() - t0) * 1e3


def main() -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local_rank}"))
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    for members in sorted({m for m in (2, 4, min(8, world_size)) if m <= world_size}):
        for _round in range(3):  # 3 rounds: consistency check
            elapsed_ms = timed_new_group(list(range(members)), "nccl")
            print(
                f"[probe-pg-cost] rank={rank} members={members} round={_round} "
                f"rccl={elapsed_ms:.0f}ms",
                flush=True,
            )

    # gloo control: group creation should be near-free
    elapsed_ms = timed_new_group(list(range(world_size)), "gloo")
    print(
        f"[probe-pg-cost] rank={rank} members={world_size} gloo-control={elapsed_ms:.0f}ms",
        flush=True,
    )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
