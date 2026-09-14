#!/usr/bin/env python3
"""P0 probe: dist.split_group batch creation, including the singleton round.

The recovery rebuild batches disjoint rank groups into one NCCL communicator
split. This probe measures (a) one split producing 4 disjoint pairs and
(b) the singleton round: one split carving all ranks into singletons —
the mechanism the ported executor uses to create every singleton process
group in a single round. Run with torchrun (8 ranks):

    torchrun --nproc_per_node=8 probe_split_group.py

Green: pairs and singletons verify with elementwise-correct all-reduces inside
their groups, and the singleton round completes in the ~200ms class rather
than the per-group creation cost times count.
"""

import os
import time

import torch
import torch.distributed as dist


def verify_group(group, ranks, me) -> None:
    if me in ranks:
        payload = torch.tensor([me + 1], dtype=torch.float64, device="cuda")
        dist.all_reduce(payload, group=group)
        expected = float(sum(r + 1 for r in ranks))
        assert payload.item() == expected, (payload.item(), expected)


def main() -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local_rank}"))
    rank = dist.get_rank()
    # The split-rank tables below are hardcoded for an 8-rank world.
    assert dist.get_world_size() == 8, "probe_split_group requires --nproc_per_node=8"

    # (a) one split -> 4 disjoint pairs
    pairs = [[0, 1], [2, 3], [4, 5], [6, 7]]
    t0 = time.perf_counter()
    local_group = dist.split_group(split_ranks=pairs)
    t_pairs_ms = (time.perf_counter() - t0) * 1e3
    for ranks in pairs:
        verify_group(local_group if rank in ranks else None, ranks, rank)
    print(f"[probe-split-group] rank={rank} pairs-split={t_pairs_ms:.0f}ms", flush=True)

    # (b) singleton round: one split -> all singletons
    singletons = [[r] for r in range(8)]
    t0 = time.perf_counter()
    local_group = dist.split_group(split_ranks=singletons)
    t_singletons_ms = (time.perf_counter() - t0) * 1e3
    for ranks in singletons:
        verify_group(local_group if rank == ranks[0] else None, ranks, rank)
    print(
        f"[probe-split-group] rank={rank} singleton-round={t_singletons_ms:.0f}ms "
        f"(8 singletons in one split)",
        flush=True,
    )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
