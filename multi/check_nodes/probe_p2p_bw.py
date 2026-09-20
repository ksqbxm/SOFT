#!/usr/bin/env python3
"""E5 p2p bandwidth probe (design doc §6 E5): three curves on 8 DCUs.

1. idle single-pair 8x8 matrix: every ordered (src, dst) pair exchanges one
   M-byte buffer via batch_isend_irecv (the migration primitive), timed with
   device events on the receiving side;
2. k-concurrent aggregation for k in {1, 2, 4, 8}: k disjoint pairs transfer
   simultaneously, aggregate BW = k * M / elapsed (rotated matchings);
3. contended single-pair: same as (1) with a matmul kernel backlog running on
   the SOURCE rank's GPU (simulating the recovery-step compute contention).

Also times one broadcast (leader -> tp-group) per group size for the TP
broadcast primitive. Contended-vs-idle decay > 30% is the design doc's
trigger for switching the L2 evaluation track to contended curves.

Usage:
    torchrun --nproc_per_node=8 probe_p2p_bw.py [--mbytes 512] [--reps 3]

Output: p2p_bw.json next to the script's cwd plus a stdout summary.
"""

import argparse
import itertools
import json
import os
import time

import torch
import torch.distributed as dist


def timed_batch_exchange(send_to, recv_from, tensor, group):
    """One batch_isend_irecv duplex exchange; returns device-time ms or None."""
    device = torch.cuda.current_device()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    ops = []
    if send_to is not None:
        ops.append(dist.P2POp(dist.isend, tensor, send_to, group))
    if recv_from is not None:
        ops.append(dist.P2POp(dist.irecv, tensor, recv_from, group))
    if not ops:
        return None
    start.record()
    works = dist.batch_isend_irecv(ops)
    for work in works:
        work.wait()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end)


def measure_pair(src, dst, rank, tensor, group, *, contention_stream=None):
    """Median ms over reps for the (src -> dst) transfer, timed on dst."""
    times = []
    for _ in range(3):  # in-round warmup
        _ = timed_batch_exchange(
            dst if rank == src else None,
            src if rank == dst else None,
            tensor,
            group,
        )
        dist.barrier(group)
    for _rep in range(3):
        if rank == src and contention_stream is not None:
            _enqueue_matmul_backlog(contention_stream)
        ms = timed_batch_exchange(
            dst if rank == src else None,
            src if rank == dst else None,
            tensor,
            group,
        )
        if rank == dst:
            times.append(ms)
        if rank == src and contention_stream is not None:
            contention_stream.synchronize()
        dist.barrier(group)
    if rank == dst:
        return sorted(times)[len(times) // 2]
    return None


_MATMUL_A = None
_MATMUL_B = None


def _enqueue_matmul_backlog(stream, iterations=200):
    """Keep the source GPU busy with ~0.5-1s of matmul kernel backlog."""
    global _MATMUL_A, _MATMUL_B
    if _MATMUL_A is None:
        _MATMUL_A = torch.randn(8192, 8192, dtype=torch.bfloat16, device="cuda")
        _MATMUL_B = torch.randn(8192, 8192, dtype=torch.bfloat16, device="cuda")
    with torch.cuda.stream(stream):
        for _ in range(iterations):
            _MATMUL_A @ _MATMUL_B


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mbytes", type=int, default=512)
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        backend="nccl", device_id=torch.device(f"cuda:{local_rank}")
    )
    rank = dist.get_rank()
    world = dist.get_world_size()
    group = dist.group.WORLD

    numel = args.mbytes * 2**20 // 2  # bf16 elements
    tensor = torch.randn(numel, dtype=torch.bfloat16, device="cuda")
    contention_stream = torch.cuda.Stream()

    result = {
        "probe": "p2p_bw",
        "mbytes": args.mbytes,
        "world": world,
        "single_pair_idle_gb_s": {},
        "single_pair_contended_gb_s": {},
        "k_concurrent": {},
        "broadcast_ms": {},
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    # --- curve 1: idle single-pair matrix ---------------------------------
    for src, dst in itertools.permutations(range(world), 2):
        ms = measure_pair(src, dst, rank, tensor, group)
        if ms is not None:
            result["single_pair_idle_gb_s"][f"{src}->{dst}"] = round(
                args.mbytes / 1024 / (ms / 1e3), 3
            )

    # --- curve 2: k concurrent disjoint pairs ------------------------------
    for k in (1, 2, 4, 8):
        # Rotated perfect matchings over ranks: pairs (i, (i + shift) % w).
        aggregates = []
        for shift in range(1, world):
            pairs = [(i, (i + shift) % world) for i in range(world)][:k]
            if len({s for s, _ in pairs} | {d for _, d in pairs}) != 2 * k:
                continue
            times = []
            for _rep in range(args.reps):
                send_to, recv_from = None, None
                for s, d in pairs:
                    if rank == s:
                        send_to = d
                    if rank == d:
                        recv_from = s
                ms = timed_batch_exchange(send_to, recv_from, tensor, group)
                if ms is not None:
                    times.append(ms)
                dist.barrier(group)
            if times:
                aggregates.append(k * args.mbytes / 1024 / (sorted(times)[len(times) // 2] / 1e3))
        if aggregates:
            result["k_concurrent"][str(k)] = round(
                sorted(aggregates)[len(aggregates) // 2], 3
            )

    # --- curve 3: contended single-pair (a spread of pairs) -----------------
    for src, dst in [(0, 1), (2, 3), (4, 5), (6, 7), (1, 0), (3, 2), (5, 4), (7, 6)]:
        ms = measure_pair(
            src, dst, rank, tensor, group, contention_stream=contention_stream
        )
        if ms is not None:
            result["single_pair_contended_gb_s"][f"{src}->{dst}"] = round(
                args.mbytes / 1024 / (ms / 1e3), 3
            )

    # --- broadcast primitive ------------------------------------------------
    for members in ([0, 1], [0, 1, 2, 3], list(range(world))):
        key = f"bcast{len(members)}"
        sub = dist.new_group(ranks=members, backend="nccl")
        times = []
        for _rep in range(args.reps):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            dist.barrier(group)
            start.record()
            dist.broadcast(tensor, src=members[0], group=sub)
            end.record()
            torch.cuda.synchronize()
            if rank == members[-1]:
                times.append(start.elapsed_time(end))
        if times and rank == members[-1]:
            result["broadcast_ms"][key] = round(sorted(times)[len(times) // 2], 3)

    if rank == 0:
        idle = result["single_pair_idle_gb_s"]
        cont = result["single_pair_contended_gb_s"]
        if idle and cont:
            common = sorted(set(idle) & set(cont))
            decays = [(idle[p] - cont[p]) / idle[p] for p in common if idle[p] > 0]
            result["contended_decay_median"] = round(
                sorted(decays)[len(decays) // 2], 3
            )
        out = os.path.join(os.getcwd(), "p2p_bw.json")
        with open(out, "w") as fh:
            json.dump(result, fh, indent=2)
        print(json.dumps(result, indent=2))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
