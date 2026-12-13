#!/usr/bin/env python3
"""E5 p2p bandwidth probe (design doc §6 E5): intra- and inter-node link curves.

1. idle single-pair matrix: every ordered (src, dst) pair exchanges one
   M-byte buffer via batch_isend_irecv (the migration primitive), timed with
   device events on the receiving side;
2. k-concurrent aggregation for k in {1, 2, 4, 8}: k disjoint pairs transfer
   simultaneously, aggregate BW = k * M / elapsed (rotated matchings);
3. contended selected pairs within and across nodes, with a matmul kernel backlog on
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
import socket
import statistics
import time

import torch
import torch.distributed as dist


def timed_batch_exchange(send_to, recv_from, tensor, group):
    """One batch_isend_irecv duplex exchange; returns device-time ms or None."""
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


def measure_pair(src, dst, rank, tensor, group, *, reps, contention_stream=None):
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
    for _rep in range(reps):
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
    parser.add_argument("--hidden-size", type=int, choices=(4096, 5120), default=4096)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--output", default="p2p_bw.json")
    parser.add_argument("--world-only", action="store_true")
    args = parser.parse_args()

    hw_env = {key: os.environ.get(key, "") for key in
              ("HSA_OVERRIDE_GFX_VERSION", "DTK_VERSION", "TORCH_COMPILE_DISABLE")}
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    world_start = time.perf_counter()
    dist.init_process_group(
        backend="nccl", device_id=torch.device(f"cuda:{local_rank}")
    )
    rank = dist.get_rank()
    world = dist.get_world_size()
    group = dist.group.WORLD
    ready = torch.ones(1, device="cuda")
    dist.all_reduce(ready)
    torch.cuda.synchronize()
    world_seconds = time.perf_counter() - world_start

    if args.world_only:
        samples = [None] * world
        dist.all_gather_object(samples, world_seconds)
        if rank == 0:
            with open(args.output, "w") as stream:
                json.dump({"world": world, "world_connect_s": max(samples), "hw_env": hw_env}, stream)
        dist.destroy_process_group()
        return

    numel = args.mbytes * 2**20 // 2  # bf16 elements
    tensor = torch.randn(numel, dtype=torch.bfloat16, device="cuda")
    contention_stream = torch.cuda.Stream()

    nodes = [None] * world
    dist.all_gather_object(nodes, socket.gethostname())
    result = {
        "probe": "p2p_bw",
        "mbytes": args.mbytes,
        "world": world,
        "world_connect_s": world_seconds,
        "hw_env": hw_env,
        "rank_to_node": nodes,
        "throughput_unit": "GiB/s",
        "pair_latency_us": {},
        "single_pair_idle_gb_s": {},
        "single_pair_contended_gb_s": {},
        "k_concurrent": {},
        "broadcast_ms": {},
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    # --- curve 1: idle single-pair matrix ---------------------------------
    for src, dst in itertools.permutations(range(world), 2):
        ms = measure_pair(src, dst, rank, tensor, group, reps=args.reps)
        small = measure_pair(src, dst, rank, tensor[:1], group, reps=args.reps)
        if ms is not None:
            result["pair_latency_us"][f"{src}->{dst}"] = small * 1000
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
                sends, recvs = dict(pairs), dict((d, s) for s, d in pairs)
                ms = timed_batch_exchange(sends.get(rank), recvs.get(rank), tensor, group)
                # The slowest concurrent transfer defines aggregate throughput.
                elapsed = tensor.new_tensor(ms or 0.0, dtype=torch.float32)
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                times.append(elapsed.item())
            aggregates.append(k * args.mbytes / 1024 / (statistics.median(times) / 1e3))
        if aggregates:
            result["k_concurrent"][str(k)] = round(
                sorted(aggregates)[len(aggregates) // 2], 3
            )

    # --- curve 3: contended single-pair (a spread of pairs) -----------------
    by_node = {node: [i for i, name in enumerate(nodes) if name == node] for node in nodes}
    local = [(ranks[i], ranks[i ^ 1]) for ranks in by_node.values()
             for i in range(len(ranks) // 2 * 2)]
    remote = [(a[0], b[0]) for a, b in itertools.permutations(by_node.values(), 2)]
    for src, dst in local + remote:
        ms = measure_pair(
            src, dst, rank, tensor, group, reps=args.reps, contention_stream=contention_stream
        )
        if ms is not None:
            result["single_pair_contended_gb_s"][f"{src}->{dst}"] = round(
                args.mbytes / 1024 / (ms / 1e3), 3
            )

    # Full-sized training activation for the selected calibration grid
    # (2048 tokens x hidden size x BF16). Warm the subgroup before sampling.
    activation = torch.empty(2048 * args.hidden_size, device="cuda", dtype=torch.bfloat16)
    result["boundary_payload_bytes"] = activation.numel() * activation.element_size()
    result["boundary_broadcast_us"] = {}
    # --- broadcast primitive ------------------------------------------------
    for size in sorted({n for n in (2, 4, 8, world) if n <= world}):
        members = list(range(size))
        key = f"bcast{len(members)}"
        sub = dist.new_group(ranks=members, backend="nccl")
        times = []
        for _rep in range(args.reps):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            dist.barrier(group)
            start.record()
            if rank in members:
                dist.broadcast(tensor, src=members[0], group=sub)
            end.record()
            torch.cuda.synchronize()
            if rank == members[-1]:
                times.append(start.elapsed_time(end))
        if times and rank == members[-1]:
            result["broadcast_ms"][key] = round(sorted(times)[len(times) // 2], 3)

        if len({nodes[r] for r in members}) == 1 and rank in members:
            dist.broadcast(activation, src=members[0], group=sub)
            torch.cuda.synchronize()
            samples = []
            for _ in range(args.reps):
                dist.barrier(group=sub)
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                dist.broadcast(activation, src=members[0], group=sub)
                end.record()
                end.synchronize()
                elapsed = activation.new_tensor(start.elapsed_time(end) * 1000, dtype=torch.float32)
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX, group=sub)
                samples.append(elapsed.item())
            result["boundary_broadcast_us"][str(size)] = statistics.median(samples)

    # Each destination owns its measurement. Merge before serializing on rank zero.
    gathered = [None] * world
    dist.all_gather_object(gathered, result)
    if rank == 0:
        for field in ("single_pair_idle_gb_s", "single_pair_contended_gb_s", "pair_latency_us", "broadcast_ms", "boundary_broadcast_us"):
            result[field] = {k: v for part in gathered for k, v in part[field].items()}
        if len(result["single_pair_idle_gb_s"]) != world * (world - 1):
            raise ValueError("incomplete ordered bandwidth matrix")
        result["world_connect_s"] = max(part["world_connect_s"] for part in gathered)
        idle = result["single_pair_idle_gb_s"]
        cont = result["single_pair_contended_gb_s"]
        if idle and cont:
            common = sorted(set(idle) & set(cont))
            decays = [(idle[p] - cont[p]) / idle[p] for p in common if idle[p] > 0]
            result["contended_decay_median"] = round(
                sorted(decays)[len(decays) // 2], 3
            )
        out = args.output
        with open(out, "w") as fh:
            json.dump(result, fh, indent=2)
        print(json.dumps(result, indent=2))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
