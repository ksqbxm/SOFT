"""NCCL connectivity test for two Slurm jobs with eight devices each."""

import math
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

from experiments.e2e_eval.config import ENV, IMAGE, read_json, write_json
from experiments.e2e_eval.nfs import publish_marker, wait_files
from experiments.e2e_eval.store_launch import check_exchange

PAIR = [0, 8]
ELEMENTS = 262144  # 1 MiB FP32, including the inter-node transport path.


def worker(folder: Path) -> None:
    """Run inside torchrun. Only members of the cross-node pair reduce twice."""
    import torch
    import torch.distributed as dist

    local = int(os.environ["LOCAL_RANK"])
    hosts = os.environ["BATCH4_HOSTS"].split(",")
    host = os.environ["SLURMD_NODENAME"]
    if (len(hosts) != 2 or hosts[0] == hosts[1] or torch.cuda.device_count() != 8
            or int(os.environ["LOCAL_WORLD_SIZE"]) != 8
            or any(os.getenv(k) != v for k, v in ENV.items() if k.startswith("NU_"))):
        raise RuntimeError("expected two eight-device nodes with production NU settings")
    torch.cuda.set_device(local)
    timeout = timedelta(seconds=90)
    dist.init_process_group("nccl", timeout=timeout)
    try:
        rank = dist.get_rank()
        if dist.get_world_size() != 16 or rank != hosts.index(host) * 8 + local:
            raise RuntimeError(f"unexpected cross-job placement {host=} {local=} {rank=}")

        def reduce(group, expected):
            data = torch.full((ELEMENTS,), rank + 1, device="cuda", dtype=torch.float32)
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            dist.all_reduce(data, op=dist.ReduceOp.SUM, group=group)
            torch.cuda.synchronize()
            ms = (time.perf_counter_ns() - start) / 1e6
            if not data.eq(expected).all().item():
                raise RuntimeError(f"rank {rank}: NCCL SUM expected {expected} in every element")
            return dict(value=data[0].item(), ms=ms)

        world = reduce(dist.group.WORLD, 136)
        pair = dist.new_group(ranks=PAIR, backend="nccl", timeout=timeout)
        subgroup = reduce(pair, 10) if rank in PAIR else None
        # Keep all 16 workers alive until both participants have checked the result.
        dist.barrier(device_ids=[local])
        if rank in PAIR:
            dist.destroy_process_group(pair)
    finally:
        dist.destroy_process_group()
    publish_marker(folder / f"rank-{rank}.json", dict(
        rank=rank, host=host, local_rank=local, world=world, subgroup=subgroup))


def probe(suite, folder: Path) -> None:
    """Require both Slurm receipts and all worker checks before training starts."""
    hosts = suite.nodes
    if len(hosts) != 2 or len({suite.pool["by_node"][host] for host in hosts}) != 2:
        raise ValueError("cross-job smoke needs two different jobs")
    log = folder / "nccl.log"
    suite.step(2, log, "torchrun", "scripts/cross_job_gpu.py", folder,
               env={"SOFT_EXCHANGE_TIMEOUT_S": "10"}, timeout=240)
    allocation = read_json(folder / "nccl.log.provenance.json")["allocation"]
    if ([(r["node"], r["jobid"]) for r in allocation] != [(h, suite.pool["by_node"][h]) for h in hosts]
            or any(r["exit_code"] != 0 or not str(r["step_id"]).isdigit() for r in allocation)):
        raise ValueError("cross-job probe placement or exit mismatch")
    check_exchange(read_json(folder / "nccl.log.rdzv.json"), 2, 10)
    paths = [folder / f"rank-{i}.json" for i in range(16)]
    if not wait_files(paths, timeout=15):
        raise RuntimeError("incomplete cross-job NCCL results")
    rows = [read_json(p) for p in paths]
    for i, row in enumerate(rows):
        if (row["rank"], row["host"], row["local_rank"]) != (i, hosts[i // 8], i % 8):
            raise ValueError(f"wrong GPU placement for rank {i}")
        if i not in PAIR and row["subgroup"] is not None:
            raise ValueError(f"unexpected subgroup participant {i}")
    summary = dict(backend="nccl", image=IMAGE, nu_env={k: v for k, v in ENV.items() if k.startswith("NU_")},
                   allocation=allocation, payload_bytes=ELEMENTS * 4, ranks=rows)
    for name, members, expected in (("world", list(range(16)), 136), ("subgroup", PAIR, 10)):
        results = [rows[i][name] for i in members]
        if not all(r and r["value"] == expected and math.isfinite(r["ms"]) and r["ms"] > 0 for r in results):
            raise ValueError(f"bad {name} all_reduce result or duration")
        slowest = max(r["ms"] for r in results)
        summary[name] = dict(members=members, sum=expected, max_ms=slowest)
        print(f"NCCL {name} all_reduce ranks={members} SUM={expected} max_ms={slowest:.3f}", flush=True)
    write_json(folder / "summary.json", summary)


if __name__ == "__main__":
    worker(Path(sys.argv[1]))
