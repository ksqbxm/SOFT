"""Construct the supplied target training groups on an isolated torchrun allocation."""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.distributed as dist

from megatron.core.nonuniform_parallel import (
    NonuniformParallelRuntime,
    initialize_nonuniform_distributed,
)
from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout


def specs(layout, used_only, sequence_parallel):
    topology = layout.build_topology(untied_embeddings=True)
    all_specs = NonuniformParallelRuntime._process_group_specs_by_namespace(topology)
    boundary_members = {
        tuple(sorted((*link.sender_tp_group, *link.receiver_tp_group) if sequence_parallel
                     else (link.sender_rank, link.receiver_rank)))
        for link in topology.stage_boundary_links
    }
    for ns, groups in all_specs.items():
        for ranks in groups:
            if used_only and ns == "nonuniform-parallel-boundary" and ranks not in boundary_members:
                continue
            yield ns, ranks


def run(directory, mode, layout, sequence_parallel):
    me, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    initialize_nonuniform_distributed()
    if max(layout.active_ranks) >= dist.get_world_size():
        raise ValueError("layout includes ranks beyond allocation")
    begin = time.perf_counter_ns()
    mine = []
    for ns, ranks in specs(layout, mode.endswith("-used"), sequence_parallel):
        # Unbound groups: defer native RCCL construction to first real use.
        group = dist.new_group(list(ranks), use_local_synchronization=False)
        if me in ranks:
            payload = torch.tensor([me + 1], device="cuda", dtype=torch.int64)
            mine.append((ns, ranks, group, payload))
    torch.cuda.synchronize()
    allocated = time.perf_counter_ns()
    # Align through the store so no unrelated WORLD collective is timed.
    store = dist.distributed_c10d._get_default_store()
    store.set(f"probe-ready/{me}", "1")
    store.wait([f"probe-ready/{r}" for r in range(dist.get_world_size())])
    begin_warm = time.perf_counter_ns()

    def warm(item):
        ns, ranks, group, payload = item
        torch.cuda.set_device(local)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            start = time.perf_counter_ns()
            dist.all_reduce(payload, group=group)
            stream.synchronize()
            end = time.perf_counter_ns()
            if payload.item() != sum(r + 1 for r in ranks):
                raise ValueError(f"bad reduction in {ns} {ranks}")
        return dict(namespace=ns, members=ranks, start_ns=start, end_ns=end)

    if mode.startswith("parallel") and mine:
        with ThreadPoolExecutor(max_workers=len(mine)) as pool:
            rows = list(pool.map(warm, mine))
    else:
        rows = [warm(item) for item in mine]
    finished = time.perf_counter_ns()
    # Exercise every communicator a second time in common order after first use.
    for _, ranks, group, payload in mine:
        dist.broadcast(payload, src=ranks[0], group=group)
        if payload.item() != sum(r + 1 for r in ranks):
            raise ValueError("incorrect post-warm value")
    dist.destroy_process_group()
    (directory / f"rank-{me}.json").write_text(json.dumps(dict(rank=me, mode=mode,
        object_s=(allocated-begin)*1e-9, warm_wall_s=(finished-begin_warm)*1e-9, groups=rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", required=True, choices=["serial-all", "parallel-all", "serial-used", "parallel-used"])
    parser.add_argument("--check", type=int)
    args = parser.parse_args()
    layout = NonuniformParallelLayout.from_dict(json.loads(Path(os.environ["PROBE_TARGET_LAYOUT"]).read_text()))
    sp = os.environ.get("PROBE_SEQUENCE_PARALLEL", "0")
    if sp not in ("0", "1"):
        raise ValueError("PROBE_SEQUENCE_PARALLEL must be 0 or 1")
    if args.check is None:
        run(args.output, args.mode, layout, sp == "1")
    else:
        specs_used = list(specs(layout, args.mode.endswith("-used"), sp == "1"))
        worst = 0
        for rank in range(args.check):
            row = json.loads((args.output / f"rank-{rank}.json").read_text())
            expected = [(ns, group) for ns, group in specs_used if rank in group]
            observed = [(g["namespace"], tuple(g["members"])) for g in row["groups"]]
            if row["rank"] != rank or row["mode"] != args.mode or expected != observed:
                raise ValueError(f"missing group evidence for {rank}")
            worst = max(worst, row["object_s"] + row["warm_wall_s"])
        print(json.dumps(dict(status="passed", mode=args.mode, max_local_setup_s=worst)))
