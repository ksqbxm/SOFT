"""Construct the supplied target training groups on an isolated torchrun allocation."""
import argparse
import hashlib
import json
import os
import re
import socket
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.distributed as dist
from megatron.core.nonuniform_parallel import (
    NonuniformParallelRuntime, initialize_nonuniform_distributed)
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


MODES = ("serial-all", "parallel-all", "serial-used", "parallel-used", "topo-dump", "topo-reuse")


def topo_hash(path):
    content = path.read_bytes()
    root = ET.fromstring(content)
    if root.tag != "system" or not root.findall(".//gpu"):
        raise ValueError(f"incomplete RCCL topology: {path}")
    return hashlib.sha256(content).hexdigest()


def configure_topology(mode, me, local, host):
    """Select a single writer per machine, before initializing any communicator."""
    for key in ("NCCL_TOPO_FILE", "NCCL_TOPO_DUMP_FILE", "NCCL_TOPO_DUMP_FILE_RANK"):
        os.environ.pop(key, None)
    if mode not in ("topo-dump", "topo-reuse"):
        return None
    directory = Path(os.environ["PROBE_TOPO_DIR"])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{host}.xml"
    if mode == "topo-dump":
        # All ranks must take part in local topology fusion. The first global
        # rank on each node is the sole writer of that node's file.
        if path.exists():
            raise FileExistsError(f"stale topology: {path}")
        os.environ["NCCL_TOPO_DUMP_FILE"] = str(path)
        os.environ["NCCL_TOPO_DUMP_FILE_RANK"] = str(me - local)
    else:
        topo_hash(path)
        os.environ["NCCL_TOPO_FILE"] = str(path)
    return path


def run(directory, mode, layout, sequence_parallel):
    me, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    host = os.getenv("PROBE_NODE_NAME") or os.getenv("SLURMD_NODENAME") or socket.gethostname()
    path = configure_topology(mode, me, local, host)
    os.environ.update(NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT,GRAPH,ENV",
                      NCCL_DEBUG_FILE=str(directory / f"rank-{me}.rccl.log"))
    initialize_nonuniform_distributed()
    evidence = directory / f"rank-{me}.json"
    if mode == "topo-dump":
        # Dump only the full WORLD so later smaller groups cannot overwrite it.
        value = torch.ones(1, dtype=torch.int64, device="cuda")
        dist.all_reduce(value)
        if value.item() != dist.get_world_size():
            raise ValueError("incorrect WORLD sum during topology dump")
        dist.destroy_process_group()
        evidence.write_text(json.dumps(dict(rank=me, mode=mode, host=host, topo_sha256=topo_hash(path))))
        return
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
    evidence.write_text(json.dumps(dict(rank=me, mode=mode, host=host, groups=rows,
                                         object_s=(allocated-begin)*1e-9, warm_wall_s=(finished-begin_warm)*1e-9,
                                         topo_sha256=topo_hash(path) if path else None)))


def check(directory, mode, size, layout, sequence_parallel):
    expected_specs = () if mode == "topo-dump" else tuple(specs(layout, mode.endswith("-used"), sequence_parallel))
    worst = 0
    nodes = {}
    per_rank = {}
    for rank in range(size):
        row = json.loads((directory / f"rank-{rank}.json").read_text())
        if row["rank"] != rank or row["mode"] != mode:
            raise ValueError(f"incorrect rank or mode for {rank}")
        if mode in ("topo-dump", "topo-reuse"):
            host = row["host"]
            path = Path(os.environ["PROBE_TOPO_DIR"]) / f"{host}.xml"
            if row["topo_sha256"] != topo_hash(path):
                raise ValueError(f"topology changed on {host}")
            nodes[host] = nodes.get(host, 0) + 1
            if mode == "topo-dump":
                continue
        expected = [(ns, group) for ns, group in expected_specs if rank in group]
        observed = [(g["namespace"], tuple(g["members"])) for g in row["groups"]]
        if expected != observed:
            raise ValueError(f"missing group evidence for {rank}")
        worst = max(worst, row["object_s"] + row["warm_wall_s"])
        log_path = directory / f"rank-{rank}.rccl.log"
        log = log_path.read_text(errors="replace") if log_path.is_file() else ""
        if mode == "topo-reuse" and expected and f"NCCL_TOPO_FILE set by environment to {path}" not in log:
            raise ValueError(f"RCCL did not confirm reading the supplied topology on rank {rank}")
        timings = re.findall(r"Init timings .*?nranks (\d+) total ([\d.]+).*?topo ([\d.]+)", log)
        per_rank[rank] = [dict(width=int(n), init_s=float(t), topo_s=float(topo)) for n, t, topo in timings]
    if nodes and any(count != 8 for count in nodes.values()):
        raise ValueError("expected exactly eight local ranks per topology")
    return dict(status="passed", mode=mode, max_local_setup_s=None if mode == "topo-dump" else worst,
                nodes=nodes, init_timings=per_rank)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--check", type=int)
    args = parser.parse_args()
    layout = None
    if args.mode != "topo-dump":
        layout = NonuniformParallelLayout.from_dict(json.loads(Path(os.environ["PROBE_TARGET_LAYOUT"]).read_text()))
    sp = os.environ.get("PROBE_SEQUENCE_PARALLEL", "0")
    if sp not in ("0", "1"):
        raise ValueError("PROBE_SEQUENCE_PARALLEL must be 0 or 1")
    if args.check is None:
        run(args.output, args.mode, layout, sp == "1")
    else:
        print(json.dumps(check(args.output, args.mode, args.check, layout, sp == "1")))
