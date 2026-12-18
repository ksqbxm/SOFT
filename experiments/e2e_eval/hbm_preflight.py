"""Admission check before any SOFT worker loads Megatron or creates a process group."""
import json
import os
import shutil
import subprocess
from datetime import timedelta
from pathlib import Path

from config import chain_hbm_profile, read_json, write_json


def host_processes():
    """Run on the host before Docker, where other jobs' PIDs are visible."""
    rows = []
    for path in Path("/sys/class/kfd/kfd/proc").glob("*/vram_*"):
        try:
            used = int(path.read_text().strip())
            if used > 0:
                rows.append(dict(pid=int(path.parent.name), gpu_id=path.name[5:], vram_bytes=used))
        except (ValueError, OSError):
            continue
    if rows:
        return dict(source="kfd", processes=rows)
    for tool in ("/opt/hyhal/bin/hy-smi", "rocm-smi"):
        if not shutil.which(tool):
            continue
        try:
            result = subprocess.run([tool, "--showpids"], stdin=subprocess.DEVNULL, capture_output=True,
                                    text=True, errors="replace", timeout=2)
            if result.returncode == 0 and result.stdout.strip():
                return dict(source=tool, output=result.stdout[:8192])
        except (OSError, subprocess.TimeoutExpired):
            continue
    return dict(source="unavailable")


def inspect_card(cuda, device, limit):
    """A missing or inconsistent reading must never admit a worker."""
    try:
        cuda.set_device(device)
        reserved = cuda.memory_reserved(device)
        free, capacity = cuda.mem_get_info(device)
        outside = capacity - reserved - free
        if not (capacity > 0 and 0 <= reserved <= capacity and 0 <= free <= capacity and outside >= 0):
            raise ValueError(f"invalid HBM counters {capacity=} {reserved=} {free=}")
    except Exception as exc:
        return dict(blocked=True, probe_error=repr(exc))
    return dict(capacity_bytes=capacity, reserved_bytes=reserved, free_bytes=free,
                outside_allocator_bytes=outside, external_budget_exceeded=outside > limit,
                blocked=outside > limit)


def admit(recorder, attempt, cuda, store):
    rank = recorder.rank
    node, device = divmod(rank, 8)
    nodes = attempt["nodes"]
    world = 8 * len(nodes)
    directory = Path(attempt["directory"])
    limit = chain_hbm_profile(world)["reserve_bytes"]
    row = dict(hostname=nodes[node], local_device=device, external_budget_bytes=limit,
               **inspect_card(cuda, device, limit))
    if device == 0:
        try:
            row["host_gpu_processes"] = read_json(directory / f"hbm-host-{node}.json")
        except (OSError, ValueError):
            row["host_gpu_processes"] = dict(source="unavailable")
    # Each rank flushes its own evidence before announcing readiness. No NFS polling.
    recorder.emit("hbm_preflight", **row)
    store.set(str(rank), json.dumps(row))
    if rank == 0:
        keys = [str(i) for i in range(world)]
        store.wait(keys)
        cards = [json.loads(data) for data in store.multi_get(keys)]
        bad = [i for i, card in enumerate(cards) if card["blocked"]]
        if bad:
            write_json(directory / "hbm-blocked.json", dict(cards=cards, bad_ranks=bad), fsync=True)
        store.set("decision", "stop" if bad else "go")
    return store.get("decision") == b"go"


def before_training(recorder, attempt):
    import torch
    from torch.distributed import PrefixStore, TCPStore

    # Static torchrun already owns this listener. Do not initialize RCCL to check RCCL headroom.
    client = TCPStore(os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]), world_size=None,
                      is_master=False, timeout=timedelta(seconds=30), wait_for_workers=False)
    return admit(recorder, attempt, torch.cuda, PrefixStore("soft-hbm-preflight", client))


def report_blocked(run):
    """Print on the login node, since worker stdout is redirected into rank logs."""
    directory = run / "attempts/0"
    receipt = directory / "hbm-blocked.json"
    if not receipt.is_file():
        return False
    report = read_json(receipt)
    cards = report["cards"]
    hosts = sorted({cards[i]["hostname"] for i in report["bad_ranks"]})
    print("HBM PREFLIGHT BLOCKED", ", ".join(hosts), flush=True)
    for rank, row in enumerate(cards):
        value = row.get("outside_allocator_bytes")
        reading = row["probe_error"] if value is None else f"{value / 2**30:.6f} GiB ({value} B)"
        print(f"{row['hostname']} GPU {row['local_device']} rank {rank} outside={reading}",
              "BLOCKED" if row["blocked"] else "OK", flush=True)
    # A pre-training stop has no normal training log or metrics to parse.
    target = run / "measurements/events.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as dest:
        for rank in range(len(cards)):
            with (directory / f"events/rank-{rank}.jsonl").open("rb") as src:
                shutil.copyfileobj(src, dest)
    return True
