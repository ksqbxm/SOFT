"""Reconcile c10d PG IDs and RCCL init records in single-fault SOFT runs."""
import argparse
import json
import re
import tarfile
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

PG = re.compile(r"^I\d+ (\d+):(\d+):(\d+\.\d+).*?\[PG ID (\d+) PG GUID (\S+)")
INIT = re.compile(r"Init timings - .*? nranks (\d+) total ([0-9.]+) \((.+)\)")
RUN = re.compile(r"(.*?/soft-8b-single_gpu-r0)/(?:measurements/events.jsonl|attempts/0/ranks/rank-(\d+).log)$")


def decode_rank(lines, fault_s, members):
    """Attach sizes to the same local PG ID, retaining host and device clocks separately."""
    # All runs in this archive use UTC+8 glog timestamps.
    local = datetime.fromtimestamp(fault_s, timezone(timedelta(hours=8)))
    anchor = local.hour * 3600 + local.minute * 60 + local.second + local.microsecond / 1e6
    groups = {}
    retired = []
    created = []
    world = None
    detected = False
    for lineno, line in enumerate(lines, 1):
        if '"event": "recovery_step_done"' in line:
            break
        if '"event": "fault_detected"' in line:
            detected = True
        match = PG.search(line)
        if match:
            hour, minute, second, pg, guid = match.groups()
            when = int(hour) * 3600 + int(minute) * 60 + float(second) - anchor
            if "initialization options: size:" in line:
                item = dict(pg=int(pg), guid=guid, start_s=when, line=lineno,
                            size=int(line.split("options: size: ")[1].split(",")[0]))
                groups[pg] = item
                if detected:
                    created.append(item)
            elif detected and "Launching ProcessGroupNCCL abort" in line:
                groups[pg]["abort_start_s"] = when
            elif detected and "aborts successfully" in line:
                row = groups[pg]
                row.update(abort_end_s=when, abort_s=when - row["abort_start_s"])
                retired.append(row)
            elif detected and "NCCL_DEBUG:" in line:
                groups[pg]["end_s"] = when
        match = INIT.search(line)
        if match:
            size, total, components = match.groups()
            detail = {key: float(value) for key, value in re.findall(r"(\w+) ([0-9.]+)", components)}
            if not detected and int(size) == members:
                world = dict(line=lineno, size=members, init_s=float(total), **detail)
            elif detected:
                target = created[-1]
                if target["size"] != int(size) or "init_s" in target:
                    raise ValueError(f"init does not match PG at line {lineno}")
                target.update(init_s=float(total), **detail)
    if world is None or not retired or not created or any("init_s" not in g for g in created):
        raise ValueError("incomplete RCCL recovery window")
    return dict(world=world, aborts=retired, groups=created, abort_s=sum(r["abort_s"] for r in retired))


def analyze(events, logs):
    """Return per-rank init intervals and global extrema relative to rank 0 fault_start."""
    fault_s = next(e["wall_ns"] for e in events if e["event"] == "fault_start" and e["rank"] == 0) / 1e9
    group_ends = {e["rank"]: e for e in events if e["event"] == "training_groups_end"}
    data = {}
    for rank, end in group_ends.items():
        row = decode_rank(logs[rank], fault_s, len(group_ends))
        row["group_end_s"] = end["wall_ns"] / 1e9 - fault_s
        row["wrapper_s"] = end["duration_s"]
        data[rank] = row
    complete = max((r["group_end_s"], rank) for rank, r in data.items())
    first = min((e["wall_ns"] / 1e9 - fault_s, e["rank"]) for e in events if e["event"] == "transfer_end")
    first_start = min((e["wall_ns"] / 1e9 - fault_s - e["duration_s"], e["rank"])
                      for e in events if e["event"] == "transfer_end")
    commits = [e for e in events if e["event"] == "commit" and e["iteration"] == 4]
    peak = max(e["peak_allocated_bytes"] for e in commits)
    return dict(ranks=data, last_group=complete, first_transfer_end=first, first_transfer_start=first_start,
                launch_gap_s=first_start[0] - complete[0], completion_gap_s=first[0] - complete[0],
                fault_spread_s=max(e["wall_ns"] / 1e9 - fault_s for e in events if e["event"] == "fault_start"),
                peak_bytes=peak, peak_ranks=sorted(e["rank"] for e in commits if e["peak_allocated_bytes"] == peak))


def read_runs(path):
    """Read evidence directly without extracting archives."""
    files = defaultdict(dict)
    with tarfile.open(path) as archive:
        for info in archive:
            match = RUN.fullmatch(info.name)
            if match and info.isfile():
                root, rank = match.groups()
                files[root][rank] = archive.extractfile(info).read().decode("utf-8", errors="replace").splitlines()
    for root, records in sorted(files.items()):
        events = [json.loads(line) for line in records.pop(None)]
        yield root, analyze(events, {int(k): v for k, v in records.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(dict(read_runs(args.archive)), indent=2, allow_nan=False))
