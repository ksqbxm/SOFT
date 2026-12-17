"""Select a deterministic, explicitly authorized group of idle Slurm nodes."""

import re
import subprocess
import time
from pathlib import Path


def parse_jobs(value: str) -> list[str]:
    """Accept only distinct allocation IDs, never step IDs, ranges or query options."""
    jobs = [part.strip() for part in value.split(",")]
    if len(set(jobs)) != len(jobs) or any(not re.fullmatch(r"[1-9][0-9]*", job) for job in jobs):
        raise ValueError("expected a comma-separated list of distinct positive Slurm job IDs")
    return jobs


def _seconds(left: str) -> int | None:
    if left == "UNLIMITED":
        return None
    match = re.fullmatch(r"(?:(?:(\d+)-)?(\d+):)?([0-5]?\d):([0-5]\d)", left)
    if not match:
        raise ValueError(f"unknown Slurm time left {left!r}")
    days, hours, minutes, seconds = map(int, match.groups("0"))
    return ((days * 24 + hours) * 60 + minutes) * 60 + seconds


def read_job(job: str, *, required: int = 0, record: dict | None = None) -> tuple[int | None, list[str]]:
    """Read exactly one live allocation. None means Slurm reported UNLIMITED."""
    import preflight

    if parse_jobs(job) != [job]:
        raise ValueError("expected a single job ID")
    try:
        output = subprocess.check_output(
            ["squeue", "-h", f"--jobs={job}", "-o", "%i|%T|%L|%D|%N"],
            stdin=subprocess.DEVNULL, text=True, timeout=30,
        )
        rows = [line.split("|") for line in output.splitlines() if line.partition("|")[0] == job]
        if len(rows) != 1:
            raise ValueError(f"expected exactly one squeue row for {job}")
        _, state, left, size, hosts = rows[0]
        if record is not None:
            record.update(state=state, time_left=left, hosts=hosts)
        if state != "RUNNING":
            raise ValueError(f"job {job} state {state}")
        seconds = _seconds(left)
        if seconds is not None and seconds < required:
            raise ValueError(f"job {job} has insufficient remaining time")
        nodes = preflight.nodes_for(hosts, int(size))
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"job {job} lookup failed: {exc}") from exc
    if not nodes:
        raise ValueError(f"job {job} has no allocated nodes")
    return seconds, nodes


def _probe(job: str, required: int, record: dict) -> list[str]:
    import preflight

    record["remaining_s"], nodes = read_job(job, required=required, record=record)
    argv = preflight.idle_command(job, record["hosts"], len(nodes))
    probe = subprocess.run(argv, stdin=subprocess.DEVNULL, text=True, capture_output=True, timeout=120)
    record.update(argv=argv, stdout=probe.stdout, stderr=probe.stderr, exit_code=probe.returncode)
    if probe.returncode:
        raise ValueError(f"check_idle exited {probe.returncode}")
    return preflight.idle_nodes(probe.stdout, nodes, None, excluded=())


def _choose(idle: dict, count: int, preferred: set, split_smoke: bool) -> dict:
    ordered = {job: sorted(nodes, key=lambda host: (host not in preferred, host))
               for job, nodes in idle.items()}
    if split_smoke:
        left, right = ordered
        for a in ordered[left]:
            for b in ordered[right]:
                if a != b:
                    return {a: left, b: right}
        return {}
    for job, nodes in ordered.items():
        if len(nodes) >= count:
            return dict.fromkeys(nodes[:count], job)
    chosen = {}
    for job, nodes in ordered.items():
        for node in nodes:
            chosen.setdefault(node, job)
            if len(chosen) == count:
                return chosen
    return chosen


def select_pool(run: Path, jobs: list[str], count: int, minutes: int, margin: int, *,
                preferred=(), split_smoke=False, nodelist=None, exclude_nodes=(), fresh=False) -> dict:
    """Probe only named allocations, choosing one job if possible before combining them."""
    from config import write_json

    if not jobs or parse_jobs(",".join(jobs)) != jobs or count < 1 or minutes < 1 or margin < 0:
        raise ValueError("invalid allocation, node count, duration or margin")
    if split_smoke and (count != 2 or len(jobs) != 2):
        raise ValueError("cross-job smoke needs exactly two jobs and two nodes")
    required = (minutes + margin) * 60
    records, idle, starts, remaining = {}, {}, {}, {}
    import preflight

    excluded = preflight.CHAIN_EXCLUDED.union(exclude_nodes)
    allowed = None
    if nodelist:
        requested = subprocess.check_output(["scontrol", "show", "hostnames", nodelist],
                                            stdin=subprocess.DEVNULL, text=True, timeout=30).split()
        allowed = set(requested)
        if not allowed or len(allowed) != len(requested):
            raise ValueError("empty or duplicate requested nodes")
    for job in jobs:
        starts[job] = time.monotonic()
        record = records[job] = {}
        try:
            nodes = _probe(job, required, record)
            # Keep the complete check_idle evidence. Exclusions precede reuse and rank assignment.
            eligible = [host for host in nodes if allowed is None or host in allowed]
            record["excluded_idle"] = sorted(excluded.intersection(eligible))
            idle[job] = [host for host in eligible if host not in excluded]
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            record["error"] = str(exc)
            idle[job] = []
    # Earlier jobs may have crossed the time gate during the later probes.
    for job in jobs:
        if not idle[job]:
            continue
        seconds = records[job]["remaining_s"]
        left = None if seconds is None else seconds - int(time.monotonic() - starts[job])
        if left is not None and left < required:
            idle[job] = []
            records[job]["error"] = "insufficient remaining time after probes"
        else:
            remaining[job] = left
    owners = _choose(idle, count, set(preferred), split_smoke)
    nodes = sorted(owners)
    plan = dict(nodes=nodes, by_node={h: owners[h] for h in nodes}, remaining_s=remaining,
                minutes=minutes, margin=margin, jobids=jobs, exclude_nodes=sorted(excluded))
    print(f"Need {count} nodes for {minutes} + {margin} minutes", flush=True)
    for job, record in records.items():
        if record.get("excluded_idle"):
            print(f"Job {job} excluded_idle={','.join(record['excluded_idle'])}", flush=True)
        print(f"Job {job} remaining={record.get('time_left', '?')} idle={len(idle[job])} "
              f"selected={list(owners.values()).count(job)}", record.get("error", ""), flush=True)
    if len(nodes) != count:
        raise ValueError(f"insufficient distinct TRUE_IDLE nodes for {count} requested nodes in {jobs}")
    # An insufficient allocation must not consume a fresh stage output name.
    if fresh:
        run.mkdir(parents=True, exist_ok=False)
    write_json(run / "preflight/pool.json", dict(plan, probes=records))
    for index, host in enumerate(nodes):
        print(f"node {index:02d} {host} -> job {owners[host]}", flush=True)
    return plan


def _hostnames(value: str) -> list[str]:
    """Parse exact hostnames without expanding Slurm ranges or querying other allocations."""
    names = [part.strip() for part in value.split(",")]
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) for name in names):
        raise ValueError("expected comma-separated hostnames")
    return names


def add_options(parser) -> None:
    """Expose the same allocation allowlist on suite and standalone controllers."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--jobid", help="one existing allocation")
    group.add_argument("--jobids", help="ordered comma-separated allocation IDs")
    parser.add_argument("--exclude-nodes", type=_hostnames, action="extend", default=[],
                        help="comma-separated exact hostnames to skip even when TRUE_IDLE")
    parser.add_argument("--margin-minutes", type=int, default=30)
    parser.add_argument("--estimate-minutes", type=int, help="override estimate per run, excluding margin")


def requested_jobs(args, *, dry=False) -> list[str]:
    """Never infer other allocations from the shared account."""
    if args.margin_minutes < 0 or (args.estimate_minutes is not None and args.estimate_minutes < 1):
        raise ValueError("need nonnegative margin and positive estimated minutes")
    if args.jobids is not None:
        return parse_jobs(args.jobids)
    if args.jobid is not None:
        jobs = parse_jobs(args.jobid)
        if len(jobs) != 1:
            raise ValueError("use --jobids for multiple allocations")
        return jobs
    return ["1234"] if dry else parse_jobs(input("Existing allocation IDs (comma separated): "))


def placement(nodes: list[str], reference: list[str], previous: list[str]) -> dict:
    """Report actual host changes independently of Slurm job changes."""
    return dict(nodes=nodes, t0_nodes=reference, previous_nodes=previous,
                changed_from_t0=nodes != reference if reference else None,
                changed_from_previous=nodes != previous if previous else None)
