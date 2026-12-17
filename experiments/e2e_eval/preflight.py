"""Read bare hy-smi tables on every allocated node before starting any container."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from config import external_dir, write_json

IDLE_SCRIPT = "/public/home/qianyj1/harry/lxh/e2e_runs/check_idle.py"
CHAIN_EXCLUDED = {"a14r4n15", "a12r3n06", "f14r1n01", "f14r1n02"}
BLACKLIST = CHAIN_EXCLUDED | set("a12r1n09 a14r4n12 a14r4n14 a14r4n17 f14r1n11 a12r3n01 a12r3n02 a12r4n05".split())


def allocation(table, count, jobid=None):
    eligible = []
    for line in table.splitlines():
        job, size, hosts = line.split()
        if job.isdecimal() and int(size) >= count and (jobid is None or jobid == job):
            eligible.append((int(size), int(job), hosts))
    if not eligible:
        raise ValueError(f"no eligible RUNNING allocation with {count} nodes")
    size, job, hosts = max(eligible)
    return str(job), size, hosts


def idle_nodes(output, expected, count, *, excluded=BLACKLIST):
    states = {}
    for line in output.splitlines():
        parts = line.split()
        if len(parts) < 2 or parts[0] in states:
            raise ValueError("invalid or duplicate check_idle node record")
        states[parts[0]] = parts[1]
    if set(states) != set(expected):
        raise ValueError("check_idle did not report the selected allocation exactly once")
    idle = sorted(node for node in states if states[node] == "TRUE_IDLE" and node not in excluded)
    if count is not None and len(idle) < count:
        raise ValueError(f"only {len(idle)} eligible idle nodes; need {count}")
    return idle[:count]


def idle_command(job, hosts, count):
    return ["srun", "--overlap", f"--jobid={job}", "-w", hosts, "-N", str(count),
            "--ntasks-per-node=1", "python3", IDLE_SCRIPT]


def select_idle(run, count, jobid, nodelist, *, excluded=BLACKLIST):
    if not jobid or not re.fullmatch("[0-9]+", jobid):
        raise ValueError("explicit Slurm job ID required")
    table = subprocess.check_output(["squeue", "-h", f"--jobs={jobid}", "-t", "RUNNING",
                                     "-o", "%i %D %N"], text=True, stdin=subprocess.DEVNULL)
    job, size, hosts = allocation(table, count, jobid)
    nodes = nodes_for(hosts, size)
    if nodelist:
        subset = subprocess.check_output(["scontrol", "show", "hostnames", nodelist], text=True).split()
        if not subset or not set(subset) <= set(nodes) or len(subset) != len(set(subset)):
            raise ValueError("requested nodes outside allocation or duplicated")
        nodes, hosts = subset, nodelist
    argv = idle_command(job, hosts, len(nodes))
    result = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
    write_json(run / "preflight/probe.json", dict(job=job, argv=argv, stdout=result.stdout,
                                                  stderr=result.stderr, exit_code=result.returncode))
    if result.returncode:
        raise ValueError(f"check_idle exited {result.returncode}")
    return job, idle_nodes(result.stdout, nodes, count, excluded=excluded), argv


def devices(table):
    columns = None
    cards = {}
    for line in table.splitlines():
        parts = line.split()
        if not parts:
            continue
        if {"HCU", "VRAM%", "HCU%"} <= set(parts):
            columns = [parts.index(name) for name in ("HCU", "VRAM%", "HCU%")]
        elif columns and len(parts) > columns[0] and parts[columns[0]].isdigit():
            if len(parts) <= max(columns):
                raise ValueError("truncated hy-smi row")
            device, vram, hcu = (parts[i] for i in columns)
            if (
                int(device) in cards
                or not all(re.fullmatch(r"[0-9]+(?:\.[0-9]+)?%", x) and float(x[:-1]) <= 100 for x in (vram, hcu))
            ):
                raise ValueError(f"invalid or duplicate hy-smi row: {line}")
            cards[int(device)] = (float(vram[:-1]), float(hcu[:-1]))
    if set(cards) != set(range(8)):
        raise ValueError(f"expected devices 0-7; found {sorted(cards)}")
    return cards


def command(job, hosts, count, directory):
    # A previously blocked baseline run may be retried. Keep its raw snapshots.
    attempt = 0
    raw = directory
    while raw.exists():
        attempt += 1
        raw = directory / f"probe-{attempt}"
    return [
        "srun",
        f"--jobid={job}",
        "--overlap",
        "-w",
        hosts,
        "-N",
        str(count),
        "--ntasks-per-node=1",
        "--output",
        str(raw / "%N.log"),
        "--error",
        str(raw / "%N.err"),
        "/opt/hyhal/bin/hy-smi",
    ]


def nodes_for(hosts, count):
    nodes = subprocess.check_output(["scontrol", "show", "hostnames", hosts], text=True).split()
    if len(nodes) != count or len(set(nodes)) != count:
        raise ValueError(f"expected {count} distinct allocated nodes, got {nodes}")
    return nodes


def probe_result(run, argv, issues):
    write_json(run / "preflight/result.json", dict(status="blocked" if issues else "ok", issues=issues, argv=argv))
    if issues:
        print("\n".join(issues), file=sys.stderr)
    return issues


def inspect_all(run, nodes, argv):
    raw = Path(argv[argv.index("--output") + 1]).parent
    raw.mkdir(parents=True, exist_ok=False)
    issues = []
    try:
        result = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
        if result.returncode:
            issues.append(f"srun exited {result.returncode}: {result.stderr.strip()}")
    except (OSError, subprocess.TimeoutExpired) as error:
        issues.append(str(error))
    for node in nodes:
        try:
            cards = devices((raw / f"{node}.log").read_text(encoding="utf-8"))
            for card, (vram, hcu) in sorted(cards.items()):
                if vram or hcu:
                    issues.append(f"{node} HCU {card}: VRAM%={vram:g}% HCU%={hcu:g}%")
        except (OSError, ValueError) as error:
            issues.append(f"{node}: {error}")
    return probe_result(run, argv, issues)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("job", "hosts", "count", "output"):
        p.add_argument(arg)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    run = external_dir(a.output)
    argv = command(a.job, a.hosts, int(a.count), run / "preflight")
    if a.dry_run:
        print(json.dumps(argv))
    else:
        try:
            nodes = nodes_for(a.hosts, int(a.count))
        except (OSError, subprocess.CalledProcessError, ValueError) as error:
            sys.exit(bool(probe_result(run, argv, [str(error)])))
        sys.exit(bool(inspect_all(run, nodes, argv)))
