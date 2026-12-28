"""Guard one controller on the login node.

python3 -B soft/scripts/mistral_guard.py --jobids J1,J2 -- rh/scripts/run_resihp_chain.py ...
With no command, print the exclusion option for the current scheduling snapshot.
For offline previews, invoke the controller directly without this cluster preflight.
"""
import argparse
import getpass
import os
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path("/public/home/qianyj1/harry/lxh/e2e_runs")
BAD = {"a14r4n15", "a12r3n06", "f14r1n01", "f14r1n02"}
CONTROLLERS = {"soft/scripts/mistral_burst.py", "soft/scripts/batch4_cluster.py",
               "rh/scripts/run_resihp_chain.py", "ch/scripts/chain_run.py", "nx/hygon_adapter/run.py"}


def _read(*argv):
    return subprocess.check_output(argv, stdin=subprocess.DEVNULL, text=True, timeout=45).strip()


def _hosts(value):
    nodes = _read("scontrol", "show", "hostnames", value).split()
    if not nodes or len(set(nodes)) != len(nodes) or any(not re.fullmatch(r"[A-Za-z0-9][\w.-]*", n) for n in nodes):
        raise ValueError("invalid Slurm host list")
    return nodes


def active(job):
    """Combine both views. Missing controller evidence cannot certify a free node."""
    queue = _read("squeue", "--steps", "-j", job, "-h", "-o", "%i %N")
    details = _read("scontrol", "-o", "show", "step", job)
    if not details:
        raise ValueError(f"no controller step records for {job}")
    rows = set(queue.splitlines())
    for line in details.splitlines():
        fields = dict(item.split("=", 1) for item in line.split() if "=" in item)
        if fields.get("State") not in {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT"}:
            rows.add(fields.get("StepId", "") + " " + fields.get("NodeList", ""))
    blocked = set()
    for row in rows:
        step, nodes = row.split()
        if not step.startswith(job + "."):
            raise ValueError(f"unexpected step {step}")
        if step not in {job + ".batch", job + ".extern"}:
            blocked.update(_hosts(nodes))
    return blocked


def snapshot(jobids):
    jobs = jobids.split(",")
    if len(set(jobs)) != len(jobs) or not all(re.fullmatch("[1-9][0-9]*", j) for j in jobs):
        raise ValueError("specify distinct positive allocation IDs")
    if shutil.disk_usage(RUNS).free < 30 * 10**9:
        raise ValueError(f"need 30 GB free under {RUNS}")
    live, excluded = [], BAD.copy()
    for job in jobs:
        if _read("squeue", "-h", "-j", job, "-u", getpass.getuser(), "-t", "RUNNING", "-o", "%i") == job:
            excluded.update(active(job))
            live.append(job)
    if not live:
        raise ValueError("no named RUNNING allocation available")
    return live, excluded


def _install(system, jobs, excluded):
    """Narrow the existing check_idle probe to safe hosts in this controller process only."""
    def eligible(job, hosts):
        if job not in jobs:
            raise ValueError("unexpected job")
        blocked = excluded | active(job)
        nodes = [n for n in hosts if n not in blocked]
        if not nodes:
            raise ValueError(f"no eligible nodes in {job}")
        return nodes

    if system == "soft":
        sys.path.insert(0, str(ROOT / "soft/experiments/e2e_eval"))
        import allocation_pool
        original = allocation_pool.read_job

        def read_job(job, *, required=0, record=None):
            left, hosts = original(job, required=required, record=record)
            nodes = eligible(job, hosts)
            if record is not None:
                record["hosts"] = ",".join(nodes)
            return left, nodes

        allocation_pool.read_job = read_job
    elif system == "rh":
        sys.path.insert(0, str(ROOT / "rh"))
        from resihp import chain_nodes
        original = chain_nodes._probe

        def probe(job, size, hosts, commands):
            nodes = eligible(job, _hosts(hosts))
            return original(job, len(nodes), ",".join(nodes), commands)

        chain_nodes._probe = probe
    elif system == "ch":
        sys.path.insert(0, str(ROOT / "ch/src"))
        from chameleon import chain_slurm
        original = chain_slurm._probe

        def probe(job, hosts, size, info):
            nodes = eligible(job, _hosts(hosts))
            return original(job, ",".join(nodes), len(nodes), info)

        chain_slurm._probe = probe
    else:
        import launch

        # RCCLX rechecks both step views, including its own step ID at worker startup.
        launch.BAD.update(excluded)


def children_only(system):
    """Use the controllers' owned-srun fallback even when step receipts are available."""
    if system == "soft":
        import slurm_steps
        stop = slurm_steps._stop
        slurm_steps._stop = lambda children, steps: stop(children, {})
    elif system == "rh":
        from resihp import chain_steps
        stop = chain_steps._cancel
        chain_steps._cancel = lambda children, steps, log: stop(children, {}, log)
    elif system == "ch":
        import launch_chain
        stop = launch_chain.cancel_running
        launch_chain.cancel_running = lambda processes, confirmed: stop(processes, {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobids", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if command:
        path = Path(command[0]).resolve(strict=True)
        relative = path.relative_to(ROOT).as_posix()
        if relative not in CONTROLLERS or any(arg.startswith("--job") or arg == "--" for arg in command[1:]):
            parser.error("use one supported controller and pass job IDs to the guard only")
        if relative.endswith("batch4_cluster.py") and command[1:2] in (["worker"], ["node"]):
            parser.error("invoke the login controller only")
    jobs, excluded = snapshot(args.jobids)
    option = ["--exclude-nodes", ",".join(sorted(excluded))]
    print(*option, flush=True)
    if not command:
        return
    system = relative.split("/")[0]
    sys.path.insert(0, str(path.parent))
    sys.argv = [str(path), *command[1:], "--jobids", ",".join(jobs)]
    if system == "soft":
        sys.argv.extend(option)
    os.environ.pop("NCCL_MAX_NCHANNELS", None)
    with open(os.devnull, "rb") as empty:
        os.dup2(empty.fileno(), 0)
    _install(system, jobs, excluded)
    children_only(system)
    runpy.run_path(str(path), run_name="__main__")


if __name__ == "__main__":
    main()
