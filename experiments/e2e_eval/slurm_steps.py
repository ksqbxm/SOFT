"""Launch one owned step per selected job for a single SOFT worker world."""

import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

from config import read_json, write_json
from nfs import publish_marker, wait_files


def partitions(pool: dict, nodes: list[str]) -> dict[str, list[str]]:
    """Partition the global host order without renumbering any worker."""
    if nodes != sorted(set(nodes)) or not nodes:
        raise ValueError("expected a unique, sorted global node list")
    groups = {}
    for node in nodes:
        job = pool["by_node"][node]
        if not re.fullmatch("[0-9]+", job) or job not in pool["remaining_s"] or job not in pool["jobids"]:
            raise ValueError(f"invalid allocation for {node}")
        groups.setdefault(job, []).append(node)
    return groups


def commands(pool: dict, nodes: list[str], payload: list[str]) -> dict[str, list[str]]:
    """Use identical attempt and worker arguments in all allocations."""
    return {job: ["srun", "--export=ALL", f"--jobid={job}", "--overlap", "--kill-on-bad-exit=1",
                  "--nodelist=" + ",".join(hosts), "-N", str(len(hosts)), "-n", str(len(hosts)),
                  "--ntasks-per-node=1", *payload]
            for job, hosts in partitions(pool, nodes).items()}


def record_step(cid: Path) -> None:
    """Publish the Slurm identity before Docker starts, outside the container."""
    nonce = os.getenv("SOFT_STEP_NONCE")
    if not nonce:
        return
    job = os.environ["SLURM_JOB_ID"]
    step = os.environ.get("SLURM_STEP_ID", os.environ.get("SLURM_STEPID", ""))
    if job != os.environ["SOFT_STEP_JOB"] or not re.fullmatch("[0-9]+", step):
        raise RuntimeError(f"invalid Slurm step identity {job}.{step}")
    publish_marker(cid.with_suffix(".step.json"), dict(nonce=nonce, node=os.environ["SLURMD_NODENAME"],
                                                        job=job, step=step))


def _receipts(pool, cids, nonce, *, complete):
    paths = {node: cid.with_suffix(".step.json") for node, cid in cids.items()}
    visible = wait_files(list(paths.values()), timeout=15 if complete else 3)
    steps, invalid = {}, set()
    for node, path in paths.items():
        job = pool["by_node"][node]
        try:
            row = read_json(path)
            step = row["step"]
            if (row["nonce"] != nonce or row["job"] != job or row["node"] != node
                    or not re.fullmatch("[0-9]+", step) or steps.setdefault(job, step) != step):
                invalid.add(job)
        except FileNotFoundError:
            if complete:
                invalid.add(job)
        except (OSError, KeyError, TypeError, ValueError):
            invalid.add(job)
    if complete and (invalid or not visible):
        raise RuntimeError(f"missing or inconsistent Slurm receipts for {sorted(invalid)}")
    return {j: s for j, s in steps.items() if j not in invalid}


def _stop(children, steps):
    # A missing receipt never authorizes cancellation by job ID, name or username.
    for job, child in children.items():
        if child.poll() is not None:
            continue
        if job in steps:
            target = f"{job}.{steps[job]}"
            if re.fullmatch(r"[0-9]+\.[0-9]+", target):
                try:
                    print("Stopping owned Slurm step", target, flush=True)
                    subprocess.run(["scancel", target], stdin=subprocess.DEVNULL, timeout=10, check=True)
                    continue
                except (OSError, subprocess.SubprocessError) as exc:
                    print("Step cancel failed", exc, file=sys.stderr)
        child.terminate()
    deadline = time.monotonic() + 35
    for child in children.values():
        try:
            child.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def supervise(pool: dict, argv: dict, cids: dict, out, timeout: float, provenance: Path) -> int:
    """Reap all owned srun processes, including on partial startup and interruption."""
    nonce = uuid.uuid4().hex
    children = {}
    steps = {}
    start = time.monotonic()
    groups = partitions(pool, list(cids))
    if set(argv) != set(groups):
        raise ValueError("incorrect step set")
    for job, cmd in argv.items():
        if (cmd[0] != "srun" or [x for x in cmd if x.startswith("--jobid=")] != [f"--jobid={job}"]
                or [x for x in cmd if x.startswith("--nodelist=")] != ["--nodelist=" + ",".join(groups[job])]):
            raise ValueError("step arguments differ from selected allocation")
    try:
        for job, cmd in argv.items():
            children[job] = subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                env=dict(os.environ, SOFT_STEP_NONCE=nonce, SOFT_STEP_JOB=job))
        while True:
            codes = {job: child.poll() for job, child in children.items()}
            for job, code in codes.items():
                if code:
                    print("Slurm step failed", job, code, file=sys.stderr)
                    return code
            if all(code == 0 for code in codes.values()):
                steps = _receipts(pool, cids, nonce, complete=True)
                return 0
            if time.monotonic() - start > timeout:
                raise TimeoutError(f"Slurm steps exceeded {timeout}s")
            time.sleep(.2)
    finally:
        if not steps:
            try:
                steps = _receipts(pool, cids, nonce, complete=False)
            finally:
                _stop(children, steps)
        data = read_json(provenance) if provenance.exists() else {}
        data["allocation"] = []
        for i, node in enumerate(cids):
            job = pool["by_node"][node]
            data["allocation"].append(dict(
                node=node, node_rank=i, jobid=job, step_id=steps.get(job), remaining_s=pool["remaining_s"][job],
                exit_code=children[job].returncode if job in children else None))
        write_json(provenance, data)
