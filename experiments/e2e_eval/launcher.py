"""Slurm/Docker launcher and checkpoint restart supervisor."""
from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import preflight
import slurm_steps
from config import (
    ATOMIC,
    CHAIN_NO_FAULT,
    DATA,
    DENSE_GPT,
    ROOT,
    TOKENIZER,
    cyclic_samples,
    digest,
    external_dir,
    layout,
    read_json,
    source_identity,
    surviving_ranks,
    train_argv,
    validate_spec,
    write_json,
)
from nfs import publish_marker, refresh_directory, wait_file, wait_files
from store_launch import agent_command


def docker_argv(spec_path: Path, attempt_path: Path, node_rank: int) -> list[str]:
    """Render exact Docker invocation; no shell evaluation of user strings."""
    spec, attempt = read_json(spec_path), read_json(attempt_path)
    return docker_command(spec, attempt, spec_path, attempt_path, node_rank)


def docker_command(spec: dict, attempt: dict, spec_path: Path, attempt_path: Path, node_rank: int) -> list[str]:
    """Pure command rendering shared by dry-run and node execution."""
    args = ["docker", "run", "--name", attempt["container_name"], "--rm", "--init",
            "--shm-size=64G", "--ipc=host", "--network=host", "--ulimit", "memlock=-1:-1"]
    if spec["env"].get("ROCR_VISIBLE_DEVICES") != "":
        args += ["--device=/dev/kfd", "--device=/dev/mkfd", "--device=/dev/dri",
                 "--cap-add=SYS_PTRACE", "--security-opt", "seccomp=unconfined",
                 "--group-add", "video", "--group-add", "render", "--privileged"]
    # The DCU torch wheel links librocm_smi64 even on CPU. No device files are
    # needed for this read-only library mount.
    args += ["-v", "/opt/hyhal:/opt/hyhal:ro"]
    args += ["-v", "/public/home/qianyj1:/public/home/qianyj1", "-w", str(ROOT)]
    for key, value in spec["env"].items():
        args += ["-e", f"{key}={value}"]
    cache = Path("/tmp") / attempt["container_name"]
    for key, subdir in (("XDG_CACHE_HOME", "xdg"), ("TORCH_EXTENSIONS_DIR", "torch_extensions"),
                        ("HF_HOME", "hf"), ("TRITON_CACHE_DIR", "triton")):
        args += ["-e", f"{key}={cache / subdir}"]
    args += ["-e", "PYTHONDONTWRITEBYTECODE=1"]
    args += ["-e", f"PYTHONPATH={ROOT}:{ROOT / 'Megatron-LM'}",
             spec["image"], "python3", str(Path(__file__).resolve()), "container",
             "--spec", str(spec_path), "--attempt", str(attempt_path), "--node-rank", str(node_rank)]
    return args


def torch_argv(spec_path: Path, attempt_path: Path, node_rank: int) -> list[str]:
    """Render one node's torchrun command."""
    spec, attempt = read_json(spec_path), read_json(attempt_path)
    return torch_command(spec, attempt, spec_path, attempt_path, node_rank, sys.executable)


def torch_command(spec, attempt, spec_path, attempt_path, node_rank, executable):
    run = Path(spec["output_dir"])
    entry = "entrypoint.py"
    if spec["env"].get("SOFT_KILL_PLAN"):
        if spec["method"] != "soft" or spec["mode"] != "chain" or attempt["attempt"]:
            raise ValueError("the kill supervisor is only available on a fresh SOFT chain")
        entry = "kill_supervisor.py"
    training = [str(Path(__file__).with_name(entry)), "--spec", str(spec_path),
                "--attempt", str(attempt_path),
                *train_argv(spec, spec_path.parent, run, load=attempt["attempt"] > 0)]
    return agent_command(executable, attempt["endpoint"], attempt["nodes"][0],
                         len(attempt["nodes"]), node_rank, training)


def stop_process(process: subprocess.Popen) -> None:
    """Stop only the owned launcher process group."""
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def outcome(run):
    from parse_logs import parse_run
    result = parse_run(run)
    return dict(run_dir=str(run), status=result["status"], issues=result["issues"])


def finish(run, attempt, history, exit_code, *, exhausted=False):
    """A process exit is raw evidence; only the verified measurement decides success."""
    write_json(run / "execution.json", dict(attempt=attempt, history=history,
               exit_code=exit_code, exhausted=exhausted))
    from hbm_preflight import report_blocked

    if report_blocked(run):
        return dict(run_dir=str(run), status="blocked", issues=["HBM preflight blocked before training"])
    if (run / "table.json").is_file():
        return dict(run_dir=str(run), status="exited" if exit_code == 0 else "failed", exit_code=exit_code)
    return outcome(run)


def run_spec(spec_path: Path, jobid: str, nodelist: str, dry_run: bool = False,
             port: int = 0, timeout: float = 7200, *, pool: dict | None = None) -> dict:
    """Run SOFT or a sequence of native checkpoint attempts in an existing job."""
    spec_path = spec_path.resolve()
    spec = read_json(spec_path)
    if spec["config_id"] != digest({k: v for k, v in spec.items() if k != "config_id"}):
        raise ValueError("spec fingerprint mismatch")
    validate_spec(spec)
    if read_json(spec_path.with_name("layout.json")) != layout(
            spec["model"], spec["world_size"], ranges=spec["initial_layer_ranges"], gbs=spec["gbs"]):
        raise ValueError("layout does not match spec")
    if spec["faults"] and read_json(spec_path.with_name("faults.json")) != {
        "inject_faults": True, "faults": [{k: e[k] for k in ("iteration", "kill_ranks")} for e in spec["faults"]]
    }:
        raise ValueError("fault config does not match spec")
    run = external_dir(spec["output_dir"])
    atomic = spec["mode"] == ATOMIC
    if port != 0:
        raise ValueError("fixed --port is no longer supported, use 0 for TCPStore")
    if (not atomic and (not jobid or not nodelist)) or timeout <= 0:
        raise ValueError("jobid, nodelist and positive timeout required")
    # Dry runs can be rendered on Windows without Slurm or cluster paths.
    placeholders = dry_run and (atomic or spec["mode"] == "chain" or not shutil.which("scontrol"))
    if not dry_run:
        for path in (ROOT, spec_path, run):
            if not path.is_relative_to(Path("/public/home/qianyj1")):
                raise ValueError(f"cluster code/config/output must be under the configured shared mount: {path}")
        if spec["mode"] == "chain":
            if {f.name for f in run.iterdir()} != {"table.json"}:
                raise FileExistsError(f"chain output must be fresh: {run}")
        else:
            run.mkdir(parents=True, exist_ok=False)
        from shared_samples import CACHE, applies, cache_for, verify

        cyclic = cyclic_samples(spec)
        if cyclic:
            if not applies(spec):
                raise ValueError("missing shared sample contract")
            write_json(run / "layout.json", spec["contract"]["initial_layout"])
            write_json(run / "rank_mapping.json", spec["contract"]["rank_mapping"])
        if applies(spec):
            if spec["seed"] != 1234 or (not cyclic and spec["train_iters"] > 1500):
                raise ValueError("14B evaluation outside shared sample contract")
            directory = cache_for(spec)
            checksum = verify(CACHE) if directory == CACHE else verify(directory, model=spec["model_name"])
            batches = read_json(directory / "cache.json")["batch_sha256"]
            write_json(run / "shared_samples.json", dict(directory=str(directory), cache_sha256=checksum,
                                                        batch_sha256=batches if cyclic else batches[:spec["train_iters"]]))
        # Claim shared directories on the host before container workers can create
        # root-owned parents for control_plane.json, online decisions or profiles.
        if spec["mode"] == "chain":
            (run / "measurements/online").mkdir(parents=True)
            (run / "online").mkdir()
            if "SOFT_KILL_PLAN" in spec["env"]:
                (run / "measurements/kill").mkdir()
        elif spec.get("diagnostic"):
            (run / "measurements").mkdir()
        write_json(run / "spec.json", spec)
        training_args = train_argv(spec, spec_path.parent, run)
        if "--save" in training_args:
            # Keep the save directory host-owned so the supervisor can publish snapshot.json.
            Path(training_args[training_args.index("--save") + 1]).mkdir(parents=True, exist_ok=True)
    count = spec["world_size"] // 8
    probe = []
    try:
        if pool:
            if spec["mode"] not in ("chain", *CHAIN_NO_FAULT) or spec["method"] != "soft":
                raise ValueError("multi-job steps require a SOFT chain or its no-fault reference")
            nodes = nodelist.split(",")
            if len(nodes) != count or nodes != pool["nodes"][:count]:
                raise ValueError("unexpected global host list")
            placeholders = False
            probe = [preflight.command(job, ",".join(hosts), len(hosts), run / "preflight" / job)
                     for job, hosts in slurm_steps.partitions(pool, nodes).items()]
        elif atomic and dry_run:
            jobid = jobid or "<selected-job>"
            nodes = [f"node{i:02}" for i in range(count)]
            probe = preflight.idle_command(jobid, nodelist or "<allocated-nodes>", "<candidate-node-count>")
            nodelist = ",".join(nodes)
        elif atomic:
            if spec["method"] == "ckpt_restart" and spec["faults"]:
                from atomic_checkpoint import producer_receipt
                producer_receipt(spec)
            jobid, nodes, probe = preflight.select_idle(run, count, jobid, nodelist)
            nodelist = ",".join(nodes)
        else:
            probe = preflight.command(jobid, nodelist, count, run / "preflight")
            nodes = [f"node{i}" for i in range(count)] if placeholders else preflight.nodes_for(nodelist, count)
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        if dry_run:
            raise
        preflight.probe_result(run, probe, [str(error)])
        return outcome(run)
    try:
        if not dry_run:
            if pool:
                issues = []
                for hosts, argv in zip(slurm_steps.partitions(pool, nodes).values(), probe, strict=True):
                    issues.extend(preflight.inspect_all(run, hosts, argv))
                preflight.probe_result(run, probe, issues)
            else:
                issues = preflight.probe_result(run, probe, []) if atomic else preflight.inspect_all(run, nodes, probe)
            if issues:
                return outcome(run)
            provenance = dict(source=source_identity(), nodes=nodes, jobid=jobid)
            if pool:
                from allocation_pool import read_job

                jobs = slurm_steps.partitions(pool, nodes)
                for job, hosts in jobs.items():
                    seconds, current = read_job(job, required=60 * (pool["minutes"] + pool["margin"]))
                    if not set(hosts) <= set(current):
                        raise ValueError(f"allocation {job} changed before launch")
                    pool["remaining_s"][job] = seconds
                    print("Launching", job, "remaining_s", seconds, "nodes", hosts, flush=True)
                jobs = list(jobs)
                provenance.update(jobid=jobs[0] if len(jobs) == 1 else None, jobids=jobs,
                                  placement=pool["placement"])
            write_json(run / "provenance.json", provenance)
        result = _run_attempts(spec, spec_path, run, nodes, jobid, nodelist, dry_run, port, timeout, pool)
        if dry_run:
            result["placeholder_hosts"] = placeholders
            result["preflight_argv"] = probe
        return result
    except (ValueError, OSError, RuntimeError) as error:
        if not dry_run and not (run / "execution.json").exists():
            from hbm_preflight import report_blocked

            write_json(run / "execution.json", {"controller_error": str(error)})
            report_blocked(run)
        raise


def wait_for_marker_mtime(path: Path, timeout: float) -> float | None:
    """Refresh the shared directory until the published marker is visible or time runs out."""
    return path.stat().st_mtime if wait_file(path, timeout) else None


def late_fault_request(directory, timeout=5.0):
    request = directory / "fault_request.json"
    return read_json(request) if wait_for_marker_mtime(request, timeout) is not None else None


def _run_attempts(spec, spec_path, run, nodes, jobid, nodelist, dry_run, port, timeout, pool=None):
    active, next_event, attempt_id = list(range(spec["world_size"])), 0, 0
    history = []
    restart_start = None
    atomic = spec["mode"] == ATOMIC
    lifecycle = {}
    while active:
        node_ids = sorted({r // 8 for r in active})
        attempt_dir = run / "attempts" / str(attempt_id)
        attempt = dict(attempt=attempt_id, directory=str(attempt_dir), physical_ranks=active,
                       nodes=[nodes[i] for i in node_ids], next_event=next_event, port=port,
                       endpoint=str(attempt_dir / "rendezvous.json"),
                       container_name=f"soft-e2e-{spec['config_id'][:24]}-{attempt_id}")
        attempt_path = attempt_dir / "attempt.json"
        payload = ["bash", str(Path(__file__).with_name("run_node.sh")), "node",
                   "--spec", str(spec_path), "--attempt", str(attempt_path)]
        if pool:
            commands = slurm_steps.commands(pool, attempt["nodes"], payload)
            launch = dict(sruns=commands, srun=next(iter(commands.values())) if len(commands) == 1 else None)
        else:
            command = ["srun", f"--jobid={jobid}", "--overlap", "--kill-on-bad-exit=1",
                       "-w", nodelist if attempt_id == 0 else ",".join(attempt["nodes"]), "-N", str(len(node_ids)),
                       "--ntasks-per-node=1", *payload]
            launch = dict(srun=command)
        if dry_run:
            # Do not create any paths merely to render the launch.
            return dict(**launch, image=spec["image"], environment=spec["env"],
                        nodes=nodes, attempt=attempt,
                        training_argv=train_argv(spec, spec_path.parent, run),
                        torchrun_argv=torch_command(spec, attempt, spec_path, attempt_path, 0, "python3"),
                        docker_argv=docker_command(spec, attempt, spec_path, attempt_path, 0),
                        output_dir=str(run), runtime="torch.distributed.run.main (static TCPStore)")
        endpoint = Path(attempt["endpoint"])
        write_json(attempt_path, attempt)
        write_json(attempt_dir / "commands.json", dict(**launch, environment=spec["env"],
                   docker=docker_command(spec, attempt, spec_path, attempt_path, 0),
                   torchrun=torch_command(spec, attempt, spec_path, attempt_path, 0, "python3")))
        if pool:
            cids = {node: attempt_dir / f"node-{i}.cid" for i, node in enumerate(attempt["nodes"])}
            with (attempt_dir / "controller.log").open("xb") as out:
                code = launch_steps(pool, commands, cids, out, timeout, run / "provenance.json", endpoint)
            write_json(attempt_dir / "exit.json", dict(srun_returncode=code))
            return finish(run, attempt_id, history, code)
        fault = None
        terminal_marker = attempt_dir / "terminal_commit.json"
        ready = attempt_dir / "ready.json"
        request = attempt_dir / "fault_request.json"
        pending_ckpt = spec["method"] == "ckpt_restart" and next_event < len(spec["faults"])
        terminal_seen = None
        visibility_wait = 0.0
        ready_seen = False
        start = time.monotonic()
        with (attempt_dir / "controller.log").open("w", encoding="utf-8") as out:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while True:
                    # Only the checkpoint supervisor and atomic lifecycle consume live markers.
                    # Never generate NFS traffic for idle intervals of a long SOFT chain.
                    need_ready = not ready_seen and (atomic or restart_start is not None)
                    if (need_ready or pending_ckpt or (atomic and terminal_seen is None)) and time.monotonic() - start >= 2:
                        refresh_directory(attempt_dir)
                    if need_ready and ready.is_file():
                        ready_seen = True
                        if atomic and attempt_id == 0:
                            lifecycle["init_s"] = time.monotonic() - start
                        if restart_start is not None:
                            now = time.monotonic()
                            history[-1]["recovery_wall_s"] = now - restart_start
                            history[-1]["launch_to_ready_s"] = now - start
                            history[-1]["loaded_iteration"] = read_json(ready)["iteration"]
                            if history[-1]["loaded_iteration"] != history[-1]["checkpoint_iteration"]:
                                raise ValueError("loaded iteration differs from the selected checkpoint")
                            restart_start = None
                    if atomic and terminal_seen is None and terminal_marker.exists():
                        terminal_seen = time.monotonic()
                    exit_code = process.poll()
                    exit_wall_s = time.time() if atomic and exit_code == 0 and terminal_seen is None else None
                    if pending_ckpt and request.is_file():
                        fault = read_json(request)
                    elif exit_code not in (None, 0) and spec["method"] == "ckpt_restart":
                        failed_at = time.monotonic()
                        fault = late_fault_request(attempt_dir)
                        visibility_wait = time.monotonic() - failed_at
                    if fault is not None:
                        if fault not in spec["faults"][next_event:]:
                            raise ValueError("fault request does not match pending trace")
                        if any(set(e["kill_ranks"]).intersection(active) for e in spec["faults"][next_event:fault["event_id"]]):
                            raise ValueError("fault request skipped an active target")
                        restart_start = time.monotonic() - visibility_wait
                        # Give the requested SIGKILL time to occur before cleaning up
                        # survivors; never convert the requested fault into our stop.
                        try:
                            process.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            pass
                        break
                    if exit_code is not None:
                        break
                    if time.monotonic() - start > timeout:
                        raise TimeoutError(f"attempt {attempt_id} exceeded {timeout}s")
                    time.sleep(0.1)
            finally:
                stop_process(process)
                verify_cleanup([attempt_dir / f"node-{i}.cid" for i in range(len(node_ids))],
                               endpoint, fault is not None or process.returncode == 0)
        finished_at = time.monotonic() if atomic else None
        write_json(attempt_dir / "exit.json", {"srun_returncode": process.returncode})
        if atomic:
            source = "supervisor monotonic marker receipt"
            if terminal_seen is not None:
                lifecycle["teardown_s"] = finished_at - terminal_seen
            elif fault is None and exit_wall_s is not None:
                terminal_mtime = wait_for_marker_mtime(terminal_marker, 2.0)
                if terminal_mtime is not None:
                    lifecycle["teardown_s"] = max(0.05, exit_wall_s - terminal_mtime)
                    source = ("init_s from supervisor monotonic marker receipt, teardown_s estimated from "
                              "supervisor exit wall clock minus terminal_commit.json mtime (0.05 s floor)")
            write_json(run / "lifecycle.json", dict(lifecycle, source=source))
        if fault is None:
            return finish(run, attempt_id, history, process.returncode)
        if atomic:
            from atomic_checkpoint import verify_snapshot
            receipt = verify_snapshot(spec, run)
            publish_marker(attempt_dir / "snapshot.json", receipt)
            saved = receipt["iteration"]
        else:
            tracker = run / "checkpoints" / "latest_checkpointed_iteration.txt"
            if not wait_file(tracker, timeout=5):
                raise RuntimeError("fault occurred without a completed checkpoint tracker")
            saved = int(tracker.read_text().strip())
        if not 0 < saved <= fault["iteration"]:
            raise RuntimeError("selected checkpoint is not a valid rollback point")
        history.append(dict(event_id=fault["event_id"], iteration=fault["iteration"],
                            restart_attempt=attempt_id + 1,
                            checkpoint_iteration=saved, failed_ranks=fault["kill_ranks"],
                            fault_visibility_wait_s=visibility_wait,
                            timing_source="supervisor monotonic; request receipt or observed exit pending NFS visibility"))
        active = surviving_ranks(spec, active, fault["kill_ranks"])
        history[-1]["active_ranks"] = active
        next_event = fault["event_id"] + 1
        attempt_id += 1
        write_json(run / "restart_state.json", dict(next_event=next_event, active_ranks=active, history=history))
    return finish(run, attempt_id - 1, history, process.returncode, exhausted=True)


class CleanupError(RuntimeError):
    """Never start another step while the previous one may still be alive."""


def launch_steps(pool, commands, cids, out, timeout, provenance, endpoint):
    """Never accept success until all node and TCPStore cleanup receipts are verified."""
    code = None
    try:
        code = slurm_steps.supervise(pool, commands, cids, out, timeout, provenance)
        return code
    finally:
        cause = sys.exc_info()[1]
        try:
            verify_cleanup(list(cids.values()), endpoint, code == 0)
        except CleanupError as exc:
            raise CleanupError(f"{cause or f'srun exit {code}'}; {exc}") from exc


def verify_cleanup(cids, endpoint, require_port):
    """Wait for all node-side receipts, including after a failed Slurm step."""
    paths = [p.with_suffix(".cleanup.json") for p in cids]
    if not wait_files(paths, timeout=15):
        raise CleanupError(f"missing node cleanup receipts: {[str(p) for p in paths if not p.is_file()]}")
    try:
        receipts = [read_json(p) for p in paths]
        if not all(r["exited"] for r in receipts):
            raise CleanupError(f"unconfirmed container exit: {paths}")
        if endpoint and (require_port or endpoint.exists() or receipts[0].get("port")):
            if not wait_file(endpoint, timeout=5):
                raise CleanupError(f"missing TCPStore audit receipt: {endpoint}")
            port = read_json(endpoint)["port"]
            if not receipts[0]["released"] or receipts[0]["port"] != port or not 0 < port <= 65535:
                raise CleanupError(f"unconfirmed TCPStore release: {endpoint}")
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise CleanupError(f"invalid cleanup evidence: {error}") from error


def port_listening(port):
    """On the Linux Docker host, check IPv4 and IPv6 LISTEN, ignoring TIME_WAIT."""
    for path in (Path("/proc/net/tcp"), Path("/proc/net/tcp6")):
        if path.name == "tcp6" and not path.exists():
            continue
        for line in path.read_text().splitlines()[1:]:
            fields = line.split()
            if fields[3] == "0A" and int(fields[1].split(":")[-1], 16) == port:
                return True
    return False


def run_owned_container(command, cid, endpoint=None):
    # Only this invocation's containers are eligible for stop, even if Docker
    # has removed the --cidfile or the shared account has other active jobs.
    label = f"soft.launch={uuid.uuid4().hex}"
    command[2:2] = ["--cidfile", str(cid), "--label", label]

    def containers():
        return subprocess.check_output(
            ["docker", "ps", "-aq", "--no-trunc", "--filter", f"label={label}"],
            text=True, timeout=10).split()

    def terminate(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    slurm_steps.record_step(cid)
    try:
        code = subprocess.call(command, stdin=subprocess.DEVNULL)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        receipt = dict(label=label, exited=False)
        try:
            owned = containers()
            if owned:
                subprocess.run(["docker", "stop", "-t", "10", *owned], capture_output=True, timeout=15)
            deadline = time.monotonic() + 5
            while owned and time.monotonic() < deadline:
                time.sleep(0.1)
                owned = containers()
            receipt["exited"] = not owned
            if owned:
                raise CleanupError(f"owned containers still present: {owned}")
            if endpoint and wait_file(endpoint, timeout=3):
                port = read_json(endpoint)["port"]
                receipt.update(port=port, released=not port_listening(port))
                if not receipt["released"]:
                    raise CleanupError(f"TCPStore port {port} still listening")
        finally:
            publish_marker(cid.with_suffix(".cleanup.json"), receipt)
    sys.exit(code)


def main() -> None:
    """Internal node/container phases; the login entry is eval.py run."""
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["node", "container"])
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--node-rank", type=int)
    args = parser.parse_args()
    if args.phase == "node":
        attempt = read_json(args.attempt)
        node_rank = attempt["nodes"].index(os.environ["SLURMD_NODENAME"])
        command = docker_argv(args.spec, args.attempt, node_rank)
        spec = read_json(args.spec)
        if cyclic_samples(spec) and spec["method"] == "soft":
            from hbm_preflight import host_processes

            write_json(Path(attempt["directory"]) / f"hbm-host-{node_rank}.json", host_processes())
        cid = Path(attempt["directory"]) / f"node-{node_rank}.cid"
        run_owned_container(command, cid, Path(attempt["endpoint"]) if node_rank == 0 else None)
    spec = read_json(args.spec)
    if spec.get("model_name") in DENSE_GPT:
        required = (Path(DENSE_GPT[spec["model_name"]]["cache"]) / "cache.json",)
    else:
        required = (Path(TOKENIZER), Path(DATA + ".bin"), Path(DATA + ".idx"))
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)
    import torch
    if torch.cuda.device_count() != 8:
        raise RuntimeError("expected exactly 8 visible DCUs per node")
    if (args.node_rank == 0 and "index_cache_policy" in spec and not spec.get("diagnostic")
            and "SOFT_EXCHANGE_TIMEOUT_S" not in spec["env"]):
        # Formal runs may bypass batch4_cluster.py. Check the shared worktree
        # once before the rank-zero torchrun agent opens the rendezvous.
        from dataset_helpers import ensure_helpers

        ensure_helpers()
    os.execv(sys.executable, torch_argv(args.spec, args.attempt, args.node_rank))


if __name__ == "__main__":
    main()
