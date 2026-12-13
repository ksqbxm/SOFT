"""Collect batch 4 on an existing idle Slurm allocation. No shell expansion."""
import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments/e2e_eval"), str(ROOT)]

import launcher
import preflight
from config import (ENV, IMAGE, MODELS, RECOVERY_PROBE_ENV, external_dir,
                    generate, layout, read_json, source_identity, write_json)

RUNS = Path("/public/home/qianyj1/harry/lxh/e2e_runs")


def new_output(path, dry):
    if path.is_symlink():
        raise FileExistsError(path)
    root = external_dir(path.resolve())
    if not dry or root.is_relative_to("/public/home/qianyj1"):
        if RUNS.resolve() not in root.parents:
            raise ValueError(f"choose a new directory under {RUNS}")
    for suffix in ("", ".tar.gz", ".tar.gz.sha256"):
        if os.path.lexists(root.with_name(root.name + suffix)):
            raise FileExistsError(f"existing output or archive: {root}{suffix}")
    if not dry:
        free = shutil.disk_usage(RUNS).free
        print(f"{RUNS} free: {free / 1e9:.1f} GB", flush=True)
        if free < 200_000_000_000:
            raise ValueError("less than 200 GB available")
    return root


CONSTRUCTION = ("serial-all", "parallel-all", "serial-used", "parallel-used", "topo-dump", "topo-reuse")
ABORT = ("control", "parallel-abort", "defer-abort", "parallel-defer-abort")
PARTS = ("calibration", "groups", "b7", "c5", "s15")


def target(world):
    """T1 target for construction only. Rank 13 is absent."""
    obj = layout(MODELS["8b"], world)
    for replica in obj["replicas"]:
        for i, stage in enumerate(replica["stages"]):
            stage["layers"] = [9*i, 9*(i+1)]
    obj["replicas"][0]["stages"] = [
        dict(layers=[lo, hi], ranks=ranks, tp_size=len(ranks))
        for lo, hi, ranks in ((0, 20, list(range(8))), (20, 30, list(range(8, 12))),
                              (30, 34, [12, 14]), (34, 36, [15]))
    ]
    return obj


def container_worker(command):
    hosts = os.environ["BATCH4_HOSTS"].split(",")
    rank = hosts.index(os.environ["SLURMD_NODENAME"])
    os.environ.update(SLURM_PROCID=str(rank), MASTER_ADDR=hosts[0], LAUNCH_BACKEND="torchrun")
    if command[0] == "torchrun":
        command = ["-m", "torch.distributed.run", "--max-restarts", "0",
                   "--nnodes", str(len(hosts)), "--nproc-per-node", "8", "--node-rank", str(rank),
                   "--master-addr", hosts[0], "--master-port", os.environ["MASTER_PORT"], *command[1:]]
    os.execv(sys.executable, [sys.executable, *command])


class Collection:
    def __init__(self, args):
        self.dry = args.dry_run
        self.root = new_output(args.output, self.dry)
        self.plan, self.failures = [], {}
        count = 2 if args.only == "calibration" else 4 if args.only in ("b7", "s15") else 8
        if not self.dry:
            for path in (ROOT, self.root):
                if not path.is_relative_to(Path("/public/home/qianyj1")):
                    raise ValueError(f"outside Docker shared mount: {path}")
            if not args.jobid:
                raise ValueError("provide --jobid or run inside your allocation")
        self.root.mkdir(parents=True, exist_ok=False)
        if self.dry:
            self.job = getattr(args, "jobid", None) or "1234"
            self.nodes = getattr(args, "preview_nodes", None) or [f"node{i}" for i in range(count)]
        else:
            self.job, self.nodes, _ = preflight.select_idle(
                self.root, count, args.jobid, args.nodelist)
            print("TRUE_IDLE", self.job, self.nodes, flush=True)
            write_json(self.root / "source.json", dict(source=source_identity(), nodes=self.nodes))

    def step(self, count, log, *command, env=None, timeout=1200):
        hosts = ",".join(self.nodes[:count])
        name = f"soft-b4-{self.job}-{len(self.plan)}"
        variables = dict(ENV, BATCH4_HOSTS=hosts, MASTER_PORT="29639")
        variables.update(env or {})
        docker = launcher.docker_command(dict(image=IMAGE, env=variables),
                                         dict(container_name=name), None, None, 0)
        argv = ["srun", "--overlap", f"--jobid={self.job}", "-w", hosts, "-N", str(count),
                "--ntasks-per-node=1", "--kill-on-bad-exit=1", f"--time={timeout // 60}",
                "python3", str(Path(__file__).resolve()), "node", str(log),
                *docker[:docker.index(IMAGE)], "-e", "SLURMD_NODENAME", IMAGE, "python3",
                "scripts/batch4_cluster.py", "worker", *map(str, command)]
        self.plan.append(dict(log=str(log), argv=argv))
        if not self.dry:
            log.parent.mkdir(exist_ok=True, parents=True)
            with log.open("xb") as stream:
                child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                         start_new_session=True)
                try:
                    code = child.wait(timeout=timeout+60)
                    if code:
                        raise subprocess.CalledProcessError(code, argv)
                finally:
                    launcher.stop_process(child)

    def calibration(self):
        out = self.root / "calibration"
        grid = "scripts/e1_grid.py"
        self.step(1, out / "generate.log", grid, "generate", out / "grid", "--hbm-gib", 36)
        if self.dry:
            paths = [out / "grid" / f"example-{n}n-000/layout.json" for n in (1, 2)]
        else:
            paths = map(Path, (out / "layouts.txt").read_text().splitlines())
        for path in paths:
            for repeat in range(1, 4):
                run = out / "raw" / path.parent.name / f"r{repeat}"
                self.step(2 if "-2n-" in path.parent.name else 1, run / "train.log",
                          grid, "worker", path, run, "--iters", 10)
                if not self.dry:
                    (run / "done").touch()
        self.step(1, out / "fit.log", "scripts/e1_fit.py", "--root", out)
        probes = out / "probes"
        bw, pg = probes / "p2p_bw.json", probes / "pg_cost.log"
        self.step(2, probes / "bw.log", "torchrun", "multi/check_nodes/probe_p2p_bw.py", "--output", bw)
        self.step(2, pg, "torchrun", "multi/check_nodes/probe_pg_cost.py")
        self.step(1, out / "timer.log", "scripts/check_timer_diff.py", "--root", out, "--p2p-bw-json", bw)
        self.step(1, out / "build.log", "scripts/build_calibration_library.py",
                  "--e1-fit-json", out / "e1_fit.json", "--timer-diff-json", out / "timer_diff.json",
                  "--p2p-bw-json", bw, "--pg-cost-log", pg, "--root", out / "library")

    def groups(self, world, mode):
        base = self.root / "groups" / str(world)
        out = base / mode
        config = base / "layout.json"
        if not config.exists():
            write_json(config, target(world))
        if mode in ABORT:
            script = "multi/check_nodes/probe_recovery_groups.py"
            env = dict(PROBE_ABORT_LAYOUT="1")
        else:
            script = "multi/check_nodes/probe_group_construction.py"
            env = dict(PROBE_TARGET_LAYOUT=str(config), PROBE_SEQUENCE_PARALLEL="0",
                       PROBE_TOPO_DIR=str(base / "topology"))
        worker = [script, out, "--mode", mode]
        self.step(world // 8, out / "worker.log", "torchrun", *worker, env=env, timeout=600)
        self.step(1, out / "check.log", *worker, "--check", world, env=env)
        if not self.dry:
            lines = (out / "check.log").read_text().splitlines()
            result = next(json.loads(line) for line in reversed(lines) if line.startswith("{"))
            write_json(out / "result.json", result)

    def train(self, name, world, switch=None, method="soft"):
        from scripts.batch4_measurements import from_run

        case = "no_fault" if name.startswith("s15") else "single_gpu"
        directory = self.root / name
        flags = {key: os.environ.pop(key) for key in RECOVERY_PROBE_ENV if key in os.environ}
        try:
            if switch:
                os.environ[switch] = "1"
            manifest = generate(directory, world, 1, "smoke", models=("8b",), cases=(case,),
                                methods=(method,), diagnostic=True, calibration_mode="build",
                                s15_overlap=name.split("/")[-1] if case == "no_fault" else None)
        finally:
            if switch:
                os.environ.pop(switch, None)
            os.environ.update(flags)
        path = Path(read_json(manifest)["runs"][0])
        nodes = ",".join(self.nodes[:world//8])
        result = launcher.run_spec(path, self.job, nodes, dry_run=self.dry)
        self.plan.append(dict(spec=str(path), result=result))
        if self.dry:
            return
        run = Path(read_json(path)["output_dir"])
        if result["status"] != "ok":
            raise ValueError(str(result))
        if case == "single_gpu":
            reports = from_run(run)
            write_json(run / "measurements/c5_b7.json", reports)
            for report in reports:
                if not report["plan_verified"]:
                    raise ValueError("missing preconnection evidence")
                if name == "b7":
                    phases = {"model", "ddp1", "optimizer", "ddp1_cleared", "ddp2", "first_ordinary_step"}
                    for rank in set(range(16)) - {13}:
                        if phases.difference(report["memory"].get(rank, {})):
                            raise ValueError(f"incomplete B7 memory evidence on rank {rank}")
        if case == "no_fault":
            verify_rank_timers(run, world)
        if method == "ckpt_restart":
            return
        missing = [i for i in range(world) if not (run / f"measurements/nu_profile_rank{i}.jsonl").is_file()]
        if missing:
            raise ValueError(f"missing rank profiles: {missing}")

    def collect(self, name, function, *args):
        print(name, flush=True)
        try:
            function(*args)
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError, StopIteration) as error:
            self.failures[name] = str(error) or type(error).__name__
            print(name, "failed", error, file=sys.stderr)
        finally:
            write_json(self.root / "collection.json", dict(
                dry_run=self.dry, steps=self.plan, failures=self.failures))


def verify_rank_timers(run, world):
    log = run / f"attempts/0/ranks/rank-{world-1}.log"
    text = log.read_text(encoding="utf-8", errors="replace")
    blocks = re.findall(r"backward-compute:\s*\n((?:[ \t]+rank\s+\d+: [0-9.]+\s*\n)+)", text)
    if not any({int(i) for i in re.findall(r"rank\s+(\d+):", block)} == set(range(world))
               for block in blocks):
        raise ValueError(f"missing per-rank backward-compute timers: {log}")


def archive(root):
    dest = root.with_name(root.name + ".tar.gz")
    with tarfile.open(dest, "x:gz", compresslevel=3) as bundle:
        for path in sorted(root.rglob("*")):
            relative = path.relative_to(root)
            if set(relative.parts).intersection(("data_cache", "snapshots")):
                continue
            if path.is_file() and not path.is_symlink():
                bundle.add(path, arcname=str(relative), recursive=False)
    digest = hashlib.sha256()
    with dest.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    with dest.with_name(dest.name + ".sha256").open("x") as stream:
        stream.write(f"{digest.hexdigest()}  {dest.name}\n")
    print(dest, digest.hexdigest())


def main():
    if sys.argv[1:2] == ["worker"]:
        container_worker(sys.argv[2:])
    if sys.argv[1:2] == ["node"]:
        cid = Path(sys.argv[2] + "." + os.environ["SLURMD_NODENAME"] + ".cid")
        return launcher.run_owned_container(sys.argv[3:], cid)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--jobid", default=os.getenv("SLURM_JOB_ID"))
    parser.add_argument("--nodelist")
    parser.add_argument("--only", choices=("all", *PARTS), default="all")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--checked-run", action="store_true")
    args = parser.parse_args()
    if args.output is None:
        suffix = "_preview" if args.dry_run else ""
        args.output = RUNS / f"soft_b4_{date.today():%Y%m%d}{suffix}"
    if not args.dry_run:
        def stop(_signal, _frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, stop)
        print("controller PID", os.getpid(), "output", args.output, flush=True)
    if args.checked_run:
        preview = args.output.with_name(args.output.name + "_preview")
        new_output(preview, True)
        if not args.jobid:
            subprocess.run(["squeue", "-u", "qianyj1", "-t", "RUNNING"], check=True)
            args.jobid = input("Existing allocation ID: ").strip()
        if not args.jobid.isdecimal():
            parser.error("expected numeric job ID")
    suite = Collection(args)
    if args.checked_run:
        print("Dry run", preview, flush=True)
        render = argparse.Namespace(**vars(args))
        render.dry_run, render.output, render.preview_nodes = True, preview, suite.nodes
        run_matrix(Collection(render), args.only)
        print("Starting steps", suite.root, flush=True)
    run_matrix(suite, args.only)


def run_matrix(suite, only):
    tasks = PARTS if only == "all" else (only,)
    if "calibration" in tasks:
        suite.collect("calibration", suite.calibration)
    if "groups" in tasks:
        for world in (32, 64):
            for mode in (*CONSTRUCTION, *ABORT):
                suite.collect(f"groups/{world}/{mode}", suite.groups, world, mode)
    if "b7" in tasks:
        suite.collect("b7", suite.train, "b7", 32, "NU_B7_REPLAY_RANK13")
    if "c5" in tasks:
        for world in (32, 64):
            suite.collect(f"c5/{world}", suite.train, f"c5/{world}", world)
    if "s15" in tasks:
        suite.collect("s15/on", suite.train, "s15/on", 32)
        suite.collect("s15/off", suite.train, "s15/off", 32, "NU_DISABLE_GRAD_OVERLAP")
        for overlap in ("off", "on"):
            name = f"s15/ckpt/{overlap}"
            suite.collect(name, suite.train, name, 32, None, "ckpt_restart")
    if not suite.dry:
        archive(suite.root)
    if suite.failures:
        raise SystemExit(f"Failed: {list(suite.failures)}")


if __name__ == "__main__":
    main()
