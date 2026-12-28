"""Collect batch 4 on an existing idle Slurm allocation. No shell expansion."""
import argparse
import hashlib
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments/e2e_eval"), str(ROOT)]

import allocation_pool
import launcher
import preflight
from config import (ATOMIC, CHAIN_NO_FAULT, ENV, IMAGE, MODELS,
                    RECOVERY_PROBE_ENV, external_dir, generate, layout,
                    read_json, source_identity, write_json)

from scripts.chain_stages import CPU_ENV

RUNS = Path("/public/home/qianyj1/harry/lxh/e2e_runs")
SOFT_CHAIN_MIN_GB = 30


def new_output(path, dry, *, only=()):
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
        if free < SOFT_CHAIN_MIN_GB * 1_000_000_000:
            raise ValueError(f"less than {SOFT_CHAIN_MIN_GB} GB available")
    return root


CONSTRUCTION = ("serial-all", "parallel-all", "serial-used", "parallel-used", "topo-dump", "topo-reuse")
ABORT = ("control", "parallel-abort", "defer-abort", "parallel-defer-abort")
PHASE_A = ("groups", "c5", "s15", "b7")
COMPARISONS = {"baseline32": 4, "prod32": 4, "prod64": 8, "pin-resihp": 4, "pin-top1": 4}
CONTROL_CAL = {"cal8b": 2, "cal32b": 3, "calg6b7": 2, "calg13b": 2, "calg30b": 3}
CONTROL_SYNC = {"sync8b": 4, "sync32b": 8, "syncg6b7": 4, "syncg13b": 4, "syncg30b": 6}
CHAIN_PARTS = {**CONTROL_CAL, **CONTROL_SYNC, "cal14": 2, "sync14": 4, "node0-check": 2, "t3-14b": 1, "p3-cpu": 1, "p3-pp4": 32, "p3-pp8": 32,
               "t0-14b": 32, "t0-8b": 16, "t0-32b": 16, "reference-14b": 16, "loss116-14b": 16, "split64": 8}
NODE_COUNTS = dict(groups=8, c5=8, s15=4, b7=4, calibration=2, **COMPARISONS, **CHAIN_PARTS)


def parse_parts(value):
    if value == "all":
        return (*PHASE_A, "calibration")
    parts = tuple("pin-resihp" if name == "pinresihp" else name for name in value.split(","))
    if len(set(parts)) != len(parts) or not set(parts) <= NODE_COUNTS.keys():
        raise argparse.ArgumentTypeError("select distinct stages from " + ",".join(NODE_COUNTS))
    return parts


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
    if all(os.environ.get(name) == "" for name in CPU_ENV):
        # Set the loader search path *before exec*. Keep the image's DTK paths.
        root = Path("/opt/hyhal")
        paths = [str(p.parent) for p in sorted(root.rglob("librocm_smi64.so.2")) if p.is_file()]
        if paths:
            previous = os.environ.get("LD_LIBRARY_PATH")
            os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(paths + ([previous] if previous else []))
    if command[0] == "torchrun":
        argv = launcher.agent_command(sys.executable, os.environ["SOFT_STORE_ENDPOINT"],
                                      hosts[0], len(hosts), rank, command[1:])
        os.execv(sys.executable, argv)
    os.execv(sys.executable, [sys.executable, *command])


def check_groups(base, world):
    # Each worker already ran in isolation. Import torch once per scale for
    # the read-only checks after all its rank files have been closed.
    from megatron.core.nonuniform_parallel_layout import \
        NonuniformParallelLayout

    from multi.check_nodes import (probe_group_construction,
                                   probe_recovery_groups)

    target_layout = NonuniformParallelLayout.from_dict(read_json(base / "layout.json"))
    failed = []
    for mode in (*CONSTRUCTION, *ABORT):
        out = base / mode
        try:
            if mode in ABORT:
                result = probe_recovery_groups.check(out, mode, world)
            else:
                result = probe_group_construction.check(out, mode, world, target_layout, False)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            result = dict(status="failed", mode=mode, reason=str(exc))
            failed.append(mode)
        write_json(out / "result.json", result)
        print(mode, result["status"], flush=True)
    if failed:
        raise SystemExit(f"Failed checks: {failed}")


def validate_profiles(run, layout, nodes):
    # Reuse the full fitter checks on the login host without importing SciPy.
    from scripts.e1_fit import records

    context = read_json(run / "context.json")
    stages = read_json(layout)["replicas"][0]["stages"]
    if context["nodes"] != nodes or context.get("stages") != stages:
        raise ValueError(f"{run}: profile context does not match the requested layout")
    for rank in range(nodes * 8):
        path = run / f"profile_rank{rank}.jsonl"
        if not path.stat().st_size:
            raise ValueError(f"{path}: empty profile, expected iterations 3..9")
    for _ in records(run, context):
        pass


class Collection:
    def __init__(self, args):
        self.dry = args.dry_run
        self.resume_sync14 = getattr(args, "resume_sync14", None)
        self.overlap_control = getattr(args, "overlap_control", None)
        self.world_size = getattr(args, "world_size", 256)
        self.donor_report = getattr(args, "donor_report", False)
        self.index_cache_policy = "build" if getattr(args, "build_missing_index", False) else "require"
        self.root = new_output(args.output, self.dry, only=args.only)
        self.plan, self.failures = [], {}
        self.overlap = getattr(args, "overlap", "off")
        self.baseline_s = None
        self.chain = bool(CHAIN_PARTS.keys() & set(args.only))
        name = "cal14" if self.chain else "calibration"
        self.library = (getattr(args, "calibration_root", None) or self.root / name / "library").resolve()
        self.node0 = (getattr(args, "node0_verified", None) or self.root / "node0-check/verified.json").resolve()
        count = max(self.world_size // 8 if part in CHAIN_NO_FAULT else NODE_COUNTS[part]
                    for part in args.only)
        if not self.dry:
            for path in (ROOT, self.root):
                if not path.is_relative_to(Path("/public/home/qianyj1")):
                    raise ValueError(f"outside Docker shared mount: {path}")
            if not args.jobid:
                raise ValueError("provide --jobid or run inside your allocation")
        if self.dry or not getattr(args, "jobs", None):
            self.root.mkdir(parents=True, exist_ok=False)
        self.pool = getattr(args, "preview_pool", None)
        if self.dry:
            self.job = getattr(args, "jobid", None) or "1234"
            self.nodes = getattr(args, "preview_nodes", None) or [f"node{i}" for i in range(count)]
        elif getattr(args, "jobs", None):
            self.jobs = args.jobs
            self.minutes = args.estimate_minutes
            self.margin = args.margin_minutes
            self.t0_nodes = []
            if args.t0_source:
                if args.t0_source.is_file():
                    self.t0_nodes = read_json(args.t0_source)["nodes"]
                else:
                    print("No t0 host list available", args.t0_source, flush=True)
            self.nodelist = args.nodelist
            self.exclude_nodes = args.exclude_nodes
            self.select(self.root, count, split_smoke=getattr(args, "split_smoke", False))
        else:
            self.job, self.nodes, _ = preflight.select_idle(
                self.root, count, args.jobid, args.nodelist, **({"excluded": ()} if self.chain else {}))
            print("TRUE_IDLE", self.job, self.nodes, flush=True)
        if not self.dry:
            write_json(self.root / "source.json", dict(source=source_identity(), nodes=self.nodes))

    def select(self, directory, count, *, split_smoke=False):
        """Refresh eligibility between chains. Keep the same nodes whenever possible."""
        previous = getattr(self, "nodes", [])
        self.pool = allocation_pool.select_pool(directory, self.jobs, count, self.minutes, self.margin,
                                                preferred=previous or self.t0_nodes, split_smoke=split_smoke,
                                                nodelist=self.nodelist, exclude_nodes=self.exclude_nodes, fresh=True)
        self.nodes = self.pool["nodes"]
        self.job = self.pool["by_node"][self.nodes[0]]
        change = allocation_pool.placement(self.nodes, self.t0_nodes, previous)
        self.pool["placement"] = change
        if change["changed_from_t0"] or change["changed_from_previous"]:
            print("NODE SET CHANGED", change, flush=True)

    def step(self, count, log, *command, env=None, timeout=1200, cpus=None):
        hosts = ",".join(self.nodes[:count])
        name = f"soft-b4-{self.job}-{len(self.plan)}"
        variables = dict(ENV, BATCH4_HOSTS=hosts)
        if self.chain:
            name += f"-{os.getpid()}"
        endpoint = None
        if command[0] == "torchrun" or command[:2] == ("scripts/e1_grid.py", "worker"):
            endpoint = Path(str(log) + ".rdzv.json")
            variables["SOFT_STORE_ENDPOINT"] = str(endpoint)
        variables.update(env or {})
        docker = launcher.docker_command(dict(image=IMAGE, env=variables),
                                         dict(container_name=name), None, None, 0)
        payload = [f"--time={timeout // 60}", "python3", str(Path(__file__).resolve()), "node", str(log),
                   self.nodes[0] if endpoint else "-", *docker[:docker.index(IMAGE)], "-e", "SLURMD_NODENAME",
                   IMAGE, "python3", "scripts/batch4_cluster.py", "worker", *map(str, command)]
        if variables.get("ROCR_VISIBLE_DEVICES") == "":
            payload.insert(0, "--gres=none")
        if cpus:
            payload.insert(0, f"--cpus-per-task={cpus}")
        if self.pool:
            commands = launcher.slurm_steps.commands(self.pool, self.nodes[:count], payload)
            argv = next(iter(commands.values()))
        else:
            argv = ["srun", "--overlap", f"--jobid={self.job}", "-w", hosts, "-N", str(count),
                    "--ntasks-per-node=1", "--kill-on-bad-exit=1", *payload]
        if self.pool and len(commands) > 1:
            self.plan.append(dict(log=str(log), sruns=commands))
        else:
            self.plan.append(dict(log=str(log), argv=argv))
        if not self.dry:
            log.parent.mkdir(exist_ok=True, parents=True)
            with log.open("xb") as stream:
                if self.pool:
                    cids = {host: Path(f"{log}.{host}.cid") for host in self.nodes[:count]}
                    record = Path(str(log) + ".provenance.json")
                    code = launcher.launch_steps(self.pool, commands, cids, stream, timeout+60, record, endpoint)
                    self.plan[-1].update(read_json(record))
                    if code:
                        raise subprocess.CalledProcessError(code, argv)
                    return
                child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                         start_new_session=True)
                try:
                    code = child.wait(timeout=timeout+60)
                    if code:
                        raise subprocess.CalledProcessError(code, argv)
                finally:
                    launcher.stop_process(child)
                    launcher.verify_cleanup([Path(f"{log}.{host}.cid") for host in self.nodes[:count]],
                                            endpoint, child.returncode == 0)

    def calibration_repeat(self, path, run):
        nodes = 3 if "-3n-" in path.parent.name else 2 if "-2n-" in path.parent.name else 1
        base = run.parents[2]
        for attempt in (1, 2):
            trial = run if attempt == 1 else base / "retry" / path.parent.name / run.name
            self.step(nodes, trial / "train.log", "scripts/e1_grid.py", "worker", path, trial, "--iters", 10,
                      env={"SOFT_INDEX_CACHE_POLICY": self.index_cache_policy})
            if self.dry:
                return
            try:
                validate_profiles(trial, path, nodes)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                print(f"Calibration profile rejected on attempt {attempt}: {error}", file=sys.stderr, flush=True)
                write_json(trial / "rejected.json", dict(attempt=attempt, error=str(error)))
                if attempt == 2:
                    raise ValueError(f"invalid profiles after retry: {trial}") from error
                print("Retrying only", path.parent.name, run.name, flush=True)
                continue
            if attempt == 2:
                # Retain both sets of rank files. Never reuse a rendezvous marker.
                rejected = base / "rejected" / path.parent.name / run.name
                rejected.parent.mkdir(parents=True, exist_ok=True)
                run.rename(rejected)
                trial.rename(run)
            (run / "done").touch(exist_ok=False)
            return

    def calibration(self, part="calibration"):
        large = part == "cal14" or part in CONTROL_CAL
        model = part[3:] if part in CONTROL_CAL else "14b"
        grid_model = f"{model}-control" if part in CONTROL_CAL else model
        prefix = f"{NODE_COUNTS[part]}n-{model}"
        out = self.root / part
        grid = "scripts/e1_grid.py"
        self.step(1, out / "generate.log", grid, "generate", out / "grid",
                  "--hbm-gib", 30.6 if part in CONTROL_CAL else 36, "--reduced",
                  *(("--model", grid_model) if large else ()), env=CPU_ENV)
        names = ([f"fitting-{prefix}-{suffix}" for suffix in "ABCD"] + [f"holdout-{prefix}-E"] if large else
                 ["fitting-1n-A", "fitting-2n-B", "fitting-2n-C", "holdout-2n-D"])
        paths = [out / "grid" / name / "layout.json" for name in names]
        if not self.dry and list(map(Path, (out / "layouts.txt").read_text().splitlines())) != paths:
            raise ValueError("unexpected reduced calibration grid")
        for path in paths:
            for repeat in range(1, 2 if path.parent.name.startswith("holdout") else 3):
                run = out / "raw" / path.parent.name / f"r{repeat}"
                self.calibration_repeat(path, run)
        self.step(1, out / "fit.log", "scripts/e1_fit.py", "--root", out, env=CPU_ENV)
        probes = out / "probes"
        bw, pg = probes / "p2p_bw.json", probes / "pg_cost.log"
        hidden = MODELS[model]["hidden"]
        self.step(2, probes / "bw.log", "torchrun", "multi/check_nodes/probe_p2p_bw.py", "--output", bw,
                  *(("--hidden-size", hidden, "--mbytes", 2048 * hidden * 2 // 2**20) if large else ()))
        self.step(2, pg, "torchrun", "multi/check_nodes/probe_pg_cost.py")
        self.step(1, out / "timer.log", "scripts/check_timer_diff.py", "--root", out, "--p2p-bw-json", bw, env=CPU_ENV)
        self.step(1, out / "build.log", "scripts/build_calibration_library.py",
                  "--e1-fit-json", out / "e1_fit.json", "--timer-diff-json", out / "timer_diff.json",
                  "--p2p-bw-json", bw, "--pg-cost-log", pg, "--root", out / "library", env=CPU_ENV)

    def comparison(self, part, pin):
        from scripts.pinresihp_report import summarize

        if not self.dry and ("calibration" in self.failures or not any(self.library.glob("calibration_*.json"))):
            raise ValueError(f"no successful calibration available at {self.library}")
        world = 8 * COMPARISONS[part]
        directory = self.root / part / (pin or "auto")
        case = "no_fault" if part == "baseline32" else "single_gpu"
        manifest = generate(directory, world, 1, ATOMIC, models=("8b",), cases=(case,),
                            comparison_library=self.library, comparison_overlap=self.overlap,
                            pin_resihp=pin, index_cache_policy=self.index_cache_policy,
                            donor_report=self.donor_report and part == "prod32")
        path, = map(Path, read_json(manifest)["runs"])
        result = launcher.run_spec(path, self.job, ",".join(self.nodes[:world//8]), dry_run=self.dry)
        self.plan.append(dict(spec=str(path), result=result))
        if self.dry:
            return
        if result["status"] != "ok":
            raise ValueError(str(result))
        report = summarize(Path(result["run_dir"]), self.baseline_s)
        if case == "no_fault":
            self.baseline_s = report["step_s"]
        write_json(directory / "comparison.json", report)
        if self.donor_report and part == "prod32":
            from scripts.prod32_measurements import report as donor_report

            donors = donor_report(Path(result["run_dir"]))
            print("R_s", donors["R_s"], "donor_ranks", donors["donor_ranks"], flush=True)
            if not donors["observation_complete"]:
                raise ValueError("incomplete donor evidence, see measurements/donor_report.json")
        print("Comparison", directory / "comparison.json", "step_s", report["step_s"], flush=True)
        if "c5_comparison" in report:
            for name, values in report["c5_comparison"]["metrics"].items():
                print(name, values, flush=True)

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

    def verify_groups(self, world):
        base = self.root / "groups" / str(world)
        self.step(1, base / "checks.log", "scripts/batch4_cluster.py", "check-groups", base, world,
                  env=dict(PROBE_ABORT_LAYOUT="1", PROBE_TOPO_DIR=str(base / "topology")))

    def train(self, name, world, switch=None):
        from scripts.batch4_measurements import from_run

        case = "no_fault" if name.startswith("s15") else "single_gpu"
        directory = self.root / name
        flags = {key: os.environ.pop(key) for key in RECOVERY_PROBE_ENV if key in os.environ}
        try:
            if switch:
                os.environ[switch] = "1"
            manifest = generate(directory, world, 1, "smoke", models=("8b",), cases=(case,),
                                methods=("soft",), diagnostic=True, calibration_mode="build",
                                index_cache_policy=self.index_cache_policy,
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
        missing = [i for i in range(world) if not (run / f"measurements/nu_profile_rank{i}.jsonl").is_file()]
        if missing:
            raise ValueError(f"missing rank profiles: {missing}")

    def collect(self, name, function, *args):
        print(name, flush=True)
        try:
            function(*args)
        except (RuntimeError, ValueError, KeyError, OSError, subprocess.SubprocessError, StopIteration) as error:
            self.failures[name] = str(error) or type(error).__name__
            print(name, "failed", error, file=sys.stderr)
            if isinstance(error, launcher.CleanupError):
                raise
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


def archive(root, part):
    dest = root / f"{part}.tar.gz"
    with tarfile.open(dest, "x:gz", compresslevel=3) as bundle:
        paths = [root / "source.json", *(root / "preflight").rglob("*"), *(root / part).rglob("*")]
        for path in sorted(paths):
            relative = path.relative_to(root)
            if set(relative.parts).intersection(("data_cache", "snapshots")):
                continue
            if part in CHAIN_PARTS and ((path.suffix == ".log" and path.name != "pg_cost.log")
                                        or "attempts" in relative.parts):
                continue
            if path.is_file() and not path.is_symlink():
                bundle.add(path, arcname=str(relative), recursive=False)
    digest = hashlib.sha256()
    with dest.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    with dest.with_name(dest.name + ".sha256").open("x") as stream:
        stream.write(f"{digest.hexdigest()}  {dest.name}\n")
    print("Archive ready", dest, digest.hexdigest(), flush=True)


def main():
    if sys.argv[1:2] == ["worker"]:
        container_worker(sys.argv[2:])
    if sys.argv[1:2] == ["check-groups"]:
        return check_groups(Path(sys.argv[2]), int(sys.argv[3]))
    if sys.argv[1:2] == ["node"]:
        cid = Path(sys.argv[2] + "." + os.environ["SLURMD_NODENAME"] + ".cid")
        endpoint = Path(sys.argv[2] + ".rdzv.json") if os.environ["SLURMD_NODENAME"] == sys.argv[3] else None
        return launcher.run_owned_container(sys.argv[4:], cid, endpoint)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?")
    allocation_pool.add_options(parser)
    parser.add_argument("--t0-source", type=Path, help="source.json of the matching no-fault run")
    parser.add_argument("--nodelist")
    parser.add_argument("--only", type=parse_parts, default=PHASE_A,
                        help="ordered comma-separated stages, default groups,c5,s15,b7")
    parser.add_argument("--soft-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--world-size", type=int, choices=(64, 128, 256),
                        help="card count for t0 or reference-14b, required for 8B/32B t0")
    parser.add_argument("--donor-report", action="store_true", help="measure donor gradient waits for prod32")
    parser.add_argument("--calibration-root", type=Path, help="existing successful calibration/library for standalone runs")
    sync = parser.add_mutually_exclusive_group()
    sync.add_argument("--resume-sync14", type=Path, help="read-only previous run with control/r1 and narrow/r1")
    sync.add_argument("--overlap-control", type=Path,
                      help="probe overlap once per layout against a completed read-only sync14 off run")
    parser.add_argument("--node0-verified", type=Path, help="verified.json from an independent node0-check")
    parser.add_argument("--overlap", choices=("off", "ask"), default="off",
                        help="production and pins use off; S15 diagnostics still run both settings")
    parser.add_argument("--build-missing-index", action="store_true",
                        help="permit rank 0 to build a missing shared index after logging its path and key")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--checked-run", action="store_true")
    args = parser.parse_args()
    if set(args.only).intersection(("t0-8b", "t0-32b")) and args.world_size is None:
        parser.error("8B and 32B t0 require explicit --world-size 64, 128 or 256")
    if args.world_size is None:
        args.world_size = 256
    if "split64" in args.only and (args.only != ("split64",) or args.world_size != 64 or args.calibration_root):
        parser.error("run --only split64 --world-size 64 alone without a calibration library")
    scaled = len(args.only) == 1 and args.only[0] in (*CHAIN_NO_FAULT, "split64")
    control = set(args.only).intersection((*CONTROL_CAL, *CONTROL_SYNC))
    if control and (len(args.only) != 1 or (args.only[0] in CONTROL_SYNC) != bool(args.calibration_root)):
        parser.error("run one model calibration at a time, with --calibration-root only for sync")
    if scaled or control:
        args.jobs = allocation_pool.requested_jobs(args, dry=args.dry_run)
        args.jobid = args.jobs[0]
        if args.estimate_minutes is None:
            args.estimate_minutes = {
                "cal8b": 45, "cal32b": 65, "sync8b": 25, "sync32b": 35,
                "calg6b7": 45, "calg13b": 75, "calg30b": 65,
                "syncg6b7": 25, "syncg13b": 55, "syncg30b": 35,
                "t0-14b": 12, "t0-8b": 12, "t0-32b": 25, "loss116-14b": 30, "split64": 25,
            }.get(args.only[0], 30 if args.world_size == 64 else 45)
    elif args.jobids is not None or args.t0_source or args.exclude_nodes:
        parser.error("--jobids, --exclude-nodes and --t0-source require t0, reference-14b, split64 or model calibration")
    else:
        args.jobid = args.jobid or os.getenv("SLURM_JOB_ID")
    if args.world_size != 256 and not scaled:
        parser.error("--world-size selects one t0 or reference-14b run")
    if "loss116-14b" in args.only and args.world_size != 128:
        parser.error("loss116-14b requires --world-size 128")
    if "reference-14b" in args.only and args.world_size == 256:
        parser.error("reference-14b requires --world-size 64 or 128")
    for key, source in (("--resume-sync14", args.resume_sync14), ("--overlap-control", args.overlap_control)):
        if source and (args.only != ("sync14",) or not source.is_absolute()):
            parser.error(f"{key} requires --only sync14 and an absolute source directory")
    if CHAIN_PARTS.keys() & set(args.only):
        if not set(args.only) <= CHAIN_PARTS.keys() or args.output is None:
            parser.error("select only chain stages and specify a fresh output root")
        if args.calibration_root and "cal14" in args.only or args.node0_verified and "node0-check" in args.only:
            parser.error("use the new stage outputs or explicit prior inputs, not both")
        if not args.dry_run and source_identity()["dirty"]:
            parser.error("a clean checkout is required")
        if set(CHAIN_NO_FAULT).intersection(args.only) and (len(args.only) != 1 or args.calibration_root):
            parser.error("run t0 or reference-14b alone without a calibration library")
        if "sync14" in args.only and (args.only != ("sync14",) or not args.calibration_root):
            parser.error("run sync14 alone with --calibration-root pointing to the 14B E1 library")
        if "t3-14b" in args.only:
            earlier = args.only[:args.only.index("t3-14b")]
            if not args.calibration_root and "cal14" not in earlier:
                parser.error("T3 needs --calibration-root or a preceding cal14 stage")
            if not args.node0_verified and "node0-check" not in earlier:
                parser.error("T3 needs --node0-verified or a preceding node0-check")
    if args.donor_report and "prod32" not in args.only:
        parser.error("--donor-report requires prod32")
    comparisons = [name for name in args.only if name in COMPARISONS]
    if comparisons:
        if "calibration" in args.only:
            if args.calibration_root or args.only.index("calibration") > args.only.index(comparisons[0]):
                parser.error("run calibration before production and pins without --calibration-root")
        elif not args.calibration_root:
            parser.error("specify --calibration-root or run calibration first in --only")
        if args.overlap == "ask":
            args.overlap = input("Confirmed production overlap (off): ").strip()
        if args.overlap != "off":
            parser.error("production and holdouts require --overlap off")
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
            args.jobid = input("Existing allocation ID: ").strip()
        if not args.jobid.isdecimal():
            parser.error("expected numeric job ID")
    suite = Collection(args)
    if args.checked_run:
        print("Dry run", preview, flush=True)
        render = argparse.Namespace(**vars(args))
        render.dry_run, render.output, render.preview_nodes = True, preview, suite.nodes
        render.jobid, render.preview_pool = suite.job, suite.pool
        preview_suite = Collection(render)
        dataset_preflight(preview_suite, args.only)
        run_matrix(preview_suite, args.only)
        print("Starting steps", suite.root, flush=True)
    dataset_preflight(suite, args.only)
    run_matrix(suite, args.only)


def dataset_preflight(suite, parts):
    # Fail before any formal step. Each cold interpreter must see the same
    # image, masks and lack of device mounts as the subsequent CPU worker.
    e1 = ("e1_grid", "e1_fit", "check_timer_diff", "build_calibration_library")
    imports = {"samples14": ("samples14",), "cal14": e1, "calibration": e1, "sync14": ("sync14-check", "sync14-fit"),
               "t3-14b": ("t3-14b",), "p3-cpu": ("p3-cpu",), "node0-check": ("node0-check",)}
    imports.update(dict.fromkeys(CONTROL_CAL, e1))
    imports.update(dict.fromkeys(CONTROL_SYNC, imports["sync14"]))
    for part in parts:
        for entry in imports.get(part, ()):
            log = suite.root / "preflight" / f"import-{entry}.log"
            print("Checking CPU imports", entry, log, flush=True)
            suite.step(1, log, "scripts/cpu_import_smoke.py", entry, env=CPU_ENV, timeout=300)
    if {"c5", "b7", "s15", "calibration", "cal14", "sync14", "p3-pp4", "p3-pp8",
        "split64", *CONTROL_CAL, *CONTROL_SYNC, *CHAIN_NO_FAULT, *COMPARISONS}.intersection(parts):
        log = suite.root / "preflight" / "helpers.log"
        print("Checking dataset helpers in the training image", log, flush=True)
        suite.step(1, log, "experiments/e2e_eval/dataset_helpers.py")


def run_matrix(suite, parts):
    for part in parts:
        start = time.monotonic()
        first = len(suite.plan)
        run_part(suite, part)
        failed = {k: v for k, v in suite.failures.items() if k.split("/")[0] == part}
        report = dict(stage=part, dry_run=suite.dry, elapsed_s=time.monotonic() - start,
                      steps=suite.plan[first:], failures=failed)
        write_json(suite.root / part / "collection.json", report)
        if not suite.dry:
            print(part, "FAILED" if failed else "OK", round(report["elapsed_s"], 1), "s", flush=True)
            if failed and part in CHAIN_PARTS:
                from scripts.chain_stages import failure_excerpt

                failure_excerpt(suite.root / part)
            archive(suite.root, part)
            if failed and (part == "calibration" or part in CHAIN_PARTS):
                break
    if suite.failures:
        raise SystemExit(f"Failed: {list(suite.failures)}")


def run_part(suite, part):
    if part == "calibration":
        suite.collect("calibration", suite.calibration)
    elif part == "cal14" or part in CONTROL_CAL:
        suite.collect(part, suite.calibration, part)
    elif part == "split64":
        from scripts.split64 import collect

        suite.collect(part, collect, suite)
    elif part == "sync14" or part in CONTROL_SYNC:
        from scripts.sync14_probe import collect

        suite.collect(part, collect, suite, part[4:] if part in CONTROL_SYNC else "14b")
    elif part in CHAIN_PARTS:
        from scripts.chain_stages import collect

        suite.collect(part, collect, suite, part)
    elif part in COMPARISONS:
        pins = {"pin-resihp": ("equal", "optimal"), "pin-top1": ("top1",)}.get(part, (None,))
        for pin in pins:
            suite.collect(f"{part}/{pin or 'auto'}", suite.comparison, part, pin)
    elif part == "groups":
        for world in (32, 64):
            for mode in (*CONSTRUCTION, *ABORT):
                suite.collect(f"groups/{world}/{mode}", suite.groups, world, mode)
            suite.collect(f"groups/{world}/checks", suite.verify_groups, world)
    elif part == "b7":
        suite.collect("b7", suite.train, "b7", 32, "NU_B7_REPLAY_RANK13")
    elif part == "c5":
        for world in (32, 64):
            suite.collect(f"c5/{world}", suite.train, f"c5/{world}", world)
    elif part == "s15":
        suite.collect("s15/on", suite.train, "s15/on", 32)
        suite.collect("s15/off", suite.train, "s15/off", 32, "NU_DISABLE_GRAD_OVERLAP")


if __name__ == "__main__":
    main()
