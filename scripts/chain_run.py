"""Existing-allocation controller for calibrated SOFT chains and validation runs."""
import argparse
import shutil
import signal
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.e2e_eval.config import (CONTROL_PATH, chain_model, chain_spec,
                                         contract, digest, read_json,
                                         source_identity, write_json)
from experiments.e2e_eval.dp_exposure import validate_dp_sync
from experiments.e2e_eval.faults.gen_sequences import (BURST_NAMES, BURSTS, V2,
                                                       burst_trace,
                                                       read_sequence)
from experiments.e2e_eval.shared_samples import CACHE, sha
from experiments.e2e_eval.store_launch import check_exchange
from scripts import batch4_cluster as batch
from scripts import cross_job_gpu
from scripts.chain_stages import CPU_ENV, failure_excerpt
from scripts.t3_fast import SCALE, WORLD_MTTI, WORLD_PATHS, load_path

RUNS = batch.RUNS
# Archived 14B DP2 and the matching 64/128-GPU t0 runs from the burst study.
BURST_SOURCE = "e917c83acdf42ed090cbbab8ca8e575d825fc41c"
W64_DP = (
    "5358fc663b423f0dee5a85ab2128abdc1b8bc2c0",
    "f0bc7faeb1dfc94ddfbd4367c99b8c1778cb66622e0a705aa8ea11225779325e",
)
PROBE = RUNS / "soft_chain_20261214_p1/node0-check/verified.json"
GPU_EVIDENCE = ["gpu/summary.json", "gpu/nccl.log.provenance.json", "gpu/nccl.log.rdzv.json", "gpu/failure_excerpt.json"]
EVIDENCE = ["run/" + name for name in (
    "table.json", "layout.json", "rank_mapping.json", "chain_summary.json", "measurements", "evidence.json", "spec.json", "provenance.json",
    "shared_samples.json", "execution.json", "failure_excerpt.json", "attempts/0/rendezvous.json")]


def timed_path(paths: Path, library: Path) -> dict:
    """Reuse the admitted A-11/600 decisions for the four frozen wall-clock events."""
    source = load_path(paths, "A-11", 600, library)
    file = V2 / "A-11-short.json"
    short = read_sequence(file)
    events = source["events"][:4]
    for raw, row in zip(short["events"], events, strict=True):
        if any(row[k] != v for k, v in raw.items()):
            raise ValueError("T5 trace is not the approved A-11 prefix")
    return dict(source, sequence_id=short["sequence_id"], sequence_sha256=sha(file),
                source_table_sha256=digest(source), interval_s=600, events=events)


def manifest(root, table, library):
    """Render immutable inputs separately from the fresh measurements directory."""
    run = (root / "run").resolve()
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / "table.json", table)
    spec = chain_spec(run, table, library or (root / "unused"))
    path = root / "config/spec.json"
    write_json(path, spec)
    write_json(path.with_name("layout.json"), table["initial_layout"])
    write_json(path.with_name("rank_mapping.json"), spec["contract"]["rank_mapping"])
    write_json(path.with_name("faults.json"), dict(inject_faults=True, faults=[
        dict(iteration=e["iteration"], kill_ranks=e["kill_ranks"]) for e in spec["faults"]]))
    return path


def package(base, names):
    """Publish bounded evidence only. Keep full training logs on the server."""
    target = base.with_name(base.name + ".tar.gz")
    with tarfile.open(target, "x:gz") as archive:
        for name in names:
            if (base / name).exists():
                archive.add(base / name, arcname=f"{base.name}/{name}")
    checksum = sha(target)
    with Path(str(target) + ".sha256").open("x", encoding="ascii") as stream:
        stream.write(f"{checksum}  {target.name}\n")
    print("PACKAGE", target, checksum, flush=True)


def verify_smoke_exchange(run: Path) -> None:
    """Require a complete two-node network handshake before accepting the GPU smoke."""
    info = read_json(run / "attempts/0/rendezvous.json")
    check_exchange(info, 2, 10)
    print("ENDPOINT OK", info["received_s"], "all_ack_s", info["all_ack_s"], flush=True)


def measure(suite, label, table, library, *, defer_package=False):
    """Exercise the same launcher as t0. Stop at the first failed chain."""
    from chain_report import aggregate, verify
    from launcher import run_spec

    root = suite.root / label
    run = root / "run"
    path = manifest(root, table, library)
    nodes = read_json(path)["world_size"] // 8
    hosts = ",".join(suite.nodes[:nodes])
    pool = getattr(suite, "pool", None)
    plan = run_spec(path, suite.job, hosts, dry_run=True, pool=pool)
    write_json(root / "preview.json", plan)
    if suite.dry:
        print("PREVIEW", root / "preview.json")
        return
    cross_job = label == "smoke" and pool and len(set(pool["by_node"].values())) == 2
    if cross_job:
        try:
            cross_job_gpu.probe(suite, root / "gpu")
        except Exception:
            failure_excerpt(root / "gpu")
            package(root, GPU_EVIDENCE)
            raise
    error = None
    try:
        timeout = 16200 if table.get("model") == "32b" and nodes == 32 else 10800
        result = run_spec(path, suite.job, hosts, timeout=timeout, pool=pool)
        if result["status"] != "exited":
            error = str(result)
        elif label == "smoke":
            verify_smoke_exchange(run)
    except (OSError, RuntimeError, ValueError) as exc:
        error = repr(exc)
    try:
        report = aggregate(run, table, error)
        if report["status"] != "ok":
            raise RuntimeError(f"{label}: {report.get('failure_reason')}")
        verify(run)
        print("VERIFIED", label, run / "chain_summary.json", flush=True)
    except Exception:
        failure_excerpt(run)
        raise
    finally:
        if not defer_package:
            package(root, EVIDENCE + GPU_EVIDENCE if cross_job else EVIDENCE)
    if cross_job:
        print("Verified cross-job smoke", flush=True)


def fast_paths(suite, library, smoke, *, scale=False, burst=False, dp_sync=None, world_size=256, model="14b",
               memory_feasible=False, burst_case=None):
    """Use isolated CPU workers, one per decision path."""
    out = suite.root / "report"
    suite.step(1, suite.root / "imports.log", "scripts/cpu_import_smoke.py", "chain", env=CPU_ENV, timeout=300)
    extra = ("--node0-verified", PROBE) + (("--smoke",) if smoke else ("--library", library, "--dp-sync", dp_sync))
    if burst_case is not None:
        extra += ("--burst-case", burst_case)
    elif burst:
        extra += ("--burst",)
    if memory_feasible:
        extra += ("--memory-feasible",)
    if scale:
        extra += ("--scale",)
    if not (smoke or scale):
        extra += ("--world-size", str(world_size))
    if model != "14b":
        extra += ("--model", model)
    expected_paths, expected_events = ((1, 1) if burst or burst_case else (1, world_size // 8) if model != "14b" else (3, 3) if scale else (1, 2) if smoke else
                                       (len(WORLD_PATHS[world_size]), {64: 13, 128: 25, 256: 114}[world_size]))
    suite.step(1, suite.root / "t3.log", "scripts/t3_fast.py", "--output", out, *extra,
               cpus=None if smoke else expected_paths, env=CPU_ENV, timeout=3600)
    write_json(suite.root / "steps.json", suite.plan)
    if not suite.dry:
        summary = read_json(out / "summary.json")
        if (not summary["gate_ok"] or summary["event_count"] != expected_events
                or summary["path_count"] != expected_paths):
            raise ValueError(f"incomplete or blocked paths: {out}")
        if not smoke and not scale:
            names = WORLD_PATHS[world_size] if model == "14b" else (CONTROL_PATH[world_size],)
            if burst or burst_case:
                names = (burst_case or BURSTS[world_size],)
            for name in names:
                load_path(out, name, WORLD_MTTI[world_size], library, burst_case=burst_case)
            package(suite.root, ["report", "source.json", "inputs.json", "steps.json"])
            print("T3", out, "seconds", summary.get("elapsed_s"), flush=True)
    return out


def chain_jobs(paths, library, only=None, world_size=256, group=None):
    """Load one measured scale, optionally selecting a 256-card group or one stream."""
    names = WORLD_PATHS[world_size]
    if group is not None:
        names = {1: ("A-11", "B-11"), 2: ("A-22", "A-33")}[group]
    if only:
        if only not in names:
            raise ValueError("wrong stream for this scale")
        names = (only,)
    return {name: load_path(paths, name, WORLD_MTTI[world_size], library) for name in names}


def compatible_burst_t0(path, record):
    """Only the original model- and world-matched burst runs can supply DP2/DP4."""
    model = record.get("model", "14b")
    if (record["commit"] != BURST_SOURCE or model not in ("8b", "14b", "32b")
            or record.get("dp") not in (2, 4) or path.parent.name != "t0-" + model):
        return False
    world = 32 * record["dp"]
    expected = contract(dict(model=chain_model(model, world), model_name=model, world_size=world, gbs=4*world,
                             seed=1234, mode="t0-" + model, case_id="no_fault", recompute=True,
                             faults=[], initial_layer_ranges=None))
    report_path = path.with_name("t0.json")
    checks = path.with_name("SHA256SUMS").read_text().splitlines()
    report = read_json(report_path)
    return (f"{sha(report_path)}  t0.json" in checks and report["status"] == "ok"
            and report["model"] == model and report["world_size"] == world and report["steps"] == 20
            and report["dp_sync"] == record and record["execution_contract_digest"] == digest(expected))


def checked_dp(path: Path):
    record = read_json(path)
    if "model" in record:
        validate_dp_sync(record, model=record["model"])
    else:
        validate_dp_sync(record)
    if path.name != "dp_sync.json":
        raise ValueError("expected t0 dp_sync.json")
    receipt = (path.parent / "SHA256SUMS").read_text().splitlines()
    checksum = sha(path)
    if f"{checksum}  {path.name}" not in receipt:
        raise ValueError("DP evidence does not match t0 checksums")
    if ((record["commit"] != source_identity()["commit"] and (record["commit"], checksum) != W64_DP
         and not compatible_burst_t0(path, record))
            or record["cache_sha256"] != sha(CACHE / "cache.json")):
        raise ValueError("wrong t0 commit or shared samples")
    return record


def completed(previous, label, table, library):
    """Trust a prior result only after recomputing its report and checking the sealed package."""
    from chain_report import verify

    root = previous / label
    run = root / "run"
    archive = previous / (label + ".tar.gz")
    if not root.exists():
        return None
    try:
        if (run.resolve() != run or archive.resolve() != archive
                or read_json(run / "spec.json") != chain_spec(run, table, library)
                or read_json(run / "measurements/decision_table.json") != table
                or read_json(run / "table.json") != table
                or read_json(run / "provenance.json")["source"]["commit"] != source_identity()["commit"]
                or read_json(run / "shared_samples.json")["cache_sha256"] != sha(CACHE / "cache.json")
                or verify(run)["status"] != "ok"):
            raise ValueError("incomplete or incompatible chain")
        checksum = sha(archive)
        if Path(str(archive) + ".sha256").read_text().split() != [checksum, archive.name]:
            raise ValueError("bad archive checksum")
        with tarfile.open(archive) as bundle:
            for file in ("chain_summary.json", "spec.json", "measurements/decision_table.json"):
                if bundle.extractfile(f"{label}/run/{file}").read() != (run / file).read_bytes():
                    raise ValueError("archived evidence differs")
        return dict(archive=str(archive), sha256=checksum)
    except (OSError, EOFError, KeyError, TypeError, ValueError, tarfile.TarError) as exc:
        print("RESTART", root, str(exc), flush=True)
        return None


def main():
    """Take only a new output basename and an explicitly identified allocation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("t3", "smoke", "main", "t4", "t5"))
    parser.add_argument("--output", required=True, help="new directory name directly below e2e_runs")
    parser.add_argument("--library", type=Path, help="matching fitted DP2 library")
    parser.add_argument("--paths", type=Path, help="new T3 report directory")
    parser.add_argument("--smoke", type=Path, help="successful two-node smoke output")
    parser.add_argument("--world-size", type=int, choices=WORLD_PATHS, default=256)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--burst", action="store_true", help="one synchronized physical loss at step 21")
    selection.add_argument("--burst-case", choices=BURST_NAMES, help="one paper-burst-v3 loss at step 21")
    selection.add_argument("--only", choices=sum(WORLD_PATHS.values(), ()))
    selection.add_argument("--group", type=int, choices=(1, 2), help="256-card group 1 (A-11/B-11) or 2 (A-22/A-33)")
    parser.add_argument("--model", choices=("8b", "14b", "32b"), default="14b")
    parser.add_argument("--memory-feasible", action="store_true", help="allow 32B A-11 T3 to retry low-headroom decisions")
    parser.add_argument("--dp-sync", type=Path, help="measured DP evidence from matching t0")
    parser.add_argument("--resume-from", type=Path, action="append", default=[], help="previous main output root")
    batch.allocation_pool.add_options(parser)
    parser.add_argument("--split-smoke", action="store_true", help="force one node from each of two jobs")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.burst_case:
        try:
            burst_trace(args.world_size, args.model, args.burst_case)
        except ValueError as exc:
            parser.error(str(exc))
    burst = args.burst or bool(args.burst_case)
    if args.memory_feasible and (args.phase != "t3" or args.model != "32b" or burst):
        parser.error("--memory-feasible is only for 32B A-11 t3")
    if burst and args.phase not in ("t3", "main"):
        parser.error("--burst and --burst-case are only for t3 and main")
    if not burst and args.model != "14b" and (args.phase not in ("t3", "main")
                                or (args.phase == "main" and args.only != CONTROL_PATH[args.world_size])):
        parser.error(f"model controls require T3 or main --only {CONTROL_PATH[args.world_size]}")
    if args.world_size != 256 and args.phase not in ("t3", "main"):
        parser.error("--world-size is only for t3 and main")
    if args.group and (args.phase != "main" or args.world_size != 256):
        parser.error("--group is only for 256-card main")
    if not args.output.startswith("soft_chain_") or args.output != Path(args.output).name:
        parser.error("choose a fresh soft_chain_ directory name")
    if args.phase == "t3" and args.library is None and args.model == "14b":
        args.library = Path(input("Absolute path of fitted sync14/library: ").strip())
    supplement = args.phase in ("t4", "t5")
    if args.phase != "main" and (args.resume_from or args.only):
        parser.error("--only and --resume-from apply only to main")
    for previous in args.resume_from:
        if (not previous.is_absolute() or previous.resolve() != previous or not previous.is_dir()
                or previous.parent != RUNS or not previous.name.startswith("soft_chain_")):
            parser.error("--resume-from must name an existing soft_chain_ run under e2e_runs")
    if (args.phase == "t3") != bool(args.dp_sync):
        parser.error("provide --dp-sync only for T3")
    if supplement and (not args.paths or args.only or args.library):
        parser.error("T4/T5 require --paths from the main T3 run and use its library")
    if args.phase == "main" or supplement:
        if not args.paths:
            parser.error("supply the new T3 --paths")
        inputs = read_json(args.paths.parent / "inputs.json")
        if inputs.get("burst", False) != args.burst or inputs.get("burst_case") != args.burst_case:
            parser.error("T3 and measurement must use the same burst settings")
        if inputs.get("model", "14b") != args.model:
            parser.error("T3 model does not match --model")
        args.library = Path(inputs["library"])
        args.dp_sync = Path(inputs["dp_sync"])
        summary = read_json(args.paths / "summary.json")
        if (not summary["gate_ok"] or digest(checked_dp(args.dp_sync)) != summary["dp_sync_digest"]
                or read_json(args.paths.parent / "source.json")["source"]["commit"] != source_identity()["commit"]):
            raise ValueError("blocked T3 or mismatched t0/commit")
    elif args.phase == "t3":
        if not args.dp_sync.is_absolute():
            parser.error("use an absolute t0 DP evidence path")
        validate_dp_sync(checked_dp(args.dp_sync), args.world_size, model=args.model)
    if args.phase != "smoke" and (not args.library or not args.library.is_absolute() or not args.library.is_dir()):
        parser.error("--library needs an absolute fitted DP2 library directory")
    if args.phase == "main":
        if not args.paths or not args.smoke:
            parser.error("--paths and --smoke are required")
        from chain_report import verify

        proof = args.smoke / "smoke/run"
        verify_smoke_exchange(proof)
        summary = verify(proof)
        if (summary["status"] != "ok" or len(summary["faults"]) != 2
                or read_json(proof / "shared_samples.json")["cache_sha256"] != sha(CACHE / "cache.json")
                or read_json(proof / "provenance.json")["source"]["commit"] != source_identity()["commit"]):
            raise ValueError("two-node smoke did not validate this cache and commit")
        if burst:
            case = args.burst_case or BURSTS[args.world_size]
            tables = {case: load_path(args.paths, case, WORLD_MTTI[args.world_size], args.library,
                                      burst_case=args.burst_case)}
        else:
            tables = chain_jobs(args.paths, args.library, args.only, args.world_size, args.group)
        if any(table["model"] != args.model for table in tables.values()):
            raise ValueError("T3 decision table model differs from --model")
    if supplement:
        if args.phase == "t5":
            tables = {"T5": timed_path(args.paths, args.library)}
        else:
            load_path(args.paths, "A-11", 600, args.library)
    if source_identity()["dirty"]:
        raise ValueError("use a clean checkout")
    jobs = batch.allocation_pool.requested_jobs(args, dry=args.dry_run)
    if args.split_smoke and (args.phase != "smoke" or len(jobs) != 2):
        parser.error("--split-smoke requires smoke and exactly two job IDs")
    count = {"t3": 1, "smoke": 2}.get(args.phase, args.world_size // 8)
    batch.NODE_COUNTS["chain"] = batch.CHAIN_PARTS["chain"] = count
    minutes = {"smoke": 17 if len(jobs) > 1 else 15, "t3": 15, "t4": 45, "t5": 55, "main": {64: 30, 128: 45, 256: 75}[args.world_size]}
    if args.model == "32b":
        minutes["main"] = 110
    t0_source = args.dp_sync.parent.parent / "source.json" if args.phase in ("main", "t5") else None
    suite = batch.Collection(SimpleNamespace(
        output=RUNS / args.output, dry_run=args.dry_run, jobid=jobs[0], nodelist=None, only=("chain",),
        jobs=jobs, exclude_nodes=args.exclude_nodes, estimate_minutes=args.estimate_minutes or minutes[args.phase],
        margin_minutes=args.margin_minutes, split_smoke=args.split_smoke, t0_source=t0_source))
    if args.phase != "smoke":
        inputs = dict(library=str(args.library), node0_verified=str(PROBE), dp_sync=str(args.dp_sync))
        if args.burst:
            inputs["burst"] = True
        if args.burst_case:
            inputs["burst_case"] = args.burst_case
        if args.memory_feasible:
            inputs["memory_feasible"] = True
        if args.model != "14b":
            inputs["model"] = args.model
        if args.paths:
            inputs["paths"] = str(args.paths)
        write_json(suite.root / "inputs.json", inputs)
    if args.phase in ("t3", "smoke", "t4"):
        out = fast_paths(suite, args.library, args.phase == "smoke", scale=args.phase == "t4", burst=args.burst,
                         dp_sync=args.dp_sync, world_size=args.world_size, model=args.model,
                         memory_feasible=args.memory_feasible, burst_case=args.burst_case)
        if args.phase == "t3" or args.dry_run:
            return
        if args.phase == "t4":
            tables = {name: load_path(out, name, 600, args.library) for name in SCALE}
        else:
            # A cold helpers build on rank zero must not consume the handshake budget.
            suite.step(1, suite.root / "helpers.log", "experiments/e2e_eval/dataset_helpers.py")
            tables = {"smoke": load_path(out, "smoke", 600, None)}
    launched = False
    try:
        for name, table in tables.items():
            if not suite.dry and shutil.disk_usage(RUNS).free < batch.SOFT_CHAIN_MIN_GB * 1_000_000_000:
                raise RuntimeError(f"less than {batch.SOFT_CHAIN_MIN_GB} GB available")
            for previous in args.resume_from:
                evidence = completed(previous, name, table, args.library)
                if evidence:
                    write_json(suite.root / f"{name}.resumed.json", evidence)
                    print("SKIP VERIFIED", name, evidence, flush=True)
                    break
            else:
                if launched and not suite.dry and args.phase == "main":
                    suite.select(suite.root / name, count)
                measure(suite, name, table, args.library, defer_package=supplement)
                launched = True
    finally:
        if supplement and not suite.dry:
            names = ["source.json", "inputs.json", "report", "steps.json"]
            names.extend(f"{label}/{file}" for label in tables for file in EVIDENCE)
            package(suite.root, names)


if __name__ == "__main__":
    def stop(_signal, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    main()
