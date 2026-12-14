"""Existing-allocation controller for sync14 T3, two-node smoke and five formal chains."""
import argparse
import os
import shutil
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.e2e_eval.config import (chain_spec, read_json,
                                         source_identity, write_json)
from experiments.e2e_eval.shared_samples import CACHE, sha
from scripts import batch4_cluster as batch
from scripts.chain_stages import CPU_ENV, failure_excerpt
from scripts.t3_fast import FORMAL, MTTIS, load_path

RUNS = batch.RUNS
PROBE = RUNS / "soft_chain_20261214_p1/node0-check/verified.json"
JOBS = {**{name: (name, 600) for name in FORMAL}, "A-22-1200": ("A-22", 1200)}


def manifest(root, table, library):
    """Render immutable inputs separately from the fresh measurements directory."""
    run = (root / "run").resolve()
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / "table.json", table)
    spec = chain_spec(run, table, library or (root / "unused"))
    path = root / "config/spec.json"
    write_json(path, spec)
    write_json(path.with_name("layout.json"), table["initial_layout"])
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


def measure(suite, label, table, library):
    """Exercise the same launcher as t0. Stop at the first failed chain."""
    from chain_report import aggregate, verify
    from launcher import run_spec

    root = suite.root / label
    run = root / "run"
    path = manifest(root, table, library)
    hosts = ",".join(suite.nodes)
    plan = run_spec(path, suite.job, hosts, dry_run=True)
    write_json(root / "preview.json", plan)
    if suite.dry:
        print("PREVIEW", root / "preview.json")
        return
    error = None
    try:
        result = run_spec(path, suite.job, hosts, timeout=10800)
        if result["status"] != "exited":
            error = str(result)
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
        package(root, ["run/" + name for name in (
            "chain_summary.json", "measurements", "evidence.json", "spec.json", "provenance.json",
            "shared_samples.json", "execution.json", "failure_excerpt.json")])


def fast_paths(suite, library, smoke):
    """Use an eight-process pool for the formal matrix in an isolated CPU step."""
    out = suite.root / "report"
    suite.step(1, suite.root / "imports.log", "scripts/cpu_import_smoke.py", "chain", env=CPU_ENV, timeout=300)
    extra = ("--smoke",) if smoke else ("--library", library, "--node0-verified", PROBE)
    suite.step(1, suite.root / "t3.log", "scripts/t3_fast.py", "--output", out, *extra,
               cpus=None if smoke else 8, env=CPU_ENV, timeout=3600)
    write_json(suite.root / "steps.json", suite.plan)
    if not suite.dry:
        summary = read_json(out / "summary.json")
        if (not summary["gate_ok"] or summary["event_count"] != (2 if smoke else 228)
                or summary["path_count"] != (1 if smoke else 8)):
            raise ValueError(f"incomplete or blocked paths: {out}")
        if not smoke:
            for name in FORMAL:
                for mtti in MTTIS:
                    load_path(out, name, mtti, library)
            package(suite.root, ["report", "source.json", "inputs.json"])
            print("T3", out, "seconds", summary.get("elapsed_s"), flush=True)
    return out


def main():
    """Take only a new output basename and an explicitly identified allocation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("t3", "smoke", "main"))
    parser.add_argument("--output", required=True, help="new directory name directly below e2e_runs")
    parser.add_argument("--library", type=Path, help="fitted sync14/library")
    parser.add_argument("--paths", type=Path, help="new T3 report directory")
    parser.add_argument("--smoke", type=Path, help="successful two-node smoke output")
    parser.add_argument("--only", choices=tuple(JOBS))
    parser.add_argument("--jobid", default=os.getenv("SLURM_JOB_ID"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.output.startswith("soft_chain_") or args.output != Path(args.output).name:
        parser.error("choose a fresh soft_chain_ directory name")
    if args.phase == "t3" and args.library is None:
        args.library = Path(input("Absolute path of fitted sync14/library: ").strip())
    if args.phase == "main" and args.paths and args.library is None:
        args.library = Path(read_json(args.paths.parent / "inputs.json")["library"])
    if args.phase != "smoke" and (not args.library or not args.library.is_absolute() or not args.library.is_dir()):
        parser.error("--library needs an absolute sync14/library directory")
    if args.phase == "main":
        if not args.paths or not args.smoke:
            parser.error("--paths and --smoke are required")
        from chain_report import verify

        proof = args.smoke / "smoke/run"
        summary = verify(proof)
        if (summary["status"] != "ok" or len(summary["faults"]) != 2
                or read_json(proof / "shared_samples.json")["cache_sha256"] != sha(CACHE / "cache.json")
                or read_json(proof / "provenance.json")["source"]["commit"] != source_identity()["commit"]):
            raise ValueError("two-node smoke did not validate this cache and commit")
        if not read_json(args.paths / "summary.json")["gate_ok"]:
            raise ValueError("new T3 gate blocked")
        tables = {label: load_path(args.paths, name, mtti, args.library)
                  for label, (name, mtti) in JOBS.items() if not args.only or args.only == label}
    if source_identity()["dirty"]:
        raise ValueError("use a clean checkout")
    jobid = args.jobid or ("1234" if args.dry_run else input("Existing allocation ID: ").strip())
    if not jobid.isdecimal():
        raise ValueError("invalid job ID")
    count = {"t3": 1, "smoke": 2, "main": 32}[args.phase]
    batch.NODE_COUNTS["chain"] = batch.CHAIN_PARTS["chain"] = count
    suite = batch.Collection(SimpleNamespace(output=RUNS / args.output, dry_run=args.dry_run,
                                           jobid=jobid, nodelist=None, only=("chain",)))
    if args.phase == "t3":
        write_json(suite.root / "inputs.json", dict(library=str(args.library), node0_verified=str(PROBE)))
    if args.phase != "main":
        out = fast_paths(suite, args.library, args.phase == "smoke")
        if args.phase == "t3" or args.dry_run:
            return
        tables = {"smoke": load_path(out, "smoke", 600, None)}
    for name, table in tables.items():
        if not suite.dry and shutil.disk_usage(RUNS).free < 200_000_000_000:
            raise RuntimeError("less than 200 GB available")
        measure(suite, name, table, args.library)


if __name__ == "__main__":
    main()
