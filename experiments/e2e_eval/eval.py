#!/usr/bin/env python3
"""Standalone CLI for configuration, launch, parsing and semi-simulation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from baseline_contract import validate_import
from config import (CASES, METHODS, MODELS, SCHEMA_VERSION, WORLD_SIZES,
                    digest, external_dir, generate, parallel_identity,
                    read_json, validate_spec, write_json)
from evidence import workload_evidence
from launcher import run_spec
from parse_logs import parse_run
from report import report
from simulate import index_measurements, measurement_key, sweep


def manifest_runs(manifest):
    for filename in manifest["runs"]:
        spec = read_json(filename)
        if spec["world_size"] != manifest["world_size"]:
            raise ValueError(f"world size differs from manifest: {filename}")
        validate_spec(spec)
        yield Path(filename), spec


def select(manifest: dict, args: argparse.Namespace) -> list[Path]:
    """Filter generated specs without implicit model/scenario duplication."""
    paths = []
    for path, spec in manifest_runs(manifest):
        if all(getattr(args, key, None) in (None, spec[field]) for key, field in
               (("method", "method"), ("model", "model_name"), ("case", "case_id"), ("repeat", "repeat_id"))):
            paths.append(path)
    if not paths:
        raise ValueError("no matching generated configurations")
    return paths


def check_cohort(measurements):
    """Reject incomparable actual workloads even if their configured paths match."""
    witnesses = {}
    for m in measurements:
        if m["status"] not in ("ok", "aborted") or not m.get("evidence_identity"):
            continue
        key = (m["world_size"], m["model_name"], m["case_id"], m["mode"])
        identity = digest(workload_evidence(m["evidence_identity"]))
        if witnesses.setdefault(key, identity) != identity:
            raise ValueError(f"actual runtime/model/data/sample evidence differs within {key}")


def main(argv: list[str] | None = None) -> None:
    """Execute a command; all artifacts remain under external output roots."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate")
    gen.add_argument("--world-size", type=int, choices=WORLD_SIZES, default=128)
    gen.add_argument("--output-dir", type=Path, required=True)
    gen.add_argument("--suite", choices=["all"], default="all")
    gen.add_argument("--repeats", type=int, default=3)
    gen.add_argument("--mode", choices=["formal", "smoke"], default="formal")
    gen.add_argument("--seed", type=int, default=1234)
    gen.add_argument("--fault-seed", type=int, default=1234)
    for cmd in (gen,):
        cmd.add_argument("--model", choices=MODELS)
        cmd.add_argument("--method", choices=METHODS)
        cmd.add_argument("--case", choices=CASES)
    run = commands.add_parser("run")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--method", choices=METHODS)
    run.add_argument("--model", choices=MODELS)
    run.add_argument("--case", choices=CASES)
    run.add_argument("--repeat", type=int)
    run.add_argument("--jobid", required=True)
    run.add_argument("--nodelist", required=True)
    run.add_argument("--port", type=int, default=29500)
    run.add_argument("--timeout", type=float, default=7200)
    run.add_argument("--dry-run", action="store_true")
    parse = commands.add_parser("parse")
    parse.add_argument("--run-dir", type=Path, required=True)
    imp = commands.add_parser("import-measurements")
    imp.add_argument("--input", type=Path, required=True)
    imp.add_argument("--manifest", type=Path, required=True)
    for name in ("simulate", "report"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--manifest", type=Path, required=True)
        cmd.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    if args.command not in ("generate", "parse"):
        manifest = read_json(args.manifest)
        if manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("regenerate the manifest for schema v3")
    if args.command == "generate":
        path = generate(args.output_dir, args.world_size, args.repeats, args.mode,
                        (args.model,) if args.model else tuple(MODELS),
                        (args.method,) if args.method else METHODS,
                        (args.case,) if args.case else CASES, args.seed, args.fault_seed)
        print(path)
    elif args.command == "run":
        for path in select(manifest, args):
            result = run_spec(path, args.jobid, args.nodelist, args.dry_run, args.port, args.timeout)
            print(json.dumps(result, ensure_ascii=False))
            if not args.dry_run and result["status"] not in ("ok", "aborted"):
                raise RuntimeError(f"unverified run ({result['status']}): {result['run_dir']}")
    elif args.command == "parse":
        result = parse_run(external_dir(args.run_dir))
        print(json.dumps({k: result[k] for k in ("status", "issues", "stages")}, ensure_ascii=False))
    else:
        output = external_dir(manifest["output_dir"])
        incoming = read_json(args.input) if args.command == "import-measurements" else None
        if args.command == "import-measurements" and not isinstance(incoming, dict):
            raise ValueError("expected an external measurement object")
        imports = output / "imports"

        def case_key(record):
            return tuple(record.get(k) for k in ("world_size", "model_name", "case_id", "repeat_id", "mode"))

        measurements, specs, references = [], {}, {}
        for _, spec in manifest_runs(manifest):
            key = case_key(spec)
            if incoming is not None and key != case_key(incoming):
                continue
            specs[key] = spec
            path = Path(spec["output_dir"]) / "measurements" / "measurements.json"
            if path.exists():
                measured = read_json(path)
                if (measured.get("schema_version") != SCHEMA_VERSION or measured.get("config_id") != spec["config_id"]
                        or measured.get("method") != spec["method"] or measured.get("contract") != spec["contract"]
                        or case_key(measured) != key):
                    raise ValueError(f"measurement does not belong to manifest: {path}")
                measurements.append(measured)
                if measured["status"] in ("ok", "aborted"):
                    references[key] = measured["evidence_identity"]
            else:
                measurements.append(dict(schema_version=SCHEMA_VERSION, status="incomplete", method=spec["method"],
                                         model_name=spec["model_name"], world_size=spec["world_size"],
                                         case_id=spec["case_id"], repeat_id=spec["repeat_id"],
                                         config_id=spec["config_id"], mode=spec["mode"], stages=[],
                                         parallel_identity=parallel_identity(spec), recoveries=[]))
        check_cohort(measurements)
        stored = [read_json(p) for p in sorted(imports.glob("*.json"))]
        for m in [incoming] if incoming is not None else stored:
            key = case_key(m)
            if key not in specs:
                raise ValueError("no matching case/model in manifest")
            validate_import(m, specs[key], references.get(key))
        if incoming is not None:
            key = measurement_key(incoming), sorted(incoming.get("applicable_intervals_s", []))
            destination = imports / (digest(key) + ".json")
            if not destination.exists() or read_json(destination) != incoming:
                index_measurements([*stored, incoming])
                write_json(destination, incoming)
            print(destination)
            return
        measurements.extend(stored)
        rows, summary = sweep(measurements)
        report(output, rows, summary, plots=args.command == "report" and not args.no_plots, measurements=measurements)
        write_json(output / "simulation" / "results.json", {"rows": rows, "summary": summary})
        print(json.dumps(dict(measurements=len(measurements), projections=len(rows), output_dir=str(output))))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        print(f"e2e_eval: {error}", file=sys.stderr)
        sys.exit(1)
