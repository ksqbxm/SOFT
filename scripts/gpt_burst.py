"""Independent Dense GPT burst-v5 entry point. Never reuse a Qwen decision table."""
import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.e2e_eval.config import (BURST_V5_SHA256, DENSE_GPT, ENV,
                                         RECOVERY_PROBE_ENV, chain_model,
                                         digest, gpt_shape, read_json,
                                         source_identity, write_json)
from experiments.e2e_eval.dp_exposure import validate_dp_sync
from experiments.e2e_eval.faults.gen_sequences import (V2, burst_cases,
                                                       burst_trace,
                                                       read_sequence)
from experiments.e2e_eval.node0_evidence import checked_probe
from experiments.e2e_eval.shared_samples import sha
from scripts import batch4_cluster as batch
from scripts import chain_run, chain_stages


def cache_sha(name):
    return sha(Path(DENSE_GPT[name]["cache"]) / "cache.json")


def verified_dp(path, name, commit):
    world = DENSE_GPT[name]["world_size"]
    dp = validate_dp_sync(read_json(path), world, model=name)
    report = read_json(path.with_name("t0.json"))
    spec = read_json(path.parent / f"soft-{name}-no_fault-r0/spec.json")
    if (report["status"] != "ok" or report["dp_sync"] != dp or dp["cache_sha256"] != cache_sha(name)
            or dp["commit"] != commit or spec["model_name"] != name
            or spec["mode"] != "t0-" + name or spec["world_size"] != world
            or (spec["model"]["tp"], spec["model"]["pp"]) != (dp["tp"], dp["pp"])
            or digest(spec["contract"]) != dp["execution_contract_digest"]):
        raise ValueError("t0 evidence, topology, commit or cache mismatch")
    return dp


def build_tables(name, output, library=None, dp_path=None, cases=None, commit=None):
    """Run inside a CPU-only container. Use the same engine and gates as production."""
    from experiments.e2e_eval import chain_planner as cp

    verified = checked_probe(chain_run.PROBE)
    os.environ.update({key: "0" for key in RECOVERY_PROBE_ENV}, LOCAL_WORLD_SIZE="8",
                      NU_DISABLE_SPLIT_GROUP=ENV["NU_DISABLE_SPLIT_GROUP"], TORCH_COMPILE_DISABLE="1")
    smoke = library is None
    if smoke:
        raw = V2 / "smoke.json"
        table = cp.replay(name, 2, read_sequence(raw), 600, cp.BUDGET, {}, smoke=True, global_uniform=True)
        table.update(sequence_sha256=sha(raw))
        tables = {"smoke": table}
    else:
        world = DENSE_GPT[name]["world_size"]
        dp = verified_dp(dp_path, name, commit)
        calibration = cp.load_library(library, name)
        if "sync_probe" not in calibration:
            raise ValueError("run the model-specific sync probe first")
        tables = {}
        for case in cases or burst_cases(world):
            trace = burst_trace(world, name, case)
            table = cp.replay(name, dp["pp"], trace, trace["mtti_s"], cp.BUDGET, calibration,
                              global_uniform=True, dp_sync=dp, initial_tp=dp["tp"])
            table.update(sequence_sha256=BURST_V5_SHA256)
            tables[case] = table
    summary = {}
    for case, table in tables.items():
        path = output / (case + ".json")
        write_json(path, table)
        row = cp._summary(table, path.name, verified)
        summary[case] = dict(row, digest=digest(table))
        print(case, "gate", row["gate_ok"], "margin", row["min_headroom_gib"], flush=True)
    write_json(output / "summary.json", summary)
    if not all(entry["gate_ok"] for entry in summary.values()):
        raise ValueError("T3 rejected one or more layouts, inspect summary.json")


def load_table(name, case, root, library, dp_path):
    from experiments.e2e_eval import chain_planner as cp

    world = DENSE_GPT[name]["world_size"]
    table = read_json(root / (case + ".json"))
    row = read_json(root / "summary.json")[case]
    dp = verified_dp(dp_path, name, source_identity()["commit"])
    calibration = cp.load_library(library, name)
    if (not row["gate_ok"] or not cp._summary(table, row["file"], checked_probe(chain_run.PROBE))["gate_ok"]
            or digest(table) != row["digest"] or table["sequence_sha256"] != BURST_V5_SHA256
            or table["calibration_digest"] != digest(calibration) or "sync_probe" not in calibration
            or table["model"] != name or table["world_size"] != world or table["sequence_id"] != case
            or table["dp_sync"] != dp
            or (table["tp"], table["pp"]) != (dp["tp"], dp["pp"])):
        raise ValueError("wrong or unverified Dense GPT T3 table")
    event, = table["events"]
    active = [r for rep in event["layout"]["replicas"] for stage in rep["stages"] for r in stage["ranks"]]
    if (event["min_copies"] < 1 or event["zero_copies"] or sorted(active) != event["active_ranks"]
            or set(active).intersection(event["failed_ranks"]) or event["predicted_peak_bytes"] > 29.6 * 2**30
            or event["predicted_recovery_peak_bytes"] > table["recovery_limit_bytes"]):
        raise ValueError("invalid recovery target")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("samples", "smoke", "t0", "t3", "main", "cpu"))
    parser.add_argument("--model", choices=DENSE_GPT, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--tp", type=int)
    parser.add_argument("--pp", type=int)
    parser.add_argument("--case")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--dp-sync", type=Path)
    parser.add_argument("--commit", help=argparse.SUPPRESS)
    parser.add_argument("--tables", type=Path)
    parser.add_argument("--smoke-root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    batch.allocation_pool.add_options(parser)
    args = parser.parse_args()
    phase, name = args.phase, args.model
    world = DENSE_GPT[name]["world_size"]
    if args.case and args.case not in burst_cases(world):
        parser.error("case is not frozen at this scale")
    if phase == "cpu":
        build_tables(name, args.output, args.library, args.dp_sync, [args.case] if args.case else None, args.commit)
        return
    if phase == "samples" and not args.tokenizer:
        parser.error("samples requires --tokenizer path/to/tokenizer.json")
    if phase in ("main", "t3") and not (args.library and args.dp_sync):
        parser.error("provide --library and --dp-sync from this model")
    if phase in ("t0", "t3", "main"):
        initial = chain_model(name, world)
        if args.tp is None:
            args.tp = initial["tp"]
        if args.pp is None:
            args.pp = initial["pp"]
        gpt_shape(name, world, args.tp, args.pp)
        if phase != "t0" and not args.dry_run:
            receipt = read_json(args.dp_sync)
            if (receipt["tp"], receipt["pp"]) != (args.tp, args.pp):
                parser.error("t0 evidence does not match the requested initial TP/PP")
    if not args.dry_run and (not os.getenv("TMUX") or source_identity()["dirty"]):
        parser.error("run inside tmux from a clean worktree")
    if phase == "main":
        if not (args.case and args.tables and args.smoke_root):
            parser.error("main requires --case, --tables and --smoke-root")
        from chain_report import verify

        run = args.smoke_root / "smoke/run"
        chain_run.verify_smoke_exchange(run)
        report = verify(run)
        if (report["status"] != "ok" or report["model"] != name or len(report["faults"]) != 2
                or report["cache_sha256"] != cache_sha(name)
                or read_json(run / "provenance.json")["source"]["commit"] != source_identity()["commit"]):
            raise ValueError("run this model's two-node smoke on this commit")
        table = load_table(name, args.case, args.tables, args.library, args.dp_sync)
    jobs = batch.allocation_pool.requested_jobs(args, dry=args.dry_run)
    count = {"samples": 1, "smoke": 2, "t3": 1}.get(phase, world // 8)
    batch.NODE_COUNTS["chain"] = batch.CHAIN_PARTS["chain"] = count
    suite = batch.Collection(SimpleNamespace(
        output=args.output, dry_run=args.dry_run, only=("chain",), world_size=world, jobs=jobs, jobid=jobs[0],
        exclude_nodes=args.exclude_nodes, nodelist=None, margin_minutes=args.margin_minutes,
        estimate_minutes=args.estimate_minutes or (45 if phase == "t3" else 30),
        t0_source=args.dp_sync.parent.parent / "source.json" if phase == "main" else None,
        build_missing_index=True))
    if phase == "samples":
        suite.step(1, suite.root / "export.log", "scripts/gpt_samples.py", name, args.tokenizer,
                   source_identity()["commit"], env=chain_stages.CPU_ENV, timeout=1800)
    elif phase == "t0":
        part = "t0-" + name
        suite.topology = (args.tp, args.pp)
        batch.CHAIN_PARTS[part] = count
        batch.dataset_preflight(suite, [part])
        chain_stages.collect(suite, part)
        if not suite.dry:
            batch.archive(suite.root, part)
    else:
        if phase in ("smoke", "t3"):
            extra = ["--library", args.library, "--dp-sync", args.dp_sync] if phase == "t3" else []
            if args.case:
                extra += ["--case", args.case]
            suite.step(1, suite.root / "imports.log", "scripts/cpu_import_smoke.py", "chain",
                       env=chain_stages.CPU_ENV, timeout=300)
            suite.step(1, suite.root / "planner.log", "scripts/gpt_burst.py", "cpu", "--output",
                       suite.root / "tables", "--model", name, "--commit", source_identity()["commit"], *extra, env=chain_stages.CPU_ENV, timeout=3600)
            if not suite.dry:
                if phase == "t3":
                    batch.archive(suite.root, "tables")
                else:
                    table = read_json(suite.root / "tables/smoke.json")
        if phase == "main" or (phase == "smoke" and not suite.dry):
            batch.dataset_preflight(suite, ["t0-" + name])
            chain_run.measure(suite, args.case or "smoke", table, args.library)
    write_json(suite.root / "plan.json", suite.plan)


if __name__ == "__main__":
    main()
