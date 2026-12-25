"""Run one supplement arm at a time, with a fresh output and an explicit allocation."""
import argparse
import os
import shutil
import signal
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.e2e_eval import supplement_preview as sp
from experiments.e2e_eval.config import (RECOVERY_PROBE_ENV, digest, read_json,
                                         source_identity, write_json)
from experiments.e2e_eval.shared_samples import CACHE, sha
from scripts import batch4_cluster as batch
from scripts import chain_run
from scripts.chain_stages import failure_excerpt

CASES = {c.name: c for c in sp.CASES if c.world in (56, 64, 128)}
CKPT_GB = {"8b": 200, "14b": 300, "32b": 550}
OFFSET = 0.20239074186485384
CACHE_SHA = "5c28ae97ac8bf63256b82b6b42c1e42cea077f61414d31083e8b523b01e9a064"


def contract(case):
    return dict(case=case.name, model=case.model, world=case.world, gbs=128 * case.dp,
                source=sp._source(case).to_dict(), failure_step=21, failed=sorted(case.victims),
                offset=OFFSET, cache_sha256=CACHE_SHA, interval_s=1200 if case.world == 128 else 2400,
                lr_decay_iters=164 if case.world == 128 else 92, seed=1234, padded_vocab=152576,
                seq_length=2048, mbs=1, dropout=0.1, overlap_grad_reduce=False,
                sequence_parallel=False, recompute="full/uniform/1")


def smoke_check(root, commit):
    from experiments.e2e_eval.chain_report import verify

    run = root / "smoke/run"
    chain_run.verify_smoke_exchange(run)
    report = verify(run)
    if (report["status"] != "ok" or len(report["faults"]) != 2
            or read_json(run / "shared_samples.json")["cache_sha256"] != CACHE_SHA
            or sha(CACHE / "cache.json") != CACHE_SHA
            or read_json(run / "provenance.json")["source"]["commit"] != commit):
        raise ValueError("smoke must verify both recoveries, the shared cache and this commit")


def decision(case, library, dp, path):
    # Stdlib-only CPU planner. Keep the same environment as supplement_preview.main.
    env = dict.fromkeys(RECOVERY_PROBE_ENV, "0")
    env.update(LOCAL_WORLD_SIZE="8", NU_DISABLE_SPLIT_GROUP="1", TORCH_COMPILE_DISABLE="1")
    with patch.dict(os.environ, env):
        data = sp.cp.load_library(library, case.model)
        table = sp.preview(case, data, dp)
    write_json(path, table)
    if not table["safe_headroom"] or not table["min_copies"]:
        raise ValueError(f"blocked by state coverage or memory gate, see {path}")
    target = table["default"]
    print("Planner", case.name, "DP", case.dp, "->", target["dp"], "MB", target["microbatches"],
          "idle", target["idle"], "predicted Q", target["Q"], flush=True)
    return table


def _arm(suite, case, inputs, arm):
    root = suite.root
    library, = (inputs / case.model).glob("calibration_*.json")
    key = "14b_dp128" if case.world == 128 and case.model == "14b" else case.model + "_dp"
    # These are calibration priors only. A fresh measured t0 is mandatory for a SOFT chain.
    prior = inputs / (key + ".json")
    table = decision(case, library, read_json(prior), root / "preview.json")
    if suite.dry:
        print("DRY RUN – historical DP calibration only, no new measurements")
    suite.step(1, root / "helpers.log", "experiments/e2e_eval/dataset_helpers.py")
    if arm == "ckpt":
        from experiments.e2e_eval.supplement_ckpt import dry_plan, run_pair

        directory = root / "ckpt"
        directory.mkdir()
        if suite.dry:
            write_json(directory / "plan.json", dry_plan(case, directory, CACHE))
        else:
            run_pair(suite, case, directory, CACHE)
            result = read_json(directory / "ckpt_pair.json")
            for branch in ("hot", "half"):
                check_measurement(result[branch], case, "load_s")
        return

    from experiments.e2e_eval.supplement_soft import (run_soft,
                                                      validate_supplement_dp)

    t0 = root / "t0"
    t0.mkdir()
    run_soft(suite, case, t0, CACHE, library)
    dp_path = prior if suite.dry else t0 / "dp.json"
    if not suite.dry:
        dp = validate_supplement_dp(case, read_json(dp_path))
        table = decision(case, library, dp, root / "decision.json")
        # The launcher rechecks remaining allocation time. The t0 portion of
        # the original reservation is already complete. Keep the full margin.
        t0_minutes = 25 if case.model == "32b" else 20 if case.world == 128 else 12
        suite.pool["minutes"] = max(1, suite.pool["minutes"] - t0_minutes)
        if shutil.disk_usage(batch.RUNS).free < batch.SOFT_CHAIN_MIN_GB * 10**9:
            raise ValueError("space fell below SOFT minimum after t0")
    chain = root / "chain"
    chain.mkdir()
    run_soft(suite, case, chain, CACHE, library, dp_path=dp_path, table=table)
    if not suite.dry:
        check_measurement(read_json(chain / "soft.json"), case, "transfer_s")


def check_measurement(row, case, timing):
    if (row["g_rec"] != 128 * case.dp or len(row["aftershock_s"]) != 2
            or min(row["q0"], row["q_post"], row["r_wall_s"], *row["aftershock_s"]) <= 0
            or row[timing] < 0 or row["prefix_s"] < 0):
        raise ValueError(f"incomplete {case.name} measurements")


def evidence(root):
    """Only small structured evidence. Never include checkpoints, raw logs or data files."""
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root)
        if ({"checkpoint", "checkpoints"}.intersection(name.parts) or path.is_symlink() or not path.is_file()
                or path.suffix not in (".json", ".jsonl", ".csv")):
            continue
        if "attempts" in name.parts and "events" in name.parts and not (root / "failure.json").exists():
            continue
        yield str(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("soft", "ckpt"))
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--smoke", type=Path)
    parser.add_argument("--paired-soft", type=Path, help="prefer the hosts of a completed matching SOFT arm")
    parser.add_argument("--output", required=True, help="fresh soft_supp_ name under e2e_runs")
    parser.add_argument("--dry-run", action="store_true")
    batch.allocation_pool.add_options(parser)
    args = parser.parse_args()
    if not args.output.startswith("soft_supp_") or Path(args.output).name != args.output:
        parser.error("expected a fresh soft_supp_ basename")
    case = CASES[args.case]
    identity = source_identity()
    reference = None
    if args.paired_soft:
        peer = read_json(args.paired_soft / "pairing.json")
        if (args.arm != "ckpt" or peer["arm"] != "soft" or peer["contract"] != contract(case)
                or peer["source"]["commit"] != identity["commit"] or peer["dry_run"]
                or read_json(args.paired_soft / "completed.json")["status"] != "ok"):
            raise ValueError("placement reference must be the matching completed SOFT run")
        reference = args.paired_soft / "pairing.json"
    if not args.dry_run:
        if not args.smoke or identity["dirty"]:
            parser.error("require --smoke and clean worktree")
        smoke_check(args.smoke, identity["commit"])
        need = CKPT_GB[case.model] if args.arm == "ckpt" else batch.SOFT_CHAIN_MIN_GB
        if shutil.disk_usage(batch.RUNS).free < need * 10**9:
            raise ValueError(f"need {need} GB free for {args.arm}")
    jobs = batch.allocation_pool.requested_jobs(args, dry=args.dry_run)
    batch.NODE_COUNTS["supplement"] = batch.CHAIN_PARTS["supplement"] = case.world // 8
    minutes = {"soft": {"8b": 32, "14b": 42, "32b": 70},
               "ckpt": {"8b": 40, "14b": 55, "32b": 95}}[args.arm][case.model]
    if case.world == 128:
        minutes = max(minutes, {"8b": 55, "14b": 75, "32b": 145}[case.model])
    suite = batch.Collection(SimpleNamespace(
        output=batch.RUNS / args.output, dry_run=args.dry_run, jobid=jobs[0], nodelist=None,
        only=("supplement",), jobs=jobs, exclude_nodes=sorted(set(args.exclude_nodes + ["a14r4n15"])),
        estimate_minutes=args.estimate_minutes or minutes, margin_minutes=args.margin_minutes,
        t0_source=reference, world_size=case.world))
    spec = contract(case)
    write_json(suite.root / "pairing.json", dict(contract=spec, digest=digest(spec), arm=args.arm,
                                                  source=identity, dry_run=suite.dry, nodes=suite.nodes))
    try:
        _arm(suite, case, args.inputs.resolve(), args.arm)
        if not suite.dry:
            write_json(suite.root / "completed.json", dict(status="ok", contract=digest(spec)))
    except BaseException:
        write_json(suite.root / "failure.json", dict(traceback=traceback.format_exc()))
        failure_excerpt(suite.root)
        raise
    finally:
        write_json(suite.root / "steps.json", suite.plan)
        if not suite.dry:
            chain_run.package(suite.root, evidence(suite.root))
    print("DRY OK" if suite.dry else "ARM OK", suite.root, flush=True)


if __name__ == "__main__":
    def stop(_signal, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    main()
