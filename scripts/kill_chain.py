"""Run the isolated mid-communication SIGKILL study on existing allocations."""
import argparse
import json
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.e2e_eval import chain_report
from experiments.e2e_eval.config import (_kill_plan, digest, read_json,
                                         source_identity, write_json)
from experiments.e2e_eval.nfs import wait_files
from scripts import chain_run as chain
from scripts.chain_suite import LIBRARY, run_controller


def _prefix(table, size):
    return dict(table, kill_windows=True, source_table_sha256=digest(table), events=table["events"][:size])


def _verified_smoke(smoke, commit):
    """Refuse a safety-point smoke, stale calibration, changed cache or unverified kill."""
    run = smoke / "attempt-1/run"
    chain.verify_smoke_exchange(run)
    report = chain_report.verify(run)
    probe = _prefix(chain.load_path(smoke / "report", "smoke", 600, None), 1)
    if (report["status"] != "ok" or not report["fault_injection"]["mid_collective_kill"]
            or read_json(run / "measurements/decision_table.json") != probe
            or read_json(run / "provenance.json")["source"]["commit"] != commit
            or read_json(run / "shared_samples.json")["cache_sha256"] != chain.sha(chain.CACHE / "cache.json")
            or read_json(smoke / "attempts.json")["status"] != "passed"):
        raise ValueError("missing same-commit communication-kill smoke evidence")


def _verified_inputs(smoke, paths, commit):
    _verified_smoke(smoke, commit)
    inputs = read_json(paths.parent / "inputs.json")
    library, dp = Path(inputs["library"]), Path(inputs["dp_sync"])
    summary = read_json(paths / "summary.json")
    record = chain.checked_dp(dp)
    if (not summary["gate_ok"] or summary["dp_sync_digest"] != digest(record)
            or read_json(paths.parent / "source.json")["source"]["commit"] != commit):
        raise ValueError("need verified 64-card t0 and same-commit admitted T3")
    return _prefix(chain.load_path(paths, "A-11-w64", 2400, library), 3), library, dp.parents[1] / "source.json"


def _prepare(args, jobs, short):
    """Rebuild only the CPU table if the original, checksum-pinned DP2 receipt is available."""
    _verified_smoke(chain.RUNS / f"soft_chain_kill16_{short}", args.commit)
    prefix = f"soft_chain_w64_{short}"
    t0 = chain.RUNS / (prefix + "_t0")
    old = chain.RUNS / "soft_chain_w64_5358fc6_t0/t0-14b/dp_sync.json"
    dp = t0 / "t0-14b/dp_sync.json"
    options = ["--jobids", ",".join(jobs), "--margin-minutes", str(args.margin_minutes)]
    if args.exclude_nodes:
        options.extend(["--exclude-nodes", ",".join(args.exclude_nodes)])
    if not LIBRARY.is_dir():
        raise FileNotFoundError(LIBRARY)
    if not dp.exists() and old.is_file():
        dp = old
    if not dp.exists():
        run_controller([sys.executable, "-B", "scripts/batch4_cluster.py", t0, "--only", "t0-14b",
                        "--world-size", "64", "--checked-run", "--build-missing-index", *options])
        subprocess.run(["sha256sum", "-c", "t0-14b.tar.gz.sha256"], cwd=t0, check=True)
    chain.checked_dp(dp)
    print("Verified DP2", dp, flush=True)
    out = prefix + "_t3"
    run_controller([sys.executable, "-B", "scripts/chain_run.py", "t3", "--world-size", "64",
                    "--library", LIBRARY, "--dp-sync", dp, "--output", out, *options])
    subprocess.run(["sha256sum", "-c", out + ".tar.gz.sha256"], cwd=chain.RUNS, check=True)


def _result(run, table, plan, attempt):
    """Allow a new attempt only on a cleanly stopped miss or inconclusive witness."""
    folder = run / "measurements/kill"
    if not wait_files([folder / "decision.json"], timeout=15):
        raise RuntimeError("missing supervisor decision")
    decision = read_json(folder / "decision.json")
    status, index = decision["status"], decision["index"]
    if (decision.get("all_exits_verified") is not True or any(folder.glob("failure-*.json"))
            or status not in ("passed", "miss", "uncertain") or not 1 <= index <= len(plan["events"])):
        raise RuntimeError(f"unverified supervisor stop: {decision}")
    files = [folder / f"event-{i}.json" for i in range(1, index + 1)]
    receipts = [folder / f"supervisor-{r}.json" for r in range(plan["world_size"])]
    if not wait_files(files + receipts, timeout=15):
        raise RuntimeError("missing event receipts")
    for i, path in enumerate(files, 1):
        actual = read_json(path)
        expected = plan["events"][i-1]
        outcome = "hit" if i < index or status == "passed" else status
        if any(actual[k] != v for k, v in expected.items()) or actual["status"] != outcome:
            raise RuntimeError("supervisor changed target or scheduled window")
        if outcome != "miss" and (actual["returncode"] != -9 or not 0 < actual["recovery_elapsed_s"] <= 120):
            raise RuntimeError("missing authorized kill or failed recovery")
        if outcome == "hit" and (not actual["witness"] or not 0 < actual["steady_elapsed_s"] <= 180):
            raise RuntimeError("missing confirmed hit or failed steady deadline")
        attempt["events"][i-1] = actual
    if status == "passed":
        report = chain_report.aggregate(run, table)
        if index != len(plan["events"]) or report["status"] != "ok":
            raise RuntimeError(report.get("failure_reason", "short kill chain"))
        chain_report.verify(run)
    else:
        killed = {e["target"] for e in attempt["events"] if e["status"] in ("hit", "uncertain")}
        for rank, path in enumerate(receipts):
            receipt = read_json(path)
            if (receipt["run_id"] != plan["run_id"] or receipt["rank"] != rank
                    or receipt["returncode"] != (-9 if rank in killed else 0)):
                raise RuntimeError(f"invalid supervisor receipt on rank {rank}")
            with (run / f"attempts/0/events/rank-{rank}.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    event = json.loads(line)
                    if event["event"] == "error":
                        raise RuntimeError(f"training error on rank {rank}: {event}")
    attempt.update(status=status, reason=decision["reason"])


def _attempt(suite, table, library, row):
    root = suite.root / row["directory"]
    run = root / "run"
    path = chain.manifest(root, table, library)
    plan = _kill_plan(run, table)
    row["events"] = [dict(e, status="not_run", reason="chain stopped before confirmation") for e in plan["events"]]
    hosts = ",".join(suite.nodes)
    preview = chain.batch.launcher.run_spec(path, suite.job, hosts, dry_run=True, pool=suite.pool)
    write_json(root / "preview.json", preview)
    if json.loads(preview["environment"]["SOFT_KILL_PLAN"]) != plan:
        raise ValueError("launch differs from frozen kill plan")
    row["nodes"] = suite.nodes
    result = chain.batch.launcher.run_spec(path, suite.job, hosts, timeout=1200, pool=suite.pool)
    if result["status"] != "exited" or result["exit_code"] != 0:
        raise RuntimeError(f"unclean launcher exit: {result}")
    if table["world_size"] == 16:
        chain.verify_smoke_exchange(run)
    _result(run, table, plan, row)


def _series(suite, table, library, commit):
    """First complete success stops the series. Never splice events across attempts."""
    root, world = suite.root, table["world_size"]
    limit = 1 if world == 16 else 3
    plan = _kill_plan(root, table)
    attempts = []
    record = dict(commit=commit, table_digest=digest(table), cache_sha256=chain.sha(chain.CACHE / "cache.json"),
                  events=plan["events"], max_attempts=limit, attempts=attempts, status="failed")
    write_json(root / "attempts.json", record)
    minutes = suite.minutes // limit
    for number in range(1, limit + 1):
        if (source_identity() != dict(commit=commit, dirty=False) or digest(table) != record["table_digest"]
                or chain.sha(chain.CACHE / "cache.json") != record["cache_sha256"]):
            raise ValueError("source, T3 table or sample cache changed between attempts")
        if shutil.disk_usage(root).free < chain.batch.SOFT_CHAIN_MIN_GB * 10**9:
            raise RuntimeError("less than 30 GB available")
        row = dict(directory=f"attempt-{number}", status="failed", events=[])
        if number > 1:
            suite.minutes = minutes * (limit - number + 1)
            suite.select(root / row["directory"], world // 8)
        attempts.append(row)
        try:
            _attempt(suite, table, library, row)
            if row["status"] == "passed":
                record["status"] = "passed"
                return
            if row["status"] not in ("miss", "uncertain"):
                raise RuntimeError(f"non-retryable attempt {number}")
        except BaseException as exc:
            row.update(status="failed", reason=repr(exc))
            run = root / row["directory"] / "run"
            for event in row["events"]:
                path = run / "measurements/kill" / f"event-{event['index']}.json"
                if path.is_file():
                    event.update(read_json(path))
            chain.failure_excerpt(run)
            raise
        finally:
            record["attempt_count"] = len(attempts)
            record["complete_chain_passes"] = sum(a["status"] == "passed" for a in attempts)
            record["by_domain"] = {}
            for item in plan["events"]:
                rows = [e for a in attempts for e in a["events"] if e["domain"] == item["domain"]]
                record["by_domain"][item["domain"]] = dict(
                    executed=sum(e["status"] != "not_run" for e in rows),
                    hits=sum(e.get("hit_status", e["status"]) == "hit" for e in rows),
                    recovered=sum("recovery_elapsed_s" in e for e in rows))
            write_json(root / "attempts.json", record, fsync=True)
    record["status"] = "insufficient_evidence"
    write_json(root / "attempts.json", record, fsync=True)
    raise RuntimeError("no single attempt confirmed every required window")


def main():
    """Use a separate smoke and fixed w64 prefix. Never change the main experiment entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "prepare", "main"))
    parser.add_argument("--commit", required=True)
    chain.batch.allocation_pool.add_options(parser)
    args = parser.parse_args()
    if args.estimate_minutes is not None and args.estimate_minutes < 20:
        parser.error("reserve at least 20 minutes per attempt")
    subprocess.run(["df", "-h", "/public/home/qianyj1"], check=True)
    if source_identity() != dict(commit=args.commit, dirty=False):
        parser.error("wrong HEAD or dirty worktree")
    jobs = chain.batch.allocation_pool.requested_jobs(args)
    smoke = args.phase == "smoke"
    world = 16 if smoke else 64
    short = args.commit[:7]
    if args.phase == "prepare":
        return _prepare(args, jobs, short)
    root = chain.RUNS / f"soft_chain_kill{world}_{short}"
    library = t0_source = None
    if not smoke:
        table, library, t0_source = _verified_inputs(chain.RUNS / f"soft_chain_kill16_{short}",
                                                     chain.RUNS / f"soft_chain_w64_{short}_t3/report", args.commit)
    chain.batch.NODE_COUNTS["chain"] = chain.batch.CHAIN_PARTS["chain"] = world // 8
    suite = chain.batch.Collection(SimpleNamespace(
        output=root, dry_run=False, jobid=jobs[0], jobs=jobs, nodelist=None, only=("chain",),
        exclude_nodes=args.exclude_nodes, estimate_minutes=(args.estimate_minutes or 20) * (1 if smoke else 3),
        margin_minutes=args.margin_minutes, t0_source=t0_source))
    try:
        if smoke:
            out = chain.fast_paths(suite, None, True)
            suite.step(1, root / "helpers.log", "experiments/e2e_eval/dataset_helpers.py")
            table = _prefix(chain.load_path(out, "smoke", 600, None), 1)
            if len(set(suite.pool["by_node"].values())) > 1:
                chain.cross_job_gpu.probe(suite, root / "gpu")
        _series(suite, table, library, args.commit)
    finally:
        names = ["attempts.json", "source.json", "report", "steps.json", "preflight", *chain.GPU_EVIDENCE]
        for folder in sorted(root.glob("attempt-*")):
            evidence = ["preview.json", "preflight", "run/attempts/0/exit.json", *chain.EVIDENCE]
            evidence.extend(p.relative_to(folder) for p in (folder / "run/attempts/0").glob("node-*.cleanup.json"))
            if not (folder / "run/measurements/events.jsonl").exists():
                evidence.append("run/attempts/0/events")
            names.extend(f"{folder.name}/{name}" for name in evidence)
        chain.package(root, names)
    print("KILL VERIFIED", args.phase, root, flush=True)


if __name__ == "__main__":
    def stop(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    main()
