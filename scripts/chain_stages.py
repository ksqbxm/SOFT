"""First phase of the chain protocol. Imported by the allocation controller."""

import json
import math
import statistics
from collections import defaultdict, deque
from pathlib import Path

from experiments.e2e_eval.config import (P3_MODES, ROOT, generate, read_json,
                                         write_json)
from experiments.e2e_eval.node0_evidence import validate_receipt

GIB = 2**30
CPU_ENV = {"ROCR_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": ""}


def memory_report(run: Path) -> dict:
    """Check every P3 commit. Keep startup peaks separate from the 20 training steps."""
    folder = run / "measurements"
    result = read_json(folder / "measurements.json")
    spec = read_json(run / "spec.json")
    pp = P3_MODES[spec["mode"]]
    t0 = spec["mode"] == "t0-14b"
    if (result["status"] != "ok" or result["config_id"] != spec["config_id"]
            or result["overlap_grad_reduce"] is not False):
        raise ValueError(f"incomplete or mismatched P3 run {run}")
    devices, ready, steps = {}, {}, defaultdict(dict)
    with (folder / "events.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            kind, rank = event["event"], event["rank"]
            if kind not in ("runtime", "train_ready", "commit"):
                continue
            if not 0 <= rank < 256 or event["attempt"] != 0:
                raise ValueError("unexpected P3 rank or attempt")
            if kind == "commit":
                i = event["iteration"]
                if (i in steps[rank] or event["skipped"] or event["recovery"]
                        or event["consumed_samples"] != i * 128):
                    raise ValueError(f"invalid P3 commit rank {rank} step {i}")
                steps[rank][i] = event
            else:
                target = devices if kind == "runtime" else ready
                if rank in target:
                    raise ValueError(f"duplicate {kind} for rank {rank}")
                target[rank] = event
    cards = []
    for rank in range(256):
        if rank not in devices or rank not in ready or set(steps[rank]) != set(range(1, 21)):
            raise ValueError(f"missing P3 evidence rank {rank}")
        device, setup = devices[rank], ready[rank]
        if device["physical_rank"] != rank or device["local_device"] != rank % 8:
            raise ValueError(f"wrong P3 mapping rank {rank}")
        capacity = device["memory_bytes"]
        allocated = reserved = 0
        for i in range(1, 21):
            commit = steps[rank][i]
            if t0:
                start, end = commit["interval_start_s"], commit["interval_end_s"]
                if (not math.isfinite(start) or not math.isfinite(end) or end <= start
                        or not math.isclose(end - start, commit["commit_interval_s"])
                        or (i > 1 and start != steps[rank][i - 1]["interval_end_s"])):
                    raise ValueError(f"invalid T0 interval rank {rank} step {i}")
            a, r = commit["peak_allocated_bytes"], commit["peak_reserved_bytes"]
            if not (0 < a <= r <= capacity and a >= allocated and r >= reserved):
                raise ValueError(f"invalid P3 peak rank {rank} step {i}")
            allocated, reserved = a, r
        cards.append(dict(
            rank=rank, node_index=rank // 8, local_gpu=rank % 8, hostname=device["hostname"],
            setup_peak_allocated_bytes=setup["setup_peak_allocated_bytes"],
            setup_peak_reserved_bytes=setup["setup_peak_reserved_bytes"],
            peak_allocated_bytes=allocated, peak_reserved_bytes=reserved, capacity_bytes=capacity,
            headroom_30_6_gib=30.6 - allocated / GIB, headroom_36_gib=36 - allocated / GIB,
            capacity_minus_allocated_bytes=capacity - allocated,
            capacity_minus_reserved_bytes=capacity - reserved,
        ))
    peak = max(cards, key=lambda c: c["peak_allocated_bytes"])
    report = dict(status="ok", model="14b" if t0 else "32b", tp=8, pp=pp, dp=32 // pp, gbs=128,
                  microbatches=4 * pp, steps=20, samples=2560, config_id=spec["config_id"],
                  peak_rank=peak["rank"], peak_allocated_bytes=peak["peak_allocated_bytes"],
                  peak_reserved_bytes=max(c["peak_reserved_bytes"] for c in cards),
                  headroom_30_6_gib=peak["headroom_30_6_gib"], headroom_36_gib=peak["headroom_36_gib"],
                  cards=cards)
    if t0:
        rows = [steps[0][i] for i in range(1, 21)]
        times = [c["commit_interval_s"] for c in rows]
        median = statistics.median(times)
        cv = statistics.pstdev(times) / statistics.mean(times)
        report.update(clock="rank0_perf_counter_s", median_s=median, cv=cv, cv_percent=100 * cv,
                      samples_per_s=128 / median, seq_length=2048, micro_batch_size=1,
                      peak_reserved_rank=max(cards, key=lambda c: c["peak_reserved_bytes"])["rank"],
                      intervals=[dict(iteration=c["iteration"], start_s=c["interval_start_s"],
                                      end_s=c["interval_end_s"], duration_s=c["commit_interval_s"],
                                      samples=128, commit_wall_ns=c["wall_ns"]) for c in rows])
        for card in cards:
            card["reserved_headroom_30_6_gib"] = 30.6 - card["peak_reserved_bytes"] / GIB
            card["reserved_headroom_36_gib"] = 36 - card["peak_reserved_bytes"] / GIB
        print("T0 median seconds", median, "CV percent", 100 * cv, flush=True)
    write_json(folder / ("t0.json" if t0 else "p3_memory.json"), report)
    return report


def failure_excerpt(base: Path) -> None:
    """Export bounded failure evidence while retaining full logs on the server."""
    tails = []
    for path in sorted(base.rglob("*.log")):
        if path.is_symlink():
            continue
        with path.open(encoding="utf-8", errors="replace") as log:
            tail = "".join(deque(log, 60))[-8192:]
        if any(t in tail.lower() for t in ("out of memory", "traceback", "exception", "error", "failed")):
            priority = 0 if "out of memory" in tail.lower() else 1 if "traceback" in tail.lower() else 2
            tails.append((priority, str(path.relative_to(base)), tail))
    write_json(base / "failure_excerpt.json", [{"log": name, "tail": tail}
                                                for _, name, tail in sorted(tails)[:8]])


def collect(suite, part: str) -> None:
    """Run one separately archived probe, CPU export or no-fault feasibility check."""
    out = suite.root / part
    if part == "node0-check":
        proof = out / "roundtrip.json"
        suite.step(2, out / "agent.log", "torchrun", "scripts/check_node0_agent.py", proof,
                   env=CPU_ENV, timeout=300)
        if not suite.dry:
            # step returns only after verifying both container exits and the released listener.
            evidence = dict(read_json(proof), cleanup_verified=True)
            validate_receipt(evidence)
            write_json(out / "verified.json", evidence, fsync=True)
    elif part in ("p3-cpu", "t3-14b"):
        formal = part == "t3-14b"
        extra = ("--library", suite.library, "--node0-verified", suite.node0) if formal else ()
        suite.step(1, out / "planner.log", "-m", "experiments.e2e_eval.chain_planner",
                   "--model", "14b" if formal else "32b", "--faults", ROOT / "experiments/e2e_eval/faults",
                   "--output", out / "report", *extra, env=CPU_ENV, timeout=10800 if formal else 3600)
        if not suite.dry:
            result = read_json(out / "report/summary.json")
            if len(result["paths"]) != (40 if formal else 2) or (formal and not result["gate_ok"]):
                raise ValueError(f"check {out}/report/summary.json")
    elif part in P3_MODES:
        import launcher

        model = "14b" if part == "t0-14b" else "32b"
        manifest = generate(out, 256, 1, part, models=(model,), cases=("no_fault",),
                            calibration_mode="build", reference_mtti_s=600, index_cache_policy=suite.index_cache_policy)
        path, = map(Path, read_json(manifest)["runs"])
        result = launcher.run_spec(path, suite.job, ",".join(suite.nodes[:32]), dry_run=suite.dry)
        suite.plan.append(dict(spec=str(path), result=result))
        if not suite.dry:
            if result["status"] != "ok":
                raise ValueError(str(result))
            summary = memory_report(Path(result["run_dir"]))
            print(part, "peak rank", summary["peak_rank"], "GiB", summary["peak_allocated_bytes"] / GIB)
    else:
        raise ValueError(part)
