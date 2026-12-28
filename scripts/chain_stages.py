"""First phase of the chain protocol. Imported by the allocation controller."""

import hashlib
import json
import math
from collections import defaultdict, deque
from pathlib import Path

from experiments.e2e_eval.chain_report import _peaks, _step, _windows
from experiments.e2e_eval.config import (
    CHAIN_NO_FAULT,
    DENSE_GPT,
    P3_MODES,
    ROOT,
    T0_MODELS,
    chain_model,
    digest,
    generate,
    read_json,
    run_window,
    vocabulary,
    write_json,
)
from experiments.e2e_eval.dp_exposure import calibrate_dp
from experiments.e2e_eval.node0_evidence import validate_receipt

GIB = 2**30
CPU_ENV = {"ROCR_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": ""}


def _no_fault_report(run, spec, report, steps):
    provenance = read_json(run / "provenance.json")
    source = provenance["source"]
    if "placement" in provenance:
        report["placement"] = provenance["placement"]
    contract = spec["contract"]
    if (source["dirty"] or contract["padded_vocab_size"] != vocabulary(report["model"])
            or digest(contract) != spec["execution_contract_digest"]):
        raise ValueError("unverified t0 execution contract or dirty source")
    receipt = read_json(run / "shared_samples.json")
    world, gbs = spec["world_size"], spec["gbs"]
    commits = {i: {r: steps[r][i] for r in range(world)} for i in range(1, spec["train_iters"] + 1)}
    intervals = []
    for i, group in commits.items():
        step = _step(i, group, set(range(world)), gbs, receipt["batch_sha256"], 0, contract["initial_layout"], contract["padded_vocab_size"])
        if not all(math.isfinite(v) for v in step["loss_by_rank"].values()):
            raise ValueError(f"nonfinite loss at step {i}")
        step.update(commit_wall_ns=group[0]["wall_ns"], learning_rate=group[0]["learning_rate"],
                    active_count=world, idle_count=0)
        intervals.append(step)
    windows = _windows(intervals, gbs)
    for key, first in (("all", 1), ("from_2", 2), ("from_4", 4)):
        windows[key]["peak"] = _peaks(row for i, group in commits.items() if i >= first for row in group.values())
    steady = windows["from_4"]
    report.update(clock="rank0_perf_counter_s", intervals=intervals, windows=windows, steady_window="from_4",
                  median_s=steady["median_s"], cv=steady["cv"], cv_percent=100 * steady["cv"],
                  samples_per_s=steady["samples_per_s"], seq_length=2048, micro_batch_size=1,
                  peak_reserved_rank=windows["all"]["peak"]["reserved_rank"],
                  commit=source["commit"], cache_sha256=receipt["cache_sha256"],
                  execution_contract_digest=digest(contract))
    for card in report["cards"]:
        card["reserved_headroom_30_6_gib"] = 30.6 - card["peak_reserved_bytes"] / GIB
        card["reserved_headroom_36_gib"] = 36 - card["peak_reserved_bytes"] / GIB
    if spec["mode"] in ("reference-14b", "loss116-14b"):
        return
    if "supplement_case" in spec:
        from experiments.e2e_eval.supplement_soft import calibrate_supplement_dp

        report["dp_sync"] = calibrate_supplement_dp(spec, report, commits)
        return
    sync = calibrate_dp(commits, world, model=report["model"], tp=report["tp"], pp=report["pp"], commit=source["commit"],
                        cache_sha256=receipt["cache_sha256"],
                        rank_mapping=contract["rank_mapping"], execution_contract_digest=digest(contract))
    report["dp_sync"] = sync
    print("T0 seconds 2..20", windows["from_2"]["median_s"], "4..20", steady["median_s"],
          "steady CV percent", 100 * steady["cv"], f"DP{sync['dp']} exposed seconds", sync["exposed_s"], flush=True)
    if report["model"] != "14b":
        return
    # sync14's homogeneous DP2 control has different shard sizes and is a check only.
    old_predicted = 3694469120 / sync["bandwidth_bytes_per_s"]
    old_observed = 0.27553723144531284
    report.update(sync14_dp2_check=dict(
        max_grad_bytes=3694469120, predicted_s=old_predicted, observed_s=old_observed,
        relative_error=old_predicted / old_observed - 1))


def _publish_t0(out, spec, report):
    """Package an independently verifiable calibration and M1 reference."""
    sync = report["dp_sync"]
    reference = report["windows"]["from_2"]
    median = reference["median_s"]
    m1 = dict(window=list(range(2, 21)), median_s=median, cv=reference["cv"],
              lower_s=.95 * median, upper_s=1.05 * median, workload_id=spec["workload_id"],
              execution_contract_digest=sync["execution_contract_digest"], cache_sha256=sync["cache_sha256"],
              commit=sync["commit"], padded_vocab_size=sync["padded_vocab_size"])
    artifacts = {"t0.json": report, "m1.json": m1, "dp_sync.json": sync,
                 "layout.json": spec["contract"]["initial_layout"], "rank_mapping.json": sync["rank_mapping"]}
    _publish(out, artifacts)


def _publish(out, artifacts):
    with (out / "SHA256SUMS").open("x", encoding="ascii", newline="\n") as stream:
        for name, data in artifacts.items():
            path = out / name
            write_json(path, data)
            print(hashlib.sha256(path.read_bytes()).hexdigest(), name, sep="  ", file=stream)


def memory_report(run: Path) -> dict:
    """Check all no-fault commits, keeping setup peaks separate from training."""
    folder = run / "measurements"
    result = read_json(folder / "measurements.json")
    spec = read_json(run / "spec.json")
    pp = P3_MODES[spec["mode"]]
    shared = spec["mode"] in CHAIN_NO_FAULT
    world, count = spec["world_size"], spec["train_iters"]
    model = T0_MODELS.get(spec["mode"], "14b" if shared else "32b")
    if model in DENSE_GPT:
        tp, pp, gbs = spec["model"]["tp"], spec["model"]["pp"], 4 * world
    elif "supplement_case" in spec:
        tp, pp = spec["model"]["tp"], spec["model"]["pp"]
        gbs = 128 * (world // (tp * pp))
    else:
        tp, gbs = (chain_model(model, world)["tp"], 4 * world) if shared else (8, 128)
    dp = world // (tp * pp)
    _, expected_count, _ = run_window(spec["mode"], "no_fault", world)
    if spec["gbs"] != gbs or count != expected_count:
        raise ValueError("wrong no-fault global batch size or run length")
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
            if not 0 <= rank < world or event["attempt"] != 0:
                raise ValueError("unexpected P3 rank or attempt")
            if kind == "commit":
                i = event["iteration"]
                if (i in steps[rank] or event["skipped"] or event["recovery"]
                        or event["consumed_samples"] != i * gbs):
                    raise ValueError(f"invalid P3 commit rank {rank} step {i}")
                steps[rank][i] = event
            else:
                target = devices if kind == "runtime" else ready
                if rank in target:
                    raise ValueError(f"duplicate {kind} for rank {rank}")
                target[rank] = event
    cards = []
    for rank in range(world):
        if rank not in devices or rank not in ready or set(steps[rank]) != set(range(1, count + 1)):
            raise ValueError(f"missing P3 evidence rank {rank}")
        device, setup = devices[rank], ready[rank]
        if device["physical_rank"] != rank or device["local_device"] != rank % 8:
            raise ValueError(f"wrong P3 mapping rank {rank}")
        capacity = device["memory_bytes"]
        allocated = reserved = 0
        for i in range(1, count + 1):
            commit = steps[rank][i]
            if shared:
                start, end = commit["interval_start_s"], commit["interval_end_s"]
                if (commit.get("rank_location") != spec["contract"]["rank_mapping"][rank]
                        or commit.get("padded_vocab_size") != vocabulary(model)):
                    raise ValueError(f"invalid T0 rank mapping or vocab rank {rank} step {i}")
                if (not math.isfinite(start) or not math.isfinite(end) or end <= start
                        or not math.isclose(end - start, commit["commit_interval_s"])
                        or (i > 1 and start != steps[rank][i - 1]["interval_end_s"])):
                    raise ValueError(f"invalid T0 interval rank {rank} step {i}")
            a, r = commit["peak_allocated_bytes"], commit["peak_reserved_bytes"]
            if not 0 < a <= r <= capacity or not shared and (a < allocated or r < reserved):
                raise ValueError(f"invalid P3 peak rank {rank} step {i}")
            allocated, reserved = max(a, allocated), max(r, reserved)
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
    report = dict(status="ok", model=model, tp=tp, pp=pp, dp=dp, gbs=gbs,
                  microbatches=gbs // dp, world_size=world, steps=count, samples=count * gbs, config_id=spec["config_id"],
                  peak_rank=peak["rank"], peak_allocated_bytes=peak["peak_allocated_bytes"],
                  peak_reserved_bytes=max(c["peak_reserved_bytes"] for c in cards),
                  headroom_30_6_gib=peak["headroom_30_6_gib"], headroom_36_gib=peak["headroom_36_gib"],
                  cards=cards)
    if shared:
        _no_fault_report(run, spec, report, steps)
    filename = "reference.json" if spec["mode"] in ("reference-14b", "loss116-14b") else "t0.json" if shared else "p3_memory.json"
    write_json(folder / filename, report)
    return report


def failure_excerpt(base: Path) -> None:
    """Export bounded failure evidence while retaining full logs on the server."""
    tails = []
    for path in sorted(base.rglob("*.log")):
        if path.is_symlink():
            continue
        # A late teardown or low-rank peer traceback must not displace the primary RCCL failure.
        lines = deque(maxlen=60)
        with path.open(encoding="utf-8", errors="replace") as log:
            for line in log:
                lines.append(line)
                lower = line.lower()
                if (("ib_plugin.c:" in lower and " -> 6" in lower)
                        or any(t in lower for t in ("failed to cuda calloc", "ncclunhandledcudaerror",
                                                    "unhandled cuda error", "out of memory"))):
                    break
        tail = "".join(lines)[-8192:]
        message = tail.lower()
        if "failed to cuda calloc" in message or "out of memory" in message:
            priority = 0
        elif "ncclunhandledcudaerror" in message or "unhandled cuda error" in message:
            priority = 1
        elif "ib_plugin.c:" in message and " -> 6" in message:
            priority = 2
        elif any(t in message for t in ("traceback", "exception", "error", "failed")):
            priority = 3 if "traceback" in message else 4
        else:
            continue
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

        model = T0_MODELS.get(part, "14b" if part in CHAIN_NO_FAULT else "32b")
        world = suite.world_size if part in CHAIN_NO_FAULT else 256
        manifest = generate(out, world, 1, part, models=(model,), methods=("soft",), cases=("no_fault",),
                            calibration_mode="build", reference_mtti_s=600, index_cache_policy=suite.index_cache_policy, topology=getattr(suite, "topology", None))
        path, = map(Path, read_json(manifest)["runs"])
        result = launcher.run_spec(path, suite.job, ",".join(suite.nodes[:world // 8]), dry_run=suite.dry,
                                   pool=getattr(suite, "pool", None))
        suite.plan.append(dict(spec=str(path), result=result))
        if not suite.dry:
            if result["status"] != "ok":
                raise ValueError(str(result))
            summary = memory_report(Path(result["run_dir"]))
            if part in T0_MODELS:
                _publish_t0(out, read_json(path), summary)
            elif part in ("reference-14b", "loss116-14b"):
                _publish(out, {"reference.json": summary})
            print(part, "peak rank", summary["peak_rank"], "GiB", summary["peak_allocated_bytes"] / GIB)
    else:
        raise ValueError(part)
