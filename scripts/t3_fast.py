"""Compute sync14 decision paths for the main chains, T4 scale scan or two-node smoke."""

import argparse
import hashlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.e2e_eval.chain_ablation import (ABLATIONS,
                                                 validate_ablation_event)
from experiments.e2e_eval.config import (CHAIN_SMOKE_MODEL, ENV, MODELS,
                                         RECOVERY_PROBE_ENV, chain_hbm_profile,
                                         digest, layout, rank_mapping,
                                         read_json, write_json)
from experiments.e2e_eval.dp_exposure import validate_dp_sync
from experiments.e2e_eval.faults.gen_sequences import (FROZEN, V2,
                                                       read_sequence,
                                                       resolve_event)
from experiments.e2e_eval.node0_evidence import checked_probe

FORMAL = ("A-11", "A-22", "A-33", "B-11")
WORLD_PATHS = {64: ("A-11-w64", "B-11-w64"), 128: ("A-11-w128", "B-11-w128"), 256: FORMAL}
WORLD_MTTI = {64: 2400, 128: 1200, 256: 600}
SCALE = {f"T4-{world}": world for world in (64, 128, 256)}
ABLATION_BASE = "5358fc663b423f0dee5a85ab2128abdc1b8bc2c0"
ABLATION_PATH = "A-11-w64"


def path_file(root: Path, name: str, mtti: int) -> Path:
    """Find one table relative to the fresh output root."""
    if not (any(name in paths and mtti == WORLD_MTTI[w] for w, paths in WORLD_PATHS.items())
            or ((name == "smoke" or name in SCALE) and mtti == 600)):
        raise ValueError("unknown T3 path")
    pp = 2 if name == "smoke" else 8
    return root / "paths" / f"{name}-pp{pp}-mtti{mtti}-hbm30.6.json"


def _trace(name):
    if name in SCALE:
        # Historical T4 only. Never use v1 physical targets for a chain.
        file = FROZEN / "A-11.json"
        trace = read_sequence(file)
        world = SCALE[name]
        first = dict(trace["events"][0], lost_fraction=1 / world)
        trace.update(sequence_id=name, world_size=world, events=[first])
    else:
        file = V2 / f"{name}.json"
        trace = read_sequence(file)
    return trace, hashlib.sha256(file.read_bytes()).hexdigest()


def _library_path(path):
    if path.is_file():
        return path
    matches = list(path.glob("calibration_*.json"))
    if len(matches) != 1:
        raise ValueError(f"expected exactly one sync14 library under {path}")
    return matches[0]


def load_path(root: Path, name: str, mtti: int, library: Path | None, *, ablation: str | None = None) -> dict:
    """Verify the gate, trace, contents and calibration binding on a stdlib-only host."""
    file = path_file(root, name, mtti)
    summary = read_json(root / "summary.json")
    table = read_json(file)
    if table.get("ablation") != ablation or summary.get("ablation") != ablation:
        raise ValueError("wrong T3 ablation")
    if ablation and (ablation not in ABLATIONS or name != ABLATION_PATH or table["dp_sync"]["commit"] != ABLATION_BASE):
        raise ValueError("ablation requires the original 64-card A chain calibration")
    matches = [r for r in summary["paths"] if r["file"] == file.relative_to(root).as_posix()]
    smoke = name == "smoke"
    if (len(matches) != 1 or not matches[0]["gate_ok"] or matches[0]["digest"] != digest(table)
            or not summary["node0_verified"] or smoke != (library is None)):
        raise ValueError("blocked or altered T3 path")
    calibration = None if smoke else digest(read_json(_library_path(library)))
    trace, sha = _trace(name)
    dims = CHAIN_SMOKE_MODEL if smoke else dict(MODELS["14b"], tp=4, pp=8)
    gbs = 256 if smoke else 1024 if name in SCALE else 4 * trace["world_size"]
    initial = layout(dims, trace["world_size"], gbs=gbs)
    expected = dict(model="14b", world_size=trace["world_size"], sequence_id=name, mtti_s=mtti, budget_gib=30.6, gbs=gbs,
                    global_uniform=True, allow_node0_idle=True, padded_vocab_size=152576,
                    tp=4, pp=dims["pp"], dp=len(initial["replicas"]), layers=dims["layers"],
                    rank_mapping=rank_mapping(initial, trace["world_size"]),
                    sequence_sha256=sha, calibration_digest=calibration,
                    initial_layout=initial)
    if not smoke:
        validate_dp_sync(table["dp_sync"], 256 if name in SCALE else trace["world_size"])
    if digest(table["dp_sync"]) != summary["dp_sync_digest"]:
        raise ValueError("wrong t0 DP calibration")
    profile = chain_hbm_profile(trace["world_size"])
    external = profile["reserve_bytes"]
    if (table.get("recovery_profile") != profile or table["hardware_bytes"] != 68_702_699_520 or table.get("recovery_margin_bytes") != 2**30
            or table.get("recovery_external_bytes") != external
            or table.get("recovery_limit_bytes") != table["hardware_bytes"] - external - 2**30
            or (not smoke and table["provenance"].get("dp_gradient_sync") != "peak_bytes_ring")):
        raise ValueError("regenerate T3 with candidate recovery limits and measured DP sync")
    if any(table.get(k) != v for k, v in expected.items()):
        raise ValueError("wrong T3 calibration, run, or initial layout")
    active = alive = set(range(trace["world_size"]))
    previous = initial
    for original, row in zip(trace["events"], table["events"], strict=True):
        if trace["schema_version"] == 2:
            original = resolve_event(original, active, alive, trace["world_size"])
            if (table.get("fault_stream_version") != 2 or row["zero_copies"] or row["min_copies"] < 1
                    or row["dp"] != len(row["layout"]["replicas"])):
                raise ValueError("invalid v2 stream or missing state")
        victims = set(original["failed_ranks"])
        alive = alive - victims
        target = {r for rep in row["layout"]["replicas"] for stage in rep["stages"] for r in stage["ranks"]}
        if (any(row[k] != v for k, v in original.items()) or 0 in victims or not row["feasible"]
                or set(row["active_victims"]) != active & victims or sorted(target) != row["active_ranks"]
                or not target <= active & alive or row["idle_ranks"] != sorted(alive - target)
                or sum(r["num_microbatches"] for r in row["layout"]["replicas"]) != gbs
                or row["rank_mapping"] != rank_mapping(row["layout"], trace["world_size"])
                or row["predicted_peak_bytes"] > 29.6 * 2**30
                or row["recovery_headroom_bytes"] != (table["hardware_bytes"] - external
                                                      - row["predicted_recovery_peak_bytes"])
                or not 0 < row["predicted_recovery_peak_bytes"] <= table["recovery_limit_bytes"]):
            raise ValueError(f"T3 gate failed at event {original['fault_index']}")
        if smoke and (0 in target or (original["fault_index"] == 1 and row["strategy"] != "global_uniform_repair")):
            raise ValueError("smoke must park rank zero using global repair")
        if ablation:
            validate_ablation_event(ablation, previous, row)
            previous = row["layout"]
        active = target
    return table


def _worker(output, name, mtti, data, verified, dp_record, ablation=None):
    from experiments.e2e_eval import chain_planner as cp

    start = time.monotonic()
    os.environ.update(cp.chain_environment())
    trace, sha = _trace(name)
    smoke = name == "smoke"
    path = cp.replay("14b", 2 if smoke else 8, trace, mtti, cp.BUDGET, data, smoke=smoke,
                     global_uniform=True, dp_sync=dp_record, ablation=ablation)
    path["sequence_sha256"] = sha
    file = path_file(output, name, mtti)
    write_json(file, path)
    row = cp._summary(path, file.relative_to(output).as_posix(), verified)
    row.update(digest=digest(path), elapsed_s=time.monotonic() - start,
               evaluations=sum(e.get("evaluated", 0) for e in path["events"]))
    return row


def _record_infeasible(output: Path, row: dict, ablation: str) -> int | None:
    """Report a rejected ablation before any GPU launch. Keep other T3 errors fatal."""
    if row["gate_ok"] or row["runtime_blocked_events"]:
        return None
    path = read_json(output / row["file"])
    for event in path["events"]:
        index = event["fault_index"]
        if event["feasible"] is False:
            reason = event["stop_reason"]
        elif index in row["recovery_overflow_events"]:
            reason = "recovery_memory"
        elif index in row["low_headroom_events"]:
            reason = "steady_headroom"
        else:
            continue
        write_json(output / "chain_summary.json", dict(
            status="infeasible", phase="preflight", ablation=ablation, sequence_id=path["sequence_id"],
            world_size=64, infeasible_at_event=index, failure_reason=reason, table_sha256=digest(path),
            recovery_limit_bytes=path["recovery_limit_bytes"],
            predicted_recovery_peak_bytes=event.get("predicted_recovery_peak_bytes"),
            recovery_peak_ranks=event.get("recovery_peak_ranks"), total_samples=0, steps=[], faults=[]))
        print("INFEASIBLE", ablation, "event", index, reason, flush=True)
        return index
    return None


def run(output: Path, library: Path | None, node0_verified: Path | None, smoke: bool, *,
        scale: bool = False, dp_sync: Path | None = None, world_size: int = 256, ablation: str | None = None) -> dict:
    """Run the frozen streams for one scale in parallel, using its own t0 bandwidth."""
    from experiments.e2e_eval import chain_planner as cp

    start = time.monotonic()
    if ablation and (ablation not in ABLATIONS or world_size != 64 or smoke or scale):
        raise ValueError("ablation only supports 64-card A-11-w64")
    if not checked_probe(node0_verified):
        raise ValueError("successful node0 probe required")
    dp_record = None
    if smoke:
        if library or dp_sync or scale:
            raise ValueError("smoke uses only scaled priors")
        data, verified, jobs = {}, True, [("smoke", 600)]
    else:
        if not library:
            raise ValueError("sync14 and the successful node0 probe are required")
        data, verified = cp.load_library(_library_path(library)), True
        if data["provenance"].get("cross_layout_sync") != "measured_14b_dp2" or "sync_probe" not in data:
            raise ValueError("expected the fitted sync14 library")
        if not dp_sync:
            raise ValueError("measured t0 DP sync required")
        dp_record = validate_dp_sync(read_json(dp_sync), world_size)
        jobs = [(name, 600) for name in SCALE] if scale else [
            (name, WORLD_MTTI[world_size]) for name in WORLD_PATHS[world_size]]
        if ablation:
            if dp_record["commit"] != ABLATION_BASE:
                raise ValueError("ablation needs 5358fc6 t0")
            jobs = [(ABLATION_PATH, WORLD_MTTI[world_size])]
    output.mkdir(parents=True, exist_ok=False)
    (output / "paths").mkdir()
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    print("T3 workers", len(jobs), "available CPUs", cpus, flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(_worker, output, name, mtti, data, verified, dp_record, ablation) for name, mtti in jobs]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(row["file"], "elapsed_s", row["elapsed_s"], "gate_ok", row["gate_ok"], flush=True)
    rows.sort(key=lambda r: (r["sequence_id"], r["mtti_s"]))
    summary = dict(paths=rows, path_count=len(rows), event_count=sum(r["events"] for r in rows),
                   node0_verified=verified, dp_sync_digest=digest(dp_record), available_cpus=cpus, workers=len(jobs),
                   calibration_digest=digest(data) if data else None, elapsed_s=time.monotonic() - start,
                   gate_ok=all(row["gate_ok"] for row in rows))
    if ablation:
        summary["ablation"] = ablation
        summary["infeasible_at_event"] = _record_infeasible(output, rows[0], ablation)
    write_json(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--node0-verified", type=Path, required=True)
    parser.add_argument("--dp-sync", type=Path, help="t0-14b/dp_sync.json")
    parser.add_argument("--world-size", type=int, choices=WORLD_PATHS, default=256)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--ablation", choices=ABLATIONS)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--scale", action="store_true", help="T4 first A-11 event at 64, 128 and 256 GPUs")
    result = run(**vars(parser.parse_args()))
    if not result["gate_ok"] and not result.get("infeasible_at_event"):
        raise SystemExit("T3 blocked one or more paths. See summary.json.")
