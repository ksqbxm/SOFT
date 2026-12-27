"""Compute sync14 decision paths for the main chains, T4 scale scan or two-node smoke."""

import argparse
import hashlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.e2e_eval.config import (CHAIN_SMOKE_MODEL, CONTROL_PATH, ENV,
                                         MODELS, RECOVERY_PROBE_ENV,
                                         chain_hbm_profile, digest, layout,
                                         rank_mapping, read_json, write_json)
from experiments.e2e_eval.dp_exposure import validate_dp_sync
from experiments.e2e_eval.faults.gen_sequences import (BURST_NAMES,
                                                       BURST_SHA256,
                                                       BURST_V3_SHA256, BURSTS,
                                                       FROZEN, V2, burst_cases,
                                                       burst_trace,
                                                       read_sequence,
                                                       resolve_event)
from experiments.e2e_eval.node0_evidence import checked_probe

FORMAL = ("A-11", "A-22", "A-33", "B-11")
WORLD_PATHS = {64: ("A-11-w64", "B-11-w64"), 128: ("A-11-w128", "B-11-w128"), 256: FORMAL}
WORLD_MTTI = {64: 2400, 128: 1200, 256: 600}
SCALE = {f"T4-{world}": world for world in (64, 128, 256)}


def path_file(root: Path, name: str, mtti: int) -> Path:
    """Find one table relative to the fresh output root."""
    if not (any(name in paths and mtti == WORLD_MTTI[w] for w, paths in WORLD_PATHS.items())
            or (name in BURST_NAMES and any(seconds == mtti and name in burst_cases(w)
                                            for w, seconds in WORLD_MTTI.items()))
            or ((name == "smoke" or name in SCALE) and mtti == 600)):
        raise ValueError("unknown T3 path")
    pp = 2 if name == "smoke" else 8
    return root / "paths" / f"{name}-pp{pp}-mtti{mtti}-hbm30.6.json"


def _trace(name):
    if name in BURST_NAMES:
        raise ValueError("physical bursts require an explicit model")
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


def _case(name, mtti, model, burst_case=None):
    if burst_case is not None:
        if name != burst_case or mtti not in WORLD_MTTI.values():
            raise ValueError("wrong burst case or MTTI")
        world = next(w for w, seconds in WORLD_MTTI.items() if seconds == mtti)
        return burst_trace(world, model, burst_case), BURST_V3_SHA256
    if name not in BURST_NAMES:
        return _trace(name)
    world = next((w for w, case in BURSTS.items() if name == case), None)
    if world is None or mtti != WORLD_MTTI[world]:
        raise ValueError("wrong burst MTTI or missing --burst-case")
    return burst_trace(world, model), BURST_SHA256


def _library_path(path):
    if path.is_file():
        return path
    matches = list(path.glob("calibration_*.json"))
    if len(matches) != 1:
        raise ValueError(f"expected exactly one sync library under {path}")
    return matches[0]


def load_path(root: Path, name: str, mtti: int, library: Path | None, *, burst_case: str | None = None) -> dict:
    """Verify the gate, trace, contents and calibration binding on a stdlib-only host."""
    file = path_file(root, name, mtti)
    summary = read_json(root / "summary.json")
    table = read_json(file)
    matches = [r for r in summary["paths"] if r["file"] == file.relative_to(root).as_posix()]
    smoke = name == "smoke"
    if (len(matches) != 1 or not matches[0]["gate_ok"] or matches[0]["digest"] != digest(table)
            or not summary["node0_verified"] or smoke != (library is None)):
        raise ValueError("blocked or altered T3 path")
    data = None if smoke else read_json(_library_path(library))
    calibration = None if smoke else digest(data)
    model = table["model"]
    if model != "14b" and (name not in (*CONTROL_PATH.values(), *BURST_NAMES) or data.get("model_name") != model):
        raise ValueError("wrong model control path or calibration")
    trace, sha = _case(name, mtti, model, burst_case)
    retries = [e["fault_index"] for e in table["events"] if "rejected_before_headroom" in e]
    if retries != table.get("memory_feasible_events", []):
        raise ValueError("inconsistent memory-feasible event markers")
    if retries:
        original = read_json(root / "original" / file.name)
        if (model != "32b" or name not in CONTROL_PATH.values()
                or digest(original) != table["original_table_digest"]
                or any(e["rejected_before_headroom"]["predicted_peak_bytes"] <= 29.6 * 2**30
                       for e in table["events"] if "rejected_before_headroom" in e)):
            raise ValueError("invalid memory-feasible comparison")
    dims = CHAIN_SMOKE_MODEL if smoke else dict(MODELS[model], tp=4, pp=8)
    gbs = 256 if smoke else 1024 if name in SCALE else 4 * trace["world_size"]
    initial = layout(dims, trace["world_size"], gbs=gbs)
    expected = dict(model=model, world_size=trace["world_size"], sequence_id=name, mtti_s=mtti, budget_gib=30.6, gbs=gbs,
                    global_uniform=True, allow_node0_idle=True, padded_vocab_size=152576,
                    tp=4, pp=dims["pp"], dp=len(initial["replicas"]), layers=dims["layers"],
                    rank_mapping=rank_mapping(initial, trace["world_size"]),
                    sequence_sha256=sha, calibration_digest=calibration,
                    initial_layout=initial)
    if not smoke:
        validate_dp_sync(table["dp_sync"], 256 if name in SCALE else trace["world_size"], model=model)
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
    for original, row in zip(trace["events"], table["events"], strict=True):
        if trace["schema_version"] in (2, 3):
            original = resolve_event(original, active, alive, trace["world_size"], burst=trace["schema_version"] == 3)
            if (table.get("fault_stream_version") != trace["schema_version"] or row["zero_copies"] or row["min_copies"] < 1
                    or row["dp"] != len(row["layout"]["replicas"])):
                raise ValueError("invalid fault stream or missing state")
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
        active = target
    return table


def _worker(output, name, mtti, data, verified, dp_record, memory_feasible=False, burst_case=None):
    from experiments.e2e_eval import chain_planner as cp

    start = time.monotonic()
    os.environ.update({key: "0" for key in RECOVERY_PROBE_ENV}, LOCAL_WORLD_SIZE="8",
                      NU_DISABLE_SPLIT_GROUP=ENV["NU_DISABLE_SPLIT_GROUP"], TORCH_COMPILE_DISABLE="1")
    smoke = name == "smoke"
    model = (dp_record or {}).get("model", "14b")
    trace, sha = _case(name, mtti, model, burst_case)
    path = cp.replay(model, 2 if smoke else 8, trace, mtti, cp.BUDGET, data, smoke=smoke,
                     global_uniform=True, dp_sync=dp_record)
    path["sequence_sha256"] = sha
    file = path_file(output, name, mtti)
    if memory_feasible:
        native = cp._summary(path, "original/" + file.name, verified)
        if native["low_headroom_events"]:
            write_json(output / native["file"], path)
            write_json(output / "original/summary.json", dict(native, digest=digest(path)))
            retry = cp.replay(model, 8, trace, mtti, cp.BUDGET, data, global_uniform=True,
                              dp_sync=dp_record, memory_feasible=True)
            retry.update(sequence_sha256=sha, original_table_digest=digest(path))
            path = retry
    write_json(file, path)
    row = cp._summary(path, file.relative_to(output).as_posix(), verified)
    if memory_feasible:
        row.update(memory_feasible=bool(path.get("memory_feasible_events")),
                   memory_feasible_events=path.get("memory_feasible_events", []))
    row.update(digest=digest(path), elapsed_s=time.monotonic() - start,
               evaluations=sum(e.get("evaluated", 0) for e in path["events"]))
    return row


def run(output: Path, library: Path | None, node0_verified: Path | None, smoke: bool, *,
        scale: bool = False, burst: bool = False, dp_sync: Path | None = None, world_size: int = 256, model: str = "14b",
        memory_feasible: bool = False, burst_case: str | None = None) -> dict:
    """Run the frozen streams for one scale in parallel, using its own t0 bandwidth."""
    from experiments.e2e_eval import chain_planner as cp

    start = time.monotonic()
    if not checked_probe(node0_verified):
        raise ValueError("successful node0 probe required")
    if burst_case is not None:
        if burst:
            raise ValueError("select a single burst mode")
        burst_trace(world_size, model, burst_case)
        burst = True
    if burst and (scale or smoke):
        raise ValueError("burst cannot be combined with smoke or T4")
    if memory_feasible and (model != "32b" or burst or smoke or scale):
        raise ValueError("--memory-feasible applies only to standard 32B A-11")
    if not burst and model != "14b" and (world_size not in CONTROL_PATH or smoke or scale):
        raise ValueError("model controls require an A-11 chain")
    dp_record = None
    if smoke:
        if library or dp_sync or scale:
            raise ValueError("smoke uses only scaled priors")
        data, verified, jobs = {}, True, [("smoke", 600)]
    else:
        if not library:
            raise ValueError("DP2 sync calibration and the successful node0 probe are required")
        data, verified = cp.load_library(_library_path(library), model=model), True
        if data["provenance"].get("cross_layout_sync") != f"measured_{model}_dp2" or "sync_probe" not in data:
            label = "sync14" if model == "14b" else f"sync{model}"
            raise ValueError(f"expected the fitted {label} library")
        if not dp_sync:
            raise ValueError("measured t0 DP sync required")
        dp_record = validate_dp_sync(read_json(dp_sync), world_size, model=model)
        names = WORLD_PATHS[world_size] if model == "14b" else (CONTROL_PATH[world_size],)
        if burst:
            names = (burst_case or BURSTS[world_size],)
        jobs = [(name, 600) for name in SCALE] if scale else [
            (name, WORLD_MTTI[world_size]) for name in names]
    output.mkdir(parents=True, exist_ok=False)
    (output / "paths").mkdir()
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    print("T3 workers", len(jobs), "available CPUs", cpus, flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(_worker, output, name, mtti, data, verified, dp_record, memory_feasible, burst_case)
                   for name, mtti in jobs]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(row["file"], "elapsed_s", row["elapsed_s"], "gate_ok", row["gate_ok"], flush=True)
    rows.sort(key=lambda r: (r["sequence_id"], r["mtti_s"]))
    summary = dict(paths=rows, path_count=len(rows), event_count=sum(r["events"] for r in rows),
                   node0_verified=verified, dp_sync_digest=digest(dp_record), available_cpus=cpus, workers=len(jobs),
                   calibration_digest=digest(data) if data else None, elapsed_s=time.monotonic() - start,
                   gate_ok=all(row["gate_ok"] for row in rows))
    write_json(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--node0-verified", type=Path, required=True)
    parser.add_argument("--model", choices=("8b", "14b", "32b"), default="14b")
    parser.add_argument("--memory-feasible", action="store_true", help="retain native 32B table and retry blocked steady headroom")
    parser.add_argument("--dp-sync", type=Path, help="matching t0 DP measurement")
    parser.add_argument("--world-size", type=int, choices=WORLD_PATHS, default=256)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--burst", action="store_true", help="one registered 12.5% node loss")
    modes.add_argument("--burst-case", choices=BURST_NAMES, help="one scale-specific paper-burst-v3 case")
    modes.add_argument("--scale", action="store_true", help="T4 first A-11 event at 64, 128 and 256 GPUs")
    result = run(**vars(parser.parse_args()))
    if not result["gate_ok"]:
        raise SystemExit("T3 blocked one or more paths. See summary.json.")
