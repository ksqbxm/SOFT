"""Compute sync14 decision paths for the main chains, T4 scale scan or two-node smoke."""

import argparse
import hashlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.e2e_eval.config import (ENV, MODELS, RECOVERY_PROBE_ENV,
                                         digest, layout, read_json, write_json)
from experiments.e2e_eval.faults.gen_sequences import FROZEN, read_sequence
from experiments.e2e_eval.node0_evidence import checked_probe

FORMAL = ("A-11", "A-22", "A-33", "B-11")
MTTIS = (600, 1200)
SCALE = {f"T4-{world}": world for world in (64, 128, 256)}


def path_file(root: Path, name: str, mtti: int) -> Path:
    """Find one table relative to the fresh output root."""
    if not ((name in FORMAL and mtti in MTTIS) or ((name == "smoke" or name in SCALE) and mtti == 600)):
        raise ValueError("unknown T3 path")
    pp = 2 if name == "smoke" else 4
    return root / "paths" / f"{name}-pp{pp}-mtti{mtti}-hbm30.6.json"


def _trace(name):
    if name != "smoke":
        file = FROZEN / ("A-11.json" if name in SCALE else f"{name}.json")
        trace = read_sequence(file)
        if name in SCALE:
            # Bind every scale to the same frozen input. Only the loss denominator changes.
            world = SCALE[name]
            first = dict(trace["events"][0], lost_fraction=1 / world)
            trace.update(sequence_id=name, world_size=world, events=[first])
        return trace, hashlib.sha256(file.read_bytes()).hexdigest()
    # Separate from the cross-system 256-card traces. Both losses hit live ranks on node one.
    trace = dict(sequence_id=name, world_size=16, gpus_per_node=8, repair=False, events=[
        dict(fault_index=i, kind="single_gpu", failed_ranks=[rank], offset=offset,
             positions=[dict(node_index=1, local_gpu=rank % 8)], cumulative_lost=i, lost_fraction=i / 16)
        for i, (rank, offset) in enumerate(((13, .25), (10, .6)), 1)
    ])
    return trace, digest(trace)


def _library_path(path):
    if path.is_file():
        return path
    matches = list(path.glob("calibration_*.json"))
    if len(matches) != 1:
        raise ValueError(f"expected exactly one sync14 library under {path}")
    return matches[0]


def load_path(root: Path, name: str, mtti: int, library: Path | None) -> dict:
    """Verify the gate, trace, contents and calibration binding on a stdlib-only host."""
    file = path_file(root, name, mtti)
    summary = read_json(root / "summary.json")
    table = read_json(file)
    matches = [r for r in summary["paths"] if r["file"] == file.relative_to(root).as_posix()]
    smoke = name == "smoke"
    if (len(matches) != 1 or not matches[0]["gate_ok"] or matches[0]["digest"] != digest(table)
            or (not smoke and not summary["node0_verified"]) or smoke != (library is None)):
        raise ValueError("blocked or altered T3 path")
    calibration = None if smoke else digest(read_json(_library_path(library)))
    trace, sha = _trace(name)
    dims = dict(MODELS["14b"], layers=8, tp=4, pp=2) if smoke else dict(MODELS["14b"], tp=8, pp=4)
    expected = dict(model="14b", sequence_id=name, mtti_s=mtti, budget_gib=30.6, gbs=128,
                    sequence_sha256=sha, calibration_digest=calibration,
                    initial_layout=layout(dims, trace["world_size"], gbs=128))
    if (table.get("recovery_margin_bytes") != 2**30
            or table.get("recovery_limit_bytes") != table["hardware_bytes"] - 2**30
            or (not smoke and table["provenance"].get("dp_gradient_sync") != "measured_dp2_constant")):
        raise ValueError("regenerate T3 with candidate recovery limits and measured DP sync")
    if any(table.get(k) != v for k, v in expected.items()):
        raise ValueError("wrong T3 calibration, run, or initial layout")
    active = alive = set(range(trace["world_size"]))
    for original, row in zip(trace["events"], table["events"], strict=True):
        victims = set(original["failed_ranks"])
        alive = alive - victims
        target = {r for rep in row["layout"]["replicas"] for stage in rep["stages"] for r in stage["ranks"]}
        if (any(row[k] != v for k, v in original.items()) or 0 in victims or not row["feasible"]
                or set(row["active_victims"]) != active & victims or sorted(target) != row["active_ranks"]
                or not target <= active & alive or row["idle_ranks"] != sorted(alive - target)
                or sum(r["num_microbatches"] for r in row["layout"]["replicas"]) != 128
                or row["predicted_peak_bytes"] > 29.6 * 2**30
                or row["recovery_headroom_bytes"] != table["hardware_bytes"] - row["predicted_recovery_peak_bytes"]
                or not 0 < row["predicted_recovery_peak_bytes"] <= table["recovery_limit_bytes"]):
            raise ValueError(f"T3 gate failed at event {original['fault_index']}")
        active = target
    return table


def _worker(output, name, mtti, data, verified):
    from experiments.e2e_eval import chain_planner as cp

    start = time.monotonic()
    os.environ.update({key: "0" for key in RECOVERY_PROBE_ENV}, LOCAL_WORLD_SIZE="8",
                      NU_DISABLE_SPLIT_GROUP=ENV["NU_DISABLE_SPLIT_GROUP"], TORCH_COMPILE_DISABLE="1")
    trace, sha = _trace(name)
    smoke = name == "smoke"
    path = cp.replay("14b", 2 if smoke else 4, trace, mtti, cp.BUDGET, data, smoke=smoke)
    path["sequence_sha256"] = sha
    file = path_file(output, name, mtti)
    write_json(file, path)
    row = cp._summary(path, file.relative_to(output).as_posix(), verified)
    row.update(digest=digest(path), elapsed_s=time.monotonic() - start,
               evaluations=sum(e.get("evaluated", 0) for e in path["events"]))
    return row


def run(output: Path, library: Path | None, node0_verified: Path | None, smoke: bool, *, scale: bool = False) -> dict:
    """Retain per-path evidence and compare 1200 s against 600 s without serializing the search."""
    from experiments.e2e_eval import chain_planner as cp

    start = time.monotonic()
    if smoke:
        if library or node0_verified or scale:
            raise ValueError("smoke uses only scaled priors and node-one physical faults")
        data, verified, jobs = {}, False, [("smoke", 600)]
    else:
        if not library or not checked_probe(node0_verified):
            raise ValueError("sync14 and the successful node0 probe are required")
        data, verified = cp.load_library(_library_path(library)), True
        if data["provenance"].get("cross_layout_sync") != "measured_14b_dp2" or "sync_probe" not in data:
            raise ValueError("expected the fitted sync14 library")
        jobs = [(name, 600) for name in SCALE] if scale else [(name, mtti) for name in FORMAL for mtti in MTTIS]
    output.mkdir(parents=True, exist_ok=False)
    (output / "paths").mkdir()
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    print("T3 workers", len(jobs), "available CPUs", cpus, flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(_worker, output, name, mtti, data, verified) for name, mtti in jobs]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(row["file"], "elapsed_s", row["elapsed_s"], "gate_ok", row["gate_ok"], flush=True)
    rows.sort(key=lambda r: (r["sequence_id"], r["mtti_s"]))
    comparisons = []
    if not smoke and not scale:
        for name in FORMAL:
            ref, other = [read_json(path_file(output, name, m)) for m in MTTIS]
            comparisons.append(dict(sequence_id=name, **cp.compare(ref, other)))
    write_json(output / "comparisons.json", comparisons)
    summary = dict(paths=rows, path_count=len(rows), event_count=sum(r["events"] for r in rows),
                   node0_verified=verified, available_cpus=cpus, workers=len(jobs),
                   calibration_digest=digest(data) if data else None, elapsed_s=time.monotonic() - start,
                   gate_ok=all(row["gate_ok"] for row in rows))
    write_json(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--node0-verified", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--scale", action="store_true", help="T4 first A-11 event at 64, 128 and 256 GPUs")
    result = run(**vars(parser.parse_args()))
    if not result["gate_ok"]:
        raise SystemExit("T3 blocked one or more paths. See summary.json.")
