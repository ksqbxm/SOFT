"""CPU-only A-11 comparison at the three frozen scales, using the original Qopt calibration."""
import argparse
import csv
import math
import os
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.e2e_eval import chain_planner as cp
from experiments.e2e_eval.chain_ablation import ABLATIONS
from scripts.t3_fast import WORLD_MTTI, WORLD_PATHS, _trace

# best_homogeneous rows of the 5358fc6 normalization table (sync14 DP2 ring prior).
QOPT = {64: 22.446379730561997, 128: 44.568809817349965, 256: 88.8171638536699}
CALIBRATION = "bc004c251f9802b3c32e59c2ff9acb21ad38567346c950b889302cde315d909e"


def summarize(path: dict) -> dict:
    """Charge zero throughput from the first infeasible event through the final interval."""
    events = path["events"]
    ok = [e for e in events if e["feasible"]]
    failure = next((e for e in events if e["feasible"] is False), {})
    qopt = QOPT[path["world_size"]]
    total = math.fsum(e["Q"] for e in ok) / qopt
    return dict(sequence_id=path["sequence_id"], ablation=path.get("ablation", "full_soft"),
                feasible_events=len(ok), intervals=len(events), Qopt=qopt,
                mean_q_over_qopt=total / len(events), final_q_over_qopt=0 if failure else ok[-1]["Q"] / qopt,
                final_active=len(ok[-1]["active_ranks"]) if ok else path["world_size"],
                failure_index=failure.get("fault_index"), failure_reason=failure.get("stop_reason"),
                prefix_mean_q_over_qopt=total / len(ok) if ok else None)


def run(library: Path, output: Path, ablation: str | None = None) -> None:
    """Write one row per scale and the complete event tables for one policy."""
    data = cp.load_library(library)
    if cp.digest(data) != CALIBRATION:
        raise ValueError("Qopt requires the 5358fc6 sync14 library")
    output.mkdir(parents=True, exist_ok=False)
    with patch.dict(os.environ, cp.chain_environment()), (output / "summary.csv").open(
            "x", encoding="utf-8", newline="") as stream:
        writer = None
        for world, qopt in QOPT.items():
            name = WORLD_PATHS[world][0]
            trace, sha = _trace(name)
            path = cp.replay("14b", 8, trace, WORLD_MTTI[world], cp.BUDGET, data,
                             global_uniform=True, ablation=ablation)
            path.update(sequence_sha256=sha, Qopt=qopt, environment=cp.chain_environment())
            cp.write_json(output / f"{name}.json", path)
            row = summarize(path)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ablation", choices=ABLATIONS, help="omit for full SOFT")
    run(**vars(parser.parse_args()))
