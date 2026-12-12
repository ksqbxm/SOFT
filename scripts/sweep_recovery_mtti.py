"""Replay Q/R predictions from one fault of a rank-0 planner log on CPU."""

import argparse
import json
import math
from pathlib import Path

from megatron.core.recovery_decision.objective import ExponentialHazard, log_j_exponential


def read_candidates(path):
    """Each recovery_search marker closes one fault in the coordinator log."""
    batches, rows = [], []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            start = line.find("{")
            if start < 0 or '"event"' not in line[start:]:
                continue
            try:
                event = json.loads(line[start:])
            except json.JSONDecodeError:
                if '"recovery_candidate"' in line or '"recovery_search"' in line:
                    raise ValueError("malformed planner event in coordinator log")
                continue
            if event.get("event") == "recovery_candidate":
                rows.append(event)
            if event.get("event") == "recovery_search" and rows:
                batches.append((rows, event.get("truncated")))
                rows = []
    if rows:
        raise ValueError("incomplete candidate log: missing closing recovery_search event")
    return batches


def sweep(rows, world_size, reference_intervals, *, search_truncated=None):
    """Rank the captured candidate set at Δ_N = D × 256 / N."""
    if not rows or world_size <= 0:
        raise ValueError("positive world size and at least one candidate required")
    for d in reference_intervals:
        mtti = d * 256 / world_size
        if not 0 < mtti < math.inf:
            raise ValueError("MTTI must be finite and positive")
        hazard = ExponentialHazard(rate=1 / mtti)
        winner = max(rows, key=lambda row: log_j_exponential(q=row["Q"], r=row["R"], hazard=hazard))
        yield dict(
            D=d, world_size=world_size, MTTI=mtti, candidates=len(rows),
            scope="logged feasible candidates at the original MTTI; pruning may change on rerun",
            original_MTTI=rows[0]["MTTI"], original_search_truncated=search_truncated,
            Q=winner["Q"], R=winner["R"], J=winner["Q"] * hazard.h(winner["R"]),
            layout=winner["layout"], microbatches=winner["microbatches"],
            calibration=winner["calibration"],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-log", type=Path, required=True)
    parser.add_argument("--world-size", type=int, required=True, help="physical allocation before fault")
    parser.add_argument("--fault-index", type=int, default=0, help="zero-based fault index within this log")
    parser.add_argument("--reference-mtti-seconds", nargs="+", type=float, default=[600, 1800, 7200])
    args = parser.parse_args()
    batches = read_candidates(args.candidate_log)
    if not 0 <= args.fault_index < len(batches):
        parser.error(f"fault index {args.fault_index} unavailable ({len(batches)} complete searches)")
    rows, truncated = batches[args.fault_index]
    for result in sweep(rows, args.world_size, args.reference_mtti_seconds, search_truncated=truncated):
        print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
