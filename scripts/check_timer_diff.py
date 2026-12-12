"""Audit steady measured wall against the 1F1B makespan of observed stage service."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Megatron-LM"))

from build_calibration_library import section_comm
from e1_fit import records
from megatron.core.recovery_decision.simulator import (ReplicaSimSpec,
                                                       simulate_replica)


def audit_run(run, comm):
    context = json.loads((run / "context.json").read_text())
    by_step = defaultdict(list)
    for row in records(run, context):
        if row["kind"] in ("stage_service", "step"):
            by_step[row["iter"]].append(row)
    ratios, residuals = [], []
    for iteration, rows in by_step.items():
        replicas = defaultdict(lambda: defaultdict(list))
        clocks = {}
        for r in rows:
            if r["kind"] == "step":
                clocks[r["rank"]] = r["wall_us"]
            else:
                replicas[r["replica_id"]][r["stage_id"], r["phase"]].append(r)
        if len(clocks) != 8 * context["nodes"]:
            raise ValueError(f"{run}: incomplete rank clocks at step {iteration}")
        predicted = []
        expected_replicas = {r["replica_id"] for r in rows}
        for replica_id in expected_replicas:
            stages = replicas[replica_id]
            step = next(r for r in rows if r["replica_id"] == replica_id)
            phases = []
            for phase in ("fwd", "bwd"):
                taus = []
                for stage in range(step["local_pp_size"]):
                    service = stages[stage, phase]
                    if not service or len(service) != step["num_microbatches"] * service[0]["tp"]:
                        raise ValueError(f"{run}: incomplete {phase} service at step {iteration}, stage {stage}")
                    taus.append(median(r["duration_us"] for r in service))
                phases.append(tuple(taus))
            nodes = [min(r["rank"] for r in stages[stage, "fwd"]) // 8 for stage in range(step["local_pp_size"])]
            links = tuple(comm["link_intra_us" if src == dst else "link_inter_us"]
                          for src, dst in zip(nodes, nodes[1:]))
            predicted.append(simulate_replica(ReplicaSimSpec(*phases, step["num_microbatches"], links)).makespan)
        wall = max(clocks.values())
        accounted = max(predicted)
        ratios.append(accounted / wall)
        residuals.append(wall - accounted)
    return dict(hw_digest=context["hw_digest"], steps=len(ratios),
                median_compute_ratio=median(ratios), median_wall_minus_compute_us=median(residuals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--p2p-bw-json", required=True, type=Path)
    args = parser.parse_args()
    comm = section_comm(json.loads(args.p2p_bw_json.read_text()))
    # The holdout audit is independent of the layouts used to fit tau.
    runs = sorted((args.root / "raw").glob("holdout-*/*/done"))
    if not runs:
        parser.error("no completed holdout run")
    result = {str(p.parent.relative_to(args.root)): audit_run(p.parent, comm) for p in runs}
    (args.root / "timer_diff.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
