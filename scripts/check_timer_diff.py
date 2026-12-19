"""Audit steady measured wall against the 1F1B makespan of observed stage service."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_calibration_library import section_comm
from e1_fit import records
from e1_grid import e1_shape

from experiments.e2e_eval.planner_cpu.recovery_decision.layout_gen import \
    layout_from_spec
from experiments.e2e_eval.planner_cpu.recovery_decision.qmodel import (
    DEFAULT_GRADIENT_BYTES_PER_S, BoundaryTransport, gradient_finish)
from experiments.e2e_eval.planner_cpu.recovery_decision.simulator import (
    ReplicaSimSpec, simulate_replica)


def audit_run(run, comm):
    context = json.loads((run / "context.json").read_text())
    transport = BoundaryTransport(comm["p2p_intra_bytes_per_s"], comm["p2p_inter_bytes_per_s"],
                                  {int(tp): us for tp, us in comm.get("boundary_broadcast_us", {}).items()},
                                  comm.get("boundary_payload_bytes", 0))
    model = context.get("model_name")
    shape = e1_shape(model + "-control" if model else "8b")
    nbytes = 2048 * shape.hidden_size * 2
    if model and comm.get("boundary_payload_bytes") != nbytes:
        raise ValueError(f"{model} timer audit needs {nbytes // 2**20} MiB activation broadcasts")
    by_step = defaultdict(list)
    for row in records(run, context):
        if row["kind"] in ("stage_service", "step"):
            by_step[row["iter"]].append(row)
    ratios, residuals, walls = [], [], []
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
        ready, specs = [], []
        expected_replicas = {r["replica_id"] for r in rows}
        for replica_id in sorted(expected_replicas):
            stages = replicas[replica_id]
            step = next(r for r in rows if r["replica_id"] == replica_id)
            phases = []
            for phase in ("fwd", "bwd"):
                taus = []
                for stage in range(step["local_pp_size"]):
                    service = stages[stage, phase]
                    if not service or len(service) != step["num_microbatches"] * service[0]["tp"]:
                        raise ValueError(f"{run}: incomplete {phase} service at step {iteration}, stage {stage}")
                    taus.append(median(r["duration_us"] for r in service
                                       if "stages" not in context or r["microbatch"] != r["num_microbatches"] - 1))
                phases.append(tuple(taus))
            nodes = [min(r["rank"] for r in stages[stage, "fwd"]) // 8 for stage in range(step["local_pp_size"])]
            widths = [stages[i, "fwd"][0]["tp"] for i in range(len(nodes))]
            def link(src, dst, relay_only=False):
                local = nodes[src] == nodes[dst]
                latency = comm["link_intra_us" if local else "link_inter_us"]
                return transport.one_way_us(nbytes, widths[src], 1 if relay_only else widths[dst], local, latency,
                                            comm["link_intra_us"], False)
            forward = tuple(link(i, i + 1) for i in range(len(nodes) - 1))
            backward = tuple(link(i + 1, i) for i in range(len(nodes) - 1))
            relay = tuple(link(i, i + 1, True) for i in range(len(nodes) - 1))
            sim = simulate_replica(ReplicaSimSpec(*phases, step["num_microbatches"], forward, backward, relay))
            ready.append(tuple(ops[-1].end * 1e-6 for ops in sim.ops))
            stages_spec = []
            for i, width in enumerate(widths):
                rows_at_stage = stages[i, "fwd"]
                ranks = sorted({r["rank"] for r in rows_at_stage})
                stages_spec.append((rows_at_stage[0]["layer_start"], rows_at_stage[0]["layer_end"], width, ranks))
            specs.append((replica_id, step["num_microbatches"], stages_spec))
        wall = max(clocks.values())
        walls.append(wall)
        synced = gradient_finish(layout_from_spec(specs), ready, shape,
                                 comm.get("gradient_bytes_per_s", DEFAULT_GRADIENT_BYTES_PER_S))
        accounted = max(map(max, synced)) * 1e6
        ratios.append(accounted / wall)
        residuals.append(wall - accounted)
    return dict(hw_digest=context["hw_digest"], model_name=context.get("model_name", "8b"),
                boundary_transport_accounted=True, gradient_sync_accounted=True,
                rendezvous_accounted=True,
                steps=len(ratios), median_wall_us=median(walls),
                median_compute_ratio=median(ratios), median_wall_minus_compute_us=median(residuals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--p2p-bw-json", required=True, type=Path)
    args = parser.parse_args()
    comm = section_comm(json.loads(args.p2p_bw_json.read_text()))
    # Reduced holdouts are never used to set the residual. Preserve the original
    # complete grid's holdout audit when no historical prior was imported.
    path = args.root / "e1_fit.json"
    fit = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    pattern = "*/*/done" if fit.get("reduced") else "holdout-*/*/done"
    runs = sorted((args.root / "raw").glob(pattern))
    if not runs:
        parser.error("no completed holdout run")
    result = {p.parent.relative_to(args.root).as_posix(): audit_run(p.parent, comm) for p in runs}
    (args.root / "timer_diff.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
