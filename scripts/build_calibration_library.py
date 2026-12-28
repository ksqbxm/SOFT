#!/usr/bin/env python3
"""Build a planner library from measured E1, link and process-group artifacts."""
import argparse
import json
import math
import os
import re
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "Megatron-LM")]

from experiments.e2e_eval.planner_cpu.recovery_decision.calibration import CALIBRATION_LIBRARY_VERSION, hw_digest
from experiments.e2e_eval.planner_cpu.recovery_decision.stack import (
    _apply_calibration_overrides,
    _cold_start_stack,
    _model_fingerprint,
)


def section_comm(p2p):
    nodes = p2p["rank_to_node"]
    expected = {f"{i}->{j}" for i in range(len(nodes)) for j in range(len(nodes)) if i != j}
    idle = p2p["single_pair_idle_gb_s"]
    latency = p2p["pair_latency_us"]
    if (len(nodes) != p2p["world"] or len(set(nodes)) < 2 or p2p.get("throughput_unit") != "GiB/s"
            or set(idle) != expected or set(latency) != expected):
        raise ValueError("expected full ordered pair matrices spanning at least two nodes")
    groups = defaultdict(list)
    for pair in expected:
        i, j = map(int, pair.split("->"))
        groups["intra" if nodes[i] == nodes[j] else "inter"].append(pair)
        if not all(math.isfinite(v) and v > 0 for v in (idle[pair], latency[pair])):
            raise ValueError(f"invalid measured link {pair}")
    # Upper capacity on the optimistic cut track; medians on the measured track.
    comm = dict(p2p_idle_bytes_per_s=max(idle.values()) * 2**30)
    for kind in ("intra", "inter"):
        pairs = groups[kind]
        comm[f"p2p_{kind}_bytes_per_s"] = statistics.median(idle[p] for p in pairs) * 2**30
        comm[f"link_{kind}_us"] = statistics.median(latency[p] for p in pairs)
    if p2p.get("single_pair_contended_gb_s"):
        comm["p2p_contended_bytes_per_s"] = statistics.median(p2p["single_pair_contended_gb_s"].values()) * 2**30
        comm["contended_decay_median"] = p2p["contended_decay_median"]
        comm["l2_track_verdict"] = "contended" if comm["contended_decay_median"] > 0.30 else "idle"
    if p2p.get("boundary_broadcast_us"):
        samples = p2p["boundary_broadcast_us"]
        if p2p["boundary_payload_bytes"] <= 0 or not all(
            int(tp) >= 2 and math.isfinite(us) and us > 0 for tp, us in samples.items()
        ):
            raise ValueError("invalid boundary broadcast measurement")
        comm.update(boundary_broadcast_us=samples, boundary_payload_bytes=p2p["boundary_payload_bytes"])
    return comm


def group_costs(text):
    timings = defaultdict(dict)
    for rank, members, run, ms in re.findall(r"\[probe-pg-cost\] rank=(\d+) members=(\d+) round=(\d+) rccl=(\d+)ms", text):
        if int(rank) < int(members):
            timings[int(members), int(run)][int(rank)] = float(ms) / 1000
    costs = {}
    for members in (2, 4, 8):
        rounds = []
        for rep in range(3):
            ranks = timings[members, rep]
            if set(ranks) != set(range(members)):
                raise ValueError(f"missing PG member measurements for size {members}, round {rep}")
            rounds.append(max(ranks.values()))
        costs[str(members)] = statistics.median(rounds)
    return costs


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def build(args):
    hw = hw_digest(seq_length=args.seq_length, micro_batch_size=args.micro_batch_size, impl=args.impl)
    fit = read_json(args.e1_fit_json)
    timer = read_json(args.timer_diff_json)
    p2p = read_json(args.p2p_bw_json)
    model_name = fit.get("model_name")
    if model_name:
        from e1_grid import IMAGE, model_dims

        dims = model_dims(model_name + "-control")
        grid_nodes = 3 if model_name in ("32b", "m24b") else 2
        payload_mib = 2048 * dims.hidden_size * 2 // 2**20
        if (not fit.get("reduced") or fit.get("diagnostic_priors") is not None
                or fit["num_microbatches"] != 16 or fit["overlap_grad_reduce"] is not False
                or fit["timing_log_level"] != 2 or fit["recompute_granularity"] != "full"
                or fit["hardware_env"] != p2p["hw_env"] or fit["image"] != IMAGE
                or p2p["world"] != 16 or p2p.get("mbytes") != payload_mib or args.recovery_measurement
                or any(row.get("model_name") != model_name or row["steps"] != 7 for row in timer.values())):
            raise ValueError(f"expected {model_name} grid with full recompute and {payload_mib} MiB P2P measurements")
    else:
        dims = args
    if fit["hw_digest"] != hw or not timer or any(row["hw_digest"] != hw for row in timer.values()):
        raise ValueError("grid and build fingerprints must match")
    if not all(row.get("boundary_transport_accounted") and row.get("gradient_sync_accounted")
               and row.get("rendezvous_accounted") for row in timer.values()):
        raise ValueError("replay the holdout profiles with scripts/check_timer_diff.py before building")
    for phase in ("fwd", "bwd"):
        for key in ("theta_us_per_layer", "delta_us", "delta_F_us", "delta_L_us"):
            values = fit["compute"][phase][key]
            if set(values) != {"1", "2", "4", "8"} or not all(math.isfinite(v) and v >= 0 for v in values.values()):
                raise ValueError(f"incomplete compute fit: {phase}.{key}")
            if key == "theta_us_per_layer" and min(values.values()) <= 0:
                raise ValueError(f"nonpositive layer cost: {phase}")
    fingerprint = _model_fingerprint(dims)
    if fit["model_fingerprint"] != fingerprint:
        raise ValueError("runtime model fingerprint differs from the calibration target")
    world = defaultdict(list)
    for probe in [p2p, *(read_json(p) for p in args.world_probe_json)]:
        expected_env = {key: os.environ.get(key, "") for key in
                        ("HSA_OVERRIDE_GFX_VERSION", "DTK_VERSION", "TORCH_COMPILE_DISABLE")}
        if probe["hw_env"] != expected_env:
            raise ValueError("probe and build hardware/compile settings must match")
        if not math.isfinite(probe["world_connect_s"]) or probe["world_connect_s"] <= 0:
            raise ValueError("expected positive world connection time")
        world[str(probe["world"])].append(probe["world_connect_s"])
    rec = dict(group_create_s_by_size=group_costs(args.pg_cost_log.read_text()),
               world_connect_s_by_size={n: statistics.median(v) for n, v in world.items()})
    steps = defaultdict(list)
    for path in args.recovery_measurement:
        m = read_json(path)
        spec = read_json(path.parent.parent / "spec.json")
        if spec.get("pin_resihp") or m.get("pin_resihp"):
            raise ValueError(f"fixed-layout pin_resihp is an independent holdout: {path}")
        env = spec["env"]
        if (m["status"] != "ok" or m["method"] != "soft" or m["model_name"] != "8b"
                or m.get("case_id") != "single_gpu" or len(m["recoveries"]) != 1 or m["case_id"] != "single_gpu"
                or m["config_id"] != spec["config_id"] or m["world_size"] != spec["world_size"]
                or (env.get("TORCH_COMPILE_DISABLE"), env.get("NU_RECOVERY_WAVE_MB"),
                    env.get("NU_RECOVERY_SYNC_WAVES")) != ("1", "64", "0")):
            raise ValueError(f"expected matching successful 8B recovery measurement: {path}")
        observed = [r["recovery_step_s"] for r in m["recoveries"]
                    if r.get("phases_disjoint") and r.get("recovery_credit_steps") == 1
                    and r.get("recovery_step_s") is not None]
        if not observed or not all(math.isfinite(s) and s > 0 for s in observed):
            raise ValueError(f"missing measured recovery step in {path}")
        steps[str(m["world_size"])].extend(observed)
    if steps:
        rec["recovery_step_s_by_size"] = {n: statistics.median(v) for n, v in steps.items()}
    if len(world) == 1:
        n, seconds = next(iter(rec["world_connect_s_by_size"].items()))
        rec.update(world_size=int(n), w_const_s=seconds)
    if len(steps) == 1:
        n, seconds = next(iter(rec["recovery_step_s_by_size"].items()))
        rec.update(recovery_step_world_size=int(n), recovery_step_s=seconds)
    if fit.get("reduced"):
        from e1_grid import CHAIN_GRIDS, REDUCED, reduced_layout

        grid = CHAIN_GRIDS[model_name] if model_name else REDUCED
        expected = {f"raw/{name}/r{i}" for name in grid if name.startswith("fitting-") for i in (1, 2)}
        holdout_name, = [name for name in grid if name.startswith("holdout-")]
        holdout = timer.pop(f"raw/{holdout_name}/r1")
        if set(timer) != expected or p2p.get("boundary_payload_bytes") != 2048 * dims.hidden_size * 2 or set(
                p2p.get("boundary_broadcast_us", {})) != {"2", "4", "8"}:
            raise ValueError("missing reduced E1 fit run or TP2/4/8 activation broadcasts")
    data = dict(version=CALIBRATION_LIBRARY_VERSION, hw_digest=hw, model_fingerprint=fingerprint,
                compute=fit["compute"], comm=section_comm(p2p), recovery=rec, bounds={},
                pipeline=dict(boundary_transport_accounted=True, gradient_sync_accounted=True,
                              rendezvous_accounted=True,
                              t_residual_us=max(0, statistics.median(r["median_wall_minus_compute_us"] for r in timer.values())),
                              accounted_ratio_median=statistics.median(r["median_compute_ratio"] for r in timer.values())),
                holdout_stage_max_relative_error=fit["holdout_stage_max_relative_error"],
                sources=[str(p) for p in (args.e1_fit_json, args.timer_diff_json, args.p2p_bw_json,
                                         args.pg_cost_log, *args.world_probe_json, *args.recovery_measurement)])
    if fit.get("reduced"):
        # Score the unseen pipeline with the actual planner and frozen training
        # residual. Training timers exclude optimizer and the commit barrier.
        context = SimpleNamespace(**dict(vars(dims), global_batch_size=16 if model_name else 32, bf16=True,
                                         timing_log_level=2, overlap_grad_reduce=not model_name))
        cold = _cold_start_stack(context, survivors=grid_nodes * 8 if model_name else 16)
        calibrated, _ = _apply_calibration_overrides(cold, data)
        layout = reduced_layout(holdout_name)
        measured = holdout["median_wall_us"] * 1e-6
        predicted = calibrated.qmodel.t_hat(layout)
        data.update(diagnostic_priors=fit["diagnostic_priors"],
                    reduced_holdout=dict(layout=holdout_name, observed_profile_s=measured,
                                         cold_s=cold.qmodel.t_hat(layout), predicted_s=predicted,
                                         relative_q_error=measured / predicted - 1))
    if model_name:
        data.update(
            model_name=model_name, hardware_env=fit["hardware_env"], image=fit["image"],
            workload=dict(vars(dims), nodes=grid_nodes, dp=1, global_batch_size=16, bf16=True,
                          timing_log_level=2, overlap_grad_reduce=False, sequence_parallel=False),
            provenance=dict(compute=f"measured_{model_name}", boundary_transport=f"measured_{payload_mib}_mib",
                            pipeline_residual=f"fitted_{model_name}_A_to_D", group_sizes_measured=[2, 4, 8],
                            world_sizes_measured=sorted(map(int, world)), other_group_and_world_sizes="prior",
                            dp_gradient_sync="prior", cross_layout_sync="prior",
                            recovery_step="prior", abort="prior", memory="prior"),
            holdout_stage_median_relative_error=fit["holdout_stage_median_relative_error"],
        )
    args.root.mkdir(exist_ok=True, parents=True)
    path = args.root / f"calibration_{fingerprint}_{hw}.json"
    with tempfile.NamedTemporaryFile("w", dir=args.root, delete=False, encoding="utf-8") as tmp:
        json.dump(data, tmp, allow_nan=False, sort_keys=True, indent=2)
    # NamedTemporaryFile defaults to 0600. The host controller may run under
    # a different UID from the container that produced this non-secret fit.
    os.chmod(tmp.name, 0o644)
    os.replace(tmp.name, path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e1-fit-json", type=Path, required=True)
    parser.add_argument("--timer-diff-json", type=Path, required=True)
    parser.add_argument("--p2p-bw-json", type=Path, required=True)
    parser.add_argument("--pg-cost-log", type=Path, required=True)
    parser.add_argument("--world-probe-json", type=Path, action="append", default=[])
    parser.add_argument("--recovery-measurement", type=Path, action="append", default=[])
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "experiments/e2e_eval/calibration")
    # Historical grids have no model_name field. Chain grids use the fit's explicit target.
    parser.set_defaults(num_layers=36, hidden_size=4096, ffn_hidden_size=12288,
                        num_attention_heads=32, kv_channels=128, num_query_groups=8,
                        padded_vocab_size=152064, seq_length=2048, micro_batch_size=1, impl="local")
    print(build(parser.parse_args()))
