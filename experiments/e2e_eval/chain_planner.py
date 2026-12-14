"""CPU decision paths for T3/T4 (calibrated 14B) and P3 (32B priors).

Use the same candidate stream as online, with the evaluation cap but no
machine-speed-dependent deadline. Never assign idle ranks or failed ranks
to a later layout. Q, R and J are planner predictions, not measurements.
"""

import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from .config import (ENV, IMAGE, MODELS, RECOVERY_PROBE_ENV, digest, layout,
                     read_json, write_json)
from .faults.gen_sequences import read_sequence
from .node0_evidence import checked_probe
from .planner_cpu.nonuniform_parallel_layout import (NonuniformParallelLayout,
                                                     ParameterSemanticId)
from .planner_cpu.nonuniform_parallel_migration import (ParameterSpec,
                                                        param_schema_digest)
from .planner_cpu.recovery_decision import stack as engine
from .planner_cpu.recovery_decision.compiler import decide
from .planner_cpu.recovery_decision.rmodel import migration_bytes_by_phase
from .planner_cpu.recovery_decision.search import SearchConfig

GIB = 2**30
BUDGET = 30.6
HARDWARE_BYTES = 64_000_000_000  # Nominal DCU capacity. The launcher also checks the actual cards.
MTTIS = (300, 600, 1200, 1800, 3600)
SEQUENCES = ("A-11", "A-22", "A-33", "B-11")
EXPECTED = {"14b": (40, 1140), "32b": (2, 64)}


def model_args(model: str, mtti: int) -> SimpleNamespace:
    """Build the production model context without importing training entrypoints."""
    dims = MODELS[model]
    return SimpleNamespace(
        num_layers=dims["layers"], hidden_size=dims["hidden"], ffn_hidden_size=dims["ffn"],
        num_attention_heads=dims["heads"], num_query_groups=dims["groups"], kv_channels=dims["kv"],
        padded_vocab_size=152576, global_batch_size=128, micro_batch_size=1, seq_length=2048,
        bf16=True, timing_log_level=0, overlap_grad_reduce=False, sequence_parallel=False,
        recompute_granularity="full", use_flash_attn=False, recovery_mtti_seconds=mtti,
    )


def parameter_schema(args: SimpleNamespace) -> dict:
    """Match logical parameter shapes, paths and TP sharding in the dense Qwen model."""
    h, f, kv = args.hidden_size, args.ffn_hidden_size, args.kv_channels
    q = args.num_attention_heads * kv
    vocab = ParameterSpec(0, 1, (args.padded_vocab_size, h))
    norm = ParameterSpec(None, 1, (h,))
    weights = {
        "input_layernorm": norm, "pre_mlp_layernorm": norm,
        "self_attention.linear_qkv": ParameterSpec(0, 1, (q + 2 * args.num_query_groups * kv, h)),
        "self_attention.q_layernorm": ParameterSpec(None, 1, (kv,)),
        "self_attention.k_layernorm": ParameterSpec(None, 1, (kv,)),
        "self_attention.linear_proj": ParameterSpec(1, 1, (h, q)),
        "mlp.linear_fc1": ParameterSpec(0, 2, (2 * f, h)),
        "mlp.linear_fc2": ParameterSpec(1, 1, (h, f)),
    }
    return {
        ParameterSemanticId("embedding", None, "word_embeddings.weight"): vocab,
        ParameterSemanticId("output", None, "weight"): vocab,
        ParameterSemanticId("final_norm", None, "weight"): norm,
        **{ParameterSemanticId("decoder", i, name + ".weight"): spec
           for i in range(args.num_layers) for name, spec in weights.items()},
    }


def initial_layout(model: str, pp: int, world_size: int = 256) -> NonuniformParallelLayout:
    """Build TP8 at the requested scale while keeping GBS fixed at 128."""
    raw = layout(dict(MODELS[model], tp=8, pp=pp), world_size, gbs=128)
    return NonuniformParallelLayout.from_dict(raw)


def load_library(path: Path) -> dict:
    """Verify the model and the measured hardware context even on a CPU-only host."""
    args = model_args("14b", 600)
    if path.is_dir():
        candidates = list(path.glob(f"calibration_{engine._model_fingerprint(args)}_*.json"))
        if len(candidates) != 1:
            raise ValueError(f"expected exactly one 14B calibration under {path}")
        path = candidates[0]
    data = read_json(path)
    provenance = data.get("provenance", {})
    hw = data.get("hardware_env", {})
    expected = dict(nodes=2, dp=1, global_batch_size=16, seq_length=2048, micro_batch_size=1,
                    overlap_grad_reduce=False, recompute_granularity="full")
    if (data.get("model_name") != "14b" or data.get("image") != IMAGE or hw.get("TORCH_COMPILE_DISABLE") != "1"
            or any(data.get("workload", {}).get(k) != v for k, v in expected.items())
            or set(data.get("comm", {}).get("boundary_broadcast_us", {})) != {"2", "4", "8"}
            or provenance.get("dp_gradient_sync") != "prior"
            or data.get("comm", {}).get("boundary_payload_bytes") != 20 * 2**20):
        raise ValueError("expected 14B calibration, 20 MiB activation and a DP prior")
    if "sync_probe" in data:
        base = dict(data, comm=dict(data["comm"]), provenance=dict(provenance, cross_layout_sync="prior"))
        probe = base.pop("sync_probe")
        base["comm"].pop("gradient_bytes_per_s", None)
        if not isinstance(probe, dict) or probe.get("base_digest") != digest(base):
            raise ValueError("cross-layout sync probe has a different base calibration")
    args.recovery_calibration_mode = "require"
    args.recovery_calibration_root = str(path.parent.resolve())
    with patch.dict(os.environ, {k: hw[k] for k in ("HSA_OVERRIDE_GFX_VERSION", "DTK_VERSION",
                                                   "TORCH_COMPILE_DISABLE")}):
        if Path(engine.calibration_library_path_for_args(args)) != path.resolve():
            raise ValueError("14B library filename or hardware fingerprint mismatch")
        engine.validate_recovery_startup(args)
    if data != args.recovery_calibration_data:
        raise ValueError("calibration changed while reading")
    for phase in ("fwd", "bwd"):
        for key in ("theta_us_per_layer", "delta_us", "delta_F_us", "delta_L_us"):
            values = data["compute"][phase].get(key, {})
            if (set(values) != {"1", "2", "4", "8"} or
                    any(not math.isfinite(x) or x < 0 or (key == "theta_us_per_layer" and x == 0)
                        for x in values.values())):
                raise ValueError(f"invalid 14B compute fit: {phase}.{key}")
    return data


def _recovery_peak(source, target, schema, best, estimator):
    """Estimate each survivor's live bytes across transfer, installation and normal training.

    The asynchronous 64 MiB waves retain payloads until a phase's wait. Charge all sends
    and receives (including potential direct views), but release them between phases.
    The winning folded plan represents one decoder layer per interval of joint cuts.
    """
    def local_params(layout):
        result = {}
        for replica in layout.replicas:
            for stage in replica.stages:
                count = sum(
                    math.prod(spec.logical_shape) // (1 if spec.partition_dim is None else stage.tp_size)
                    for key, spec in schema.items()
                    if (key.component == "decoder" and stage.layer_start <= key.layer_id < stage.layer_end)
                    or (key.component == "embedding" and stage.layer_start == 0)
                    or (key.component in ("output", "final_norm") and stage.layer_end == layout.num_layers)
                )
                result.update(dict.fromkeys(stage.tp_ranks, count))
        return result

    cuts = sorted({cut for obj in (source, target) for replica in obj.replicas for stage in replica.stages
                   for cut in (stage.layer_start, stage.layer_end)})
    widths = {lo: hi - lo for lo, hi in zip(cuts, cuts[1:])}
    plan = best.migration_plan
    weights = {s.semantic_id: widths[s.semantic_id.layer_id] for s in plan.segments
               if s.semantic_id.component == "decoder"}
    traffic = migration_bytes_by_phase(plan, weights)
    old, new = local_params(source), local_params(target)
    ranks = {}
    for replica in target.replicas:
        rebuilt = replica.replica_id not in best.healthy_ids
        for stage in replica.stages:
            steady = math.ceil(estimator.for_replica_stage(stage, replica))
            for rank in stage.tp_ranks:
                prior = old[rank] * 18
                install = new[rank] * 18 if rebuilt else 0
                targets = new[rank] * 14 if rebuilt else 0
                buffers = max((int(sum(phase.get(rank, {}).values())) for phase in traffic.values()), default=0)
                peak = max(steady, prior + targets + max(install, buffers))
                ranks[rank] = dict(peak_bytes=peak, old_state_bytes=prior, new_state_bytes=install,
                                   transfer_targets_bytes=targets, transfer_buffers_bytes=buffers,
                                   steady_bytes=steady)
    peak = max(item["peak_bytes"] for item in ranks.values())
    winners = sorted(r for r, info in ranks.items() if info["peak_bytes"] == peak)
    return dict(predicted_recovery_peak_bytes=peak, recovery_peak_ranks=winners,
                recovery_peak_components=ranks[winners[0]], recovery_headroom_bytes=HARDWARE_BYTES - peak)


def _select(source, victims, schema, args, library, memory, budget):
    stack = engine._cold_start_stack(args, survivors=len(source.active_ranks) - len(victims))
    if library:
        stack, _ = engine._apply_calibration_overrides(
            stack, library, world_size=len(source.active_ranks),
            survivor_count=len(source.active_ranks) - len(victims))
    if not victims:
        step = stack.qmodel.t_hat(source)
        q = args.global_batch_size / step
        return source, dict(status="idle_only", strategy="unchanged", predicted_step_s=step,
                            Q=q, R=0.0, J=q * stack.hazard.h(0), evaluated=0, truncated=False,
                            generated=0, stop_reason="idle_only", proof_scope="no_decision",
                            Q_star=q, U=0., remaining_upper_j=0., optimality_gap=0., proven_optimal=None)

    def search(cap):
        return decide(
            source=source, failed_ranks=victims, param_schema=schema, model_dims=stack.model_dims,
            gbs=args.global_batch_size, mbs=args.micro_batch_size, qmodel=stack.qmodel, rmodel=stack.rmodel,
            hazard=stack.hazard, legal_tps=stack.legal_tps, bw_lb=stack.bw_lb, ranks_per_node=8,
            hbm_bytes_per_gpu=cap, stage_memory_bytes=memory, materialize_plan=False,
            config=SearchConfig(budget_ms=math.inf, max_evaluations=engine.DEFAULT_MAX_EVALUATIONS),
        )

    try:
        result = search(budget * GIB)
    except RuntimeError as error:
        if str(error) != "search found no feasible candidate":
            raise
        # Diagnose a binding memory cap. Never continue with the unrestricted layout.
        try:
            search(None)
        except RuntimeError as second:
            if str(second) != str(error):
                raise
            return None, dict(status="no_feasible_candidate")
        return None, dict(status="memory_filtered")
    if not result.ok:
        out = result.outcome
        return None, dict(status=out.stop_reason, evaluated=out.evaluated, truncated=out.truncated,
                          **out.certificate(stack.hazard.h(0)))
    out = result.outcome
    selected = next(row for row in out.candidates
                    if row["J"] == out.best.j and row["layout"] == result.new_layout.to_dict())
    return result.new_layout, dict(
        status="selected", strategy=selected["kind"], evaluated=out.evaluated, truncated=out.truncated,
        predicted_peak_bytes=selected["predicted_peak_bytes"],
        **_recovery_peak(source, result.new_layout, schema, out.best, memory),
        online_budget_ms=engine.DEFAULT_BUDGET_MS if len(victims) == 1 else engine.MULTI_FAULT_BUDGET_MS,
        **out.certificate(stack.hazard.h(0)),
        **{k: selected[k] for k in ("Q", "R", "J", "predicted_step_s", "Q_components", "R_components")},
    )


def _memory(target, estimator, budget):
    peaks = [[estimator.for_replica_stage(s, replica) for s in replica.stages] for replica in target.replicas]
    peak = max(map(max, peaks))
    ranks = [rank for rep, sizes in zip(target.replicas, peaks) for stage, size in zip(rep.stages, sizes)
             if size == peak for rank in stage.tp_ranks]
    return dict(stage_peak_bytes=peaks, predicted_peak_bytes=peak, peak_ranks=ranks,
                predicted_peak_gib=peak / GIB, headroom_gib=budget - peak / GIB)


def replay(model: str, pp: int, sequence: dict, mtti: int, budget: float, library: dict, *,
           smoke: bool = False) -> dict:
    """Walk one sequence. A failure closes only this path. No later event is silently removed."""
    if smoke:
        if model != "14b" or pp != 2 or library:
            raise ValueError("expected scaled 14B smoke without library")
    elif (model == "14b") != bool(library):
        raise ValueError("14B requires a library, 32B uses only priors")
    args = model_args(model, mtti)
    if smoke:
        args.num_layers = 8
        raw = layout(dict(MODELS[model], layers=8, tp=4, pp=pp), 16, gbs=128)
        source = NonuniformParallelLayout.from_dict(raw)
    else:
        source = initial_layout(model, pp, sequence["world_size"])
    schema = parameter_schema(args)
    events = []
    path = dict(model=model, tp=4 if smoke else 8, pp=pp, dp=len(source.replicas), layers=args.num_layers,
                gbs=128, mtti_s=mtti, budget_gib=budget, hardware_bytes=HARDWARE_BYTES,
                sequence_id=sequence["sequence_id"], initial_layout=source.to_dict(), events=events,
                calibration="14b_e1" if library else "uncalibrated_prior",
                calibration_digest=digest(library) if library else None,
                provenance=library.get("provenance", {"all_costs": "prior"}),
                model_fingerprint=engine._model_fingerprint(args), param_schema_digest=param_schema_digest(schema),
                offline_evaluation_cap=engine.DEFAULT_MAX_EVALUATIONS, offline_deadline_ms=None)
    if model == "32b":
        path["prediction_reliability"] = "unreliable_uncalibrated_32b"
    alive = set(source.active_ranks)
    for event in sequence["events"]:
        failed = set(event["failed_ranks"])
        if not failed or not failed <= alive:
            raise ValueError("invalid or repeated physical failure")
        alive -= failed
        row = dict(event, feasible=None, status="not_run", optimality_gap=None, proven_optimal=None,
                   U=None, Q_star=None, remaining_upper_j=None)
        events.append(row)
        if source is None:
            continue
        victims = frozenset(failed.intersection(source.active_ranks))
        row.update(active_victims=sorted(victims), idle_victims=sorted(failed - victims))
        estimator = engine._memory_estimator(args, source, library)
        target, fields = _select(source, victims, schema, args, library, estimator, budget)
        row.update(fields, feasible=target is not None)
        if target is None:
            row.update(proven_optimal=False, stop_reason=fields["status"])
        if target is not None:
            active = set(target.active_ranks)
            if not active <= alive.intersection(source.active_ranks) or target.total_num_microbatches != 128:
                raise ValueError("planner resurrected an unavailable rank or changed GBS")
            peaks = _memory(target, estimator, budget)
            if (fields.get("predicted_peak_bytes", peaks["predicted_peak_bytes"]) != peaks["predicted_peak_bytes"]
                    or row["Q"] <= 0 or row["predicted_step_s"] <= 0
                    or not math.isclose(row["Q"] * row["predicted_step_s"], args.global_batch_size)
                    or not math.isclose(row["Q"] * mtti * math.exp(-row["R"] / mtti), row["J"])):
                raise ValueError("inconsistent peak, Q, J or predicted step")
            row.update(layout=target.to_dict(), active_ranks=sorted(active), idle_ranks=sorted(alive - active),
                       microbatches=[r.num_microbatches for r in target.replicas], **peaks)
            if not victims:
                # No active worker failed. The interrupted step is actually a normal step.
                peak = math.ceil(peaks["predicted_peak_bytes"])
                row.update(predicted_recovery_peak_bytes=peak, recovery_peak_ranks=peaks["peak_ranks"],
                           recovery_peak_components=dict(steady_bytes=peak, peak_bytes=peak),
                           recovery_headroom_bytes=HARDWARE_BYTES - peak)
            if row["headroom_gib"] < 0:
                raise ValueError("selected layout exceeds the requested cap")
        source = target
    return path


def _summary(path, file, verified):
    events = path["events"]
    worst = min((e for e in events if e["feasible"]), key=lambda e: e["headroom_gib"], default=None)
    failure = next((e for e in events if e["feasible"] is False), None)
    blocked = [e["fault_index"] for e in events
               if any(r == 0 or (r < 8 and not verified) for r in e["failed_ranks"])]
    low = [e["fault_index"] for e in events if e["feasible"] and e["headroom_gib"] < 1]
    transient = [e["fault_index"] for e in events if e["feasible"] and e["recovery_headroom_bytes"] < 0]
    return dict(
        rank0_idle_events=[e["fault_index"] for e in events if 0 in e.get("idle_ranks", [])],
        recovery_overflow_events=transient,
        max_recovery_peak_bytes=max((e["predicted_recovery_peak_bytes"] for e in events if e["feasible"]),
                                    default=None),
        max_gap=max((e["optimality_gap"] for e in events if e.get("optimality_gap") is not None), default=None),
        unproven_events=[e["fault_index"] for e in events if e.get("proven_optimal") is False],
        file=file, sequence_id=path["sequence_id"], pp=path["pp"], mtti_s=path["mtti_s"],
        budget_gib=path["budget_gib"], events=len(events), lost_cards=sum(len(e["failed_ranks"]) for e in events),
        idle_only=sum(e["status"] == "idle_only" for e in events),
        first_failure=failure and failure["fault_index"], failure_reason=failure and failure["status"],
        predicted_peak_gib=worst and worst["predicted_peak_gib"], min_headroom_gib=worst and worst["headroom_gib"],
        worst_fault_index=worst and worst["fault_index"], low_headroom_events=low,
        runtime_blocked_events=blocked, runtime_launchable=not blocked,
        feasible=failure is None, gate_ok=failure is None and not blocked and not low and not transient,
    )


def compare(reference: dict, other: dict) -> dict:
    """Compare complete paths, retaining the previous-layout context of each fork."""
    changes = []
    same_input = True
    for a, b in zip(reference["events"], other["events"], strict=True):
        if a["fault_index"] != b["fault_index"] or a["failed_ranks"] != b["failed_ranks"]:
            raise ValueError("cannot compare different fault sequences")
        same = (a["status"], a.get("layout")) == (b["status"], b.get("layout"))
        if not same:
            measured = a["feasible"] and b["feasible"]
            changes.append(dict(
                fault_index=a["fault_index"], failed_ranks=a["failed_ranks"], same_source_layout=same_input,
                reference_status=a["status"], other_status=b["status"],
                reference_Q=a.get("Q"), other_Q=b.get("Q"),
                delta_samples_s=b["Q"] - a["Q"] if measured else None,
                delta_percent=(b["Q"] / a["Q"] - 1) * 100 if measured else None,
                other_exceeds_reference_budget=(b["headroom_gib"] + reference["budget_gib"] - other["budget_gib"] < 0
                                                if same_input and b["feasible"] else None),
            ))
        same_input = same and a["feasible"]
    return dict(first_fork=changes[0]["fault_index"] if changes else None, differences=changes)


def _csv(path, writer):
    for e in path["events"]:
        replicas = e.get("layout", {}).get("replicas", [])
        topology = " | ".join(
            f"r{r['replica_id']} mb{r['num_microbatches']} " + "/".join(
                f"TP{s['tp_size']}[{s['layers'][0]},{s['layers'][1]})" for s in r["stages"])
            for r in replicas)
        writer.writerow({k: v for k in writer.fieldnames if (v := e.get(k, path.get(k))) is not None}
                        | {"layout": topology})


def run(model: str, faults: Path, output: Path, library: Path | None = None,
        node0_verified: Path | None = None) -> dict:
    """Export both P3 paths or all forty T3 paths, checking every input before writing."""
    formal = model == "14b"
    if formal != (library is not None):
        raise ValueError("14B requires --library and 32B must be run without it")
    data = load_library(library) if formal else {}
    verified = checked_probe(node0_verified)
    paths = []
    comparisons = []
    sequence_ids = SEQUENCES if formal else ("A-11",)
    sequences = {name: read_sequence(faults / f"{name}.json") for name in sequence_ids}
    output.mkdir(parents=True, exist_ok=False)
    columns = ("model", "calibration", "sequence_id", "pp", "mtti_s", "budget_gib", "fault_index",
               "failed_ranks", "cumulative_lost", "status", "feasible", "strategy", "predicted_peak_gib",
               "headroom_gib", "peak_ranks", "predicted_step_s", "Q", "R", "J", "layout",
               "Q_star", "U", "remaining_upper_j", "optimality_gap", "proof_scope", "proven_optimal",
               "stop_reason", "evaluated", "generated", "truncated", "prediction_reliability")
    env = {key: "0" for key in RECOVERY_PROBE_ENV}
    env.update(LOCAL_WORLD_SIZE="8", NU_DISABLE_SPLIT_GROUP=ENV["NU_DISABLE_SPLIT_GROUP"], TORCH_COMPILE_DISABLE="1")
    with patch.dict(os.environ, env), (output / "events.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for name, sequence in sequences.items():
            by_key = {}
            for pp in ((4,) if formal else (4, 8)):
                for budget in ((BUDGET, 36) if formal else (BUDGET,)):
                    for mtti in (MTTIS if formal else (600,)):
                        file = f"paths/{name}-pp{pp}-mtti{mtti}-hbm{budget}.json"
                        path = replay(model, pp, sequence, mtti, budget, data)
                        path["sequence_sha256"] = hashlib.sha256((faults / f"{name}.json").read_bytes()).hexdigest()
                        write_json(output / file, path)
                        _csv(path, writer)
                        stream.flush()
                        row = _summary(path, file, verified)
                        paths.append(row)
                        print(file, "first_failure", row["first_failure"], "min_headroom_gib",
                              row["min_headroom_gib"], flush=True)
                        by_key[budget, mtti] = file, path
            if formal:
                for (budget, mtti), (file, path) in by_key.items():
                    for kind, key in (("budget", (BUDGET, mtti)), ("mtti", (budget, 600))):
                        ref_file, ref = by_key[key]
                        if file != ref_file:
                            comparisons.append(dict(kind=kind, reference=ref_file, other=file, **compare(ref, path)))
    total_events = sum(p["events"] for p in paths)
    if (len(paths), total_events) != EXPECTED[model]:
        raise ValueError(f"incomplete {model} matrix: {len(paths)} paths, {total_events} events")
    primary = [row for row in paths if row["budget_gib"] == BUDGET]
    summary = dict(model=model, paths=paths, calibration="14b_e1" if formal else "uncalibrated_prior",
                   path_count=len(paths), event_count=total_events,
                   hardware_digest=data.get("hw_digest"), node0_verified=verified,
                   formal_feasible=all(row["feasible"] for row in primary),
                   runtime_launchable=all(row["runtime_launchable"] for row in primary),
                   margin_ok=all(not row["low_headroom_events"] and row["feasible"] for row in primary),
                   gate_ok=formal and all(row["gate_ok"] for row in primary))
    if not formal:
        summary["prediction_reliability"] = "unreliable_uncalibrated_32b"
    write_json(output / "comparisons.json", comparisons)
    write_json(output / "summary.json", summary)
    return summary


def main() -> None:
    """Run P3 or T3 in a fresh output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("14b", "32b"), required=True)
    parser.add_argument("--faults", type=Path, required=True)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--node0-verified", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    summary = run(**vars(options))
    print("Report", options.output / "summary.json")
    if options.model == "14b" and not summary["gate_ok"]:
        raise SystemExit("T3 blocked GPU launch. See summary.json for the affected paths.")


if __name__ == "__main__":
    main()
