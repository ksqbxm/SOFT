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

from .chain_ablation import (ABLATIONS, DROP_GROUP, effective_victims,
                             heuristic_spec)
from .config import (CHAIN_SMOKE_MODEL, ENV, IMAGE, MODELS, RECOVERY_PROBE_ENV,
                     chain_hbm_profile, digest, layout, rank_mapping,
                     read_json, write_json)
from .faults.gen_sequences import read_sequence, resolve_event
from .node0_evidence import checked_probe
from .planner_cpu.nonuniform_parallel_groups import \
    _process_group_specs_by_namespace
from .planner_cpu.nonuniform_parallel_layout import (NonuniformParallelLayout,
                                                     ParameterSemanticId)
from .planner_cpu.nonuniform_parallel_migration import (ParameterSpec,
                                                        param_schema_digest)
from .planner_cpu.recovery_decision import stack as engine
from .planner_cpu.recovery_decision.compiler import decide
from .planner_cpu.recovery_decision.constraints import \
    RecoveryConstraintChecker
from .planner_cpu.recovery_decision.search import RecoverySearch, SearchConfig

GIB = 2**30
BUDGET = 30.6
HARDWARE_BYTES = 68_702_699_520  # Minimum observed across 16 DCUs in the 8cbd981 smoke run.
RECOVERY_MARGIN_BYTES = GIB
P3_HARDWARE_BYTES = 64_000_000_000  # Keep the historical 32B prior-only report comparable.
MTTIS = (300, 600, 1200, 1800, 3600)
SEQUENCES = ("A-11", "A-22", "A-33", "B-11")
EXPECTED = {"14b": (40, 1140), "32b": (2, 64)}


def chain_environment() -> dict:
    """Match the formal T3 recovery cost model, including parallel group initialization."""
    return dict({key: "0" for key in RECOVERY_PROBE_ENV}, LOCAL_WORLD_SIZE="8",
                NU_DISABLE_SPLIT_GROUP=ENV["NU_DISABLE_SPLIT_GROUP"], TORCH_COMPILE_DISABLE="1")


def model_args(model: str, mtti: int, *, smoke=False) -> SimpleNamespace:
    """Build the production model context without importing training entrypoints."""
    dims = CHAIN_SMOKE_MODEL if smoke else MODELS[model]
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


def dp2_prior(library):
    """Effective FP32 ring bandwidth of the original TP8 x PP2 homogeneous control."""
    exposed = library["sync_probe"]["control_exposed_s"]
    if not 0 < exposed < math.inf:
        raise ValueError("missing positive DP2 control exposure")
    args = model_args("14b", 600)
    # Both stages have 20 layers. The output projection also carries final norm.
    peak = 4 * sum(math.prod(p.logical_shape) // (1 if p.partition_dim is None else 8)
                   for sid, p in parameter_schema(args).items()
                   if sid.component in ("output", "final_norm") or
                   (sid.component == "decoder" and sid.layer_id >= 20))
    return dict(schema="sync14-dp2-prior", dp=2, max_grad_bytes=peak, exposed_s=exposed,
                bandwidth_bytes_per_s=peak/exposed)


def _heuristic(source, victims, schema, args, library, estimator, budget, recovery_limit_bytes):
    """Price one fixed placement and batch split without generating or searching candidates."""
    fixed = heuristic_spec(source, victims, library)
    if fixed is None:
        return None, dict(status="infeasible", stop_reason="insufficient_allocation")
    spec, batches = fixed
    count = len(source.active_ranks)
    stack = engine._cold_start_stack(args, survivors=count - len(victims))
    stack, _ = engine._apply_calibration_overrides(
        stack, library, world_size=count, survivor_count=count - len(victims))
    # Check the fixed layout's peaks below so a rejected event retains its actual peak and ranks.
    checker = RecoveryConstraintChecker(
        source=source, ranks_per_node=8, failed_ranks=victims, model_dims=stack.model_dims,
        global_batch_size=args.global_batch_size, micro_batch_size=args.micro_batch_size,
        stage_memory_bytes=estimator, hbm_bytes_per_gpu=None, allow_node0_idle=True)
    scorer = RecoverySearch(source=source, failed_ranks=victims, param_schema=schema, checker=checker,
                            qmodel=stack.qmodel, rmodel=stack.rmodel, hazard=stack.hazard,
                            bw_lb=stack.bw_lb, mode="calibrated", legal_tps=stack.legal_tps)
    candidate = scorer.evaluate(spec, microbatches=batches)
    if candidate is None:
        return None, dict(status="infeasible", stop_reason="layout_or_migration")
    target = candidate.layout
    peaks = _memory(target, estimator, budget)
    old_state = {r: scorer._local_params(stage) * 18 for rep in source.replicas
                 for stage in rep.stages for r in stage.tp_ranks}
    recovery = scorer._streamed_peak(candidate, old_state, args.bounded_wave_bytes)
    if peaks["headroom_gib"] < 0 or recovery["predicted_recovery_peak_bytes"] > recovery_limit_bytes:
        reason = ("recovery_memory" if recovery["predicted_recovery_peak_bytes"] > recovery_limit_bytes
                  else "steady_memory")
        return None, dict(status="infeasible", stop_reason=reason, rejected_layout=target.to_dict(),
                          **peaks, **recovery)
    return target, dict(status="selected", strategy="heuristic", evaluated=0, generated=0, truncated=False,
                        proof_scope="no_search", Q=candidate.q, R=candidate.r, J=candidate.j,
                        Q_components=candidate.q_components, R_components=candidate.r_components,
                        predicted_step_s=args.global_batch_size / candidate.q, **recovery)


def _select(source, victims, schema, args, library, memory, budget, recovery_limit_bytes):
    stack = engine._cold_start_stack(args, survivors=len(source.active_ranks) - len(victims))
    if library:
        stack, _ = engine._apply_calibration_overrides(
            stack, library, world_size=len(source.active_ranks),
            survivor_count=len(source.active_ranks) - len(victims))
    if not victims:
        components = stack.qmodel.step_components(source)
        step = sum(components.values())
        q = args.global_batch_size / step
        return source, dict(status="idle_only", strategy="unchanged", predicted_step_s=step, Q_components=components,
                            Q=q, R=0.0, J=q * stack.hazard.h(0), evaluated=0, truncated=False,
                            generated=0, stop_reason="idle_only", proof_scope="no_decision",
                            Q_star=q, U=0., remaining_upper_j=0., optimality_gap=0., proven_optimal=None)

    def search(cap):
        return decide(
            source=source, failed_ranks=victims, param_schema=schema, model_dims=stack.model_dims,
            gbs=args.global_batch_size, mbs=args.micro_batch_size, qmodel=stack.qmodel, rmodel=stack.rmodel,
            hazard=stack.hazard, legal_tps=getattr(args, "legal_tps", stack.legal_tps),
            bw_lb=stack.bw_lb, ranks_per_node=8,
            hbm_bytes_per_gpu=cap, stage_memory_bytes=memory, materialize_plan=False,
            config=SearchConfig(budget_ms=math.inf, max_evaluations=engine.DEFAULT_MAX_EVALUATIONS,
                                global_uniform=getattr(args, "global_uniform", False),
                                initial_pp=getattr(args, "initial_pp", 8),
                                allow_node0_idle=getattr(args, "allow_node0_idle", False),
                                force_uniform_pp=getattr(args, "force_uniform_pp", None),
                                bounded_wave_bytes=getattr(args, "bounded_wave_bytes", 0),
                                recovery_limit_bytes=recovery_limit_bytes if cap is not None else None),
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
        evaluations_by_strategy=out.counts_by_class,
        predicted_peak_bytes=selected["predicted_peak_bytes"],
        **{k: selected[k] for k in ("predicted_recovery_peak_bytes", "recovery_peak_ranks",
                                   "recovery_peak_components")},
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


def minimum_copies(source, victims) -> int:
    """Count surviving copies of the least-replicated TP slice before the repair.

    The common grid exactly resolves every fractional TP boundary. The first
    and last layer cover input and output parameters respectively.
    """
    width = math.lcm(*(stage.tp_size for rep in source.replicas for stage in rep.stages))
    counts = [[len(source.replicas)] * width for _ in range(source.num_layers)]
    for rep in source.replicas:
        for stage in rep.stages:
            stride = width // stage.tp_size
            for i, rank in enumerate(stage.tp_ranks):
                if rank in victims:
                    for layer in range(stage.layer_start, stage.layer_end):
                        for part in range(i * stride, (i+1) * stride):
                            counts[layer][part] -= 1
    return min(map(min, counts))


def replay(model: str, pp: int, sequence: dict, mtti: int, budget: float, library: dict, *,
           smoke: bool = False, global_uniform: bool | None = None, dp_sync=None, ablation: str | None = None) -> dict:
    """Walk one sequence. A failure closes only this path. No later event is silently removed."""
    if smoke:
        if model != "14b" or pp != 2 or library:
            raise ValueError("expected scaled 14B smoke without library")
    elif (model == "14b") != bool(library):
        raise ValueError("14B requires a library, 32B uses only priors")
    args = model_args(model, mtti, smoke=smoke)
    select = _select
    if ablation is not None:
        if (ablation not in ABLATIONS or not global_uniform or smoke or sequence.get("schema_version") != 2
                or sequence["sequence_id"] != "A-11-w64" or sequence["world_size"] != 64):
            raise ValueError("ablation only supports 64-card A-11-w64")
        if ablation == "drop_group_planner":
            args.legal_tps = (4,)
        else:
            select = _heuristic
    v2 = global_uniform is not None
    if v2:
        if model != "14b" or pp != (2 if smoke else 8):
            raise ValueError("TP4 chain topology mismatch")
        args.global_batch_size = (256 if smoke else 1024 if sequence["sequence_id"].startswith("T4-")
                                  else 4 * sequence["world_size"])
        args.global_uniform, args.initial_pp, args.allow_node0_idle = global_uniform, pp, True
        args.dp_sync = None if smoke else (dp_sync or dp2_prior(library))
    gbs = args.global_batch_size
    if smoke:
        raw = layout(CHAIN_SMOKE_MODEL, 16, gbs=gbs)
        source = NonuniformParallelLayout.from_dict(raw)
    elif v2:
        source = NonuniformParallelLayout.from_dict(layout(
            dict(MODELS[model], tp=4, pp=pp), sequence["world_size"], gbs=gbs))
    else:
        source = initial_layout(model, pp, sequence["world_size"])
    schema = parameter_schema(args)
    events = []
    path = dict(model=model, world_size=sequence["world_size"], tp=4 if smoke or v2 else 8, pp=pp, dp=len(source.replicas), layers=args.num_layers,
                gbs=gbs, mtti_s=mtti, budget_gib=budget, hardware_bytes=HARDWARE_BYTES,
                sequence_id=sequence["sequence_id"], initial_layout=source.to_dict(), events=events,
                calibration="14b_e1" if library else "uncalibrated_prior",
                calibration_digest=digest(library) if library else None,
                provenance=library.get("provenance", {"all_costs": "prior"}),
                model_fingerprint=engine._model_fingerprint(args), param_schema_digest=param_schema_digest(schema),
                offline_evaluation_cap=engine.DEFAULT_MAX_EVALUATIONS, offline_deadline_ms=None)
    if model == "32b":
        path["prediction_reliability"] = "unreliable_uncalibrated_32b"
        path["hardware_bytes"] = P3_HARDWARE_BYTES
    else:
        external = 0
        if v2:
            profile = chain_hbm_profile(sequence["world_size"])
            path["recovery_profile"] = profile
            args.bounded_wave_bytes = profile["wave_mib"] * 2**20
            external = profile["reserve_bytes"]
        path.update(recovery_margin_bytes=RECOVERY_MARGIN_BYTES,
                    recovery_external_bytes=external,
                    recovery_limit_bytes=HARDWARE_BYTES - external - RECOVERY_MARGIN_BYTES)
        if "sync_probe" in library:
            path["provenance"] = dict(path["provenance"], dp_gradient_sync="measured_dp2_constant",
                                      dp_control_exposed_s=library["sync_probe"]["control_exposed_s"])
    if v2:
        initial = engine._cold_start_stack(args, survivors=len(source.active_ranks))
        if library:
            initial, _ = engine._apply_calibration_overrides(initial, library, world_size=len(source.active_ranks),
                                                             survivor_count=len(source.active_ranks))
            path["provenance"].update(dp_gradient_sync="peak_bytes_ring", dp_source=args.dp_sync["schema"])
        path.update(global_uniform=global_uniform, allow_node0_idle=True, dp_sync=args.dp_sync,
                    padded_vocab_size=args.padded_vocab_size, Q0=gbs/initial.qmodel.t_hat(source),
                    rank_mapping=rank_mapping(path["initial_layout"], sequence["world_size"]))
    alive = set(source.active_ranks)
    stream = sequence.get("schema_version") == 2
    if stream:
        path["fault_stream_version"] = 2
    if ablation:
        path["ablation"] = ablation
    for event in sequence["events"]:
        if stream:
            if source is None:
                events.append(dict(event, status="not_run", feasible=None, optimality_gap=None))
                continue
            event = resolve_event(event, source.active_ranks, alive, sequence["world_size"])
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
        if ablation in DROP_GROUP:
            victims = effective_victims(ablation, source, victims)
            row["dropped_group_ranks"] = sorted(victims)
        if stream:
            copies = minimum_copies(source, victims)
            row.update(dp_before=len(source.replicas), min_copies=copies, zero_copies=copies == 0)
            if not copies:
                row.update(status="coverage_gap", stop_reason="coverage_gap", feasible=False,
                           proven_optimal=False, dp=0)
                source = None
                continue
        estimator = engine._memory_estimator(args, source, library)
        if v2 and smoke:
            args.force_uniform_pp = 1 if event["fault_index"] == 1 else None
            row["force_uniform_pp"] = args.force_uniform_pp
        target, fields = select(source, victims, schema, args, library, estimator, budget,
                                path.get("recovery_limit_bytes", math.inf))
        row.update(fields, feasible=target is not None)
        if target is None:
            row.update(proven_optimal=False, stop_reason=fields.get("stop_reason", fields["status"]))
        if target is not None:
            active = set(target.active_ranks)
            if not active <= alive.intersection(source.active_ranks) - victims or target.total_num_microbatches != gbs:
                raise ValueError("planner resurrected an unavailable rank or changed GBS")
            peaks = _memory(target, estimator, budget)
            if (fields.get("predicted_peak_bytes", peaks["predicted_peak_bytes"]) != peaks["predicted_peak_bytes"]
                    or row["Q"] <= 0 or row["predicted_step_s"] <= 0
                    or not math.isclose(row["Q"] * row["predicted_step_s"], args.global_batch_size)
                    or not math.isclose(row["Q"] * mtti * math.exp(-row["R"] / mtti), row["J"])):
                raise ValueError("inconsistent peak, Q, J or predicted step")
            row.update(layout=target.to_dict(), dp=len(target.replicas), active_ranks=sorted(active), idle_ranks=sorted(alive - active),
                       microbatches=[r.num_microbatches for r in target.replicas], **peaks)
            if v2:
                row.update(q_ratio=row["Q"]/path["Q0"], rank_mapping=rank_mapping(row["layout"], sequence["world_size"]),
                           replica_decrease=max(0, len(source.replicas)-len(target.replicas)))
                if initial.qmodel.dp_sync:
                    row["dp_gradient"] = initial.qmodel.dp_sync.describe(target)
                    if not math.isclose(row["dp_gradient"]["exposed_s"], row["Q_components"]["baseline_sync_s"]):
                        raise ValueError("inconsistent DP gradient charge")
            if not victims:
                # No active worker failed. The interrupted step is actually a normal step.
                peak = math.ceil(peaks["predicted_peak_bytes"])
                row.update(predicted_recovery_peak_bytes=peak, recovery_peak_ranks=peaks["peak_ranks"],
                           recovery_peak_components=dict(steady_bytes=peak, peak_bytes=peak))
            row["recovery_headroom_bytes"] = (path["hardware_bytes"] - path.get("recovery_external_bytes", 0)
                                             - row["predicted_recovery_peak_bytes"])
            if v2:
                groups = _process_group_specs_by_namespace(
                    target.build_topology(untied_embeddings=True), sequence_parallel=False)
                membership = dict.fromkeys(active, 0)
                for namespace in groups.values():
                    for group in namespace:
                        if len(group) > 1:
                            for rank in group:
                                membership[rank] += 1
                row["hbm_layout"] = dict(
                    world_size=path["world_size"], active=len(active), dp=len(target.replicas),
                    source_digest=digest(source.to_dict()), target_digest=digest(row["layout"]),
                    max_multi_rank_groups_excluding_world=max(membership.values()),
                    max_cross_node_peers=row["recovery_peak_components"].get("max_cross_node_peers", 0),
                    reserve_bytes=external, recovery_limit_bytes=path["recovery_limit_bytes"])
            if row["headroom_gib"] < 0:
                raise ValueError("selected layout exceeds the requested cap")
        source = target
    return path


def path_averages(path: dict) -> dict:
    """Average all post-fault intervals, including the last and idle-only events."""
    events = path["events"]
    if not events or not all(e["feasible"] for e in events):
        return dict(mean_event_q_ratio=None, mean_600s_q_ratio=None, effective_600s_q_ratio=None)
    # Each event owns exactly 600 s, even when the path was selected at another MTTI.
    # The constant weight cancels. Charge predicted net R only in the separate effective rate.
    mean = math.fsum(e["q_ratio"] for e in events) / len(events)
    useful = math.fsum(e["q_ratio"] * max(0., 600 - e["R"]) for e in events)
    return dict(mean_event_q_ratio=mean, mean_600s_q_ratio=mean,
                effective_600s_q_ratio=useful / (600 * len(events)))


def _summary(path, file, verified):
    events = path["events"]
    worst = min((e for e in events if e["feasible"]), key=lambda e: e["headroom_gib"], default=None)
    transient_worst = max((e for e in events if e["feasible"]),
                          key=lambda e: e["predicted_recovery_peak_bytes"], default=None)
    failure = next((e for e in events if e["feasible"] is False), None)
    blocked = [e["fault_index"] for e in events
               if any(r == 0 or (r < 8 and not verified) for r in e.get("failed_ranks", []))]
    low = [e["fault_index"] for e in events if e["feasible"] and e["headroom_gib"] < 1]
    transient = [e["fault_index"] for e in events if e["feasible"]
                 and e["recovery_headroom_bytes"] < path.get("recovery_margin_bytes", 0)]
    return dict(
        final_active=len(events[-1]["active_ranks"]) if events and events[-1]["feasible"] else None,
        retirements=sum(e.get("strategy") == "drop_replica" for e in events),
        replica_decrease=sum(e.get("replica_decrease", 0) for e in events),
        global_repairs=sum(e.get("strategy") == "global_uniform_repair" for e in events),
        **(path_averages(path) if "Q0" in path else {}),
        final_q_ratio=events[-1].get("q_ratio") if events else None,
        rank0_idle_events=[e["fault_index"] for e in events if 0 in e.get("idle_ranks", [])],
        recovery_overflow_events=transient,
        max_recovery_peak_bytes=transient_worst and transient_worst["predicted_recovery_peak_bytes"],
        worst_recovery_fault_index=transient_worst and transient_worst["fault_index"],
        max_gap=max((e["optimality_gap"] for e in events if e.get("optimality_gap") is not None), default=None),
        unproven_events=[e["fault_index"] for e in events if e.get("proven_optimal") is False],
        file=file, sequence_id=path["sequence_id"], pp=path["pp"], mtti_s=path["mtti_s"],
        budget_gib=path["budget_gib"], events=len(events), lost_cards=sum(len(e.get("failed_ranks", [])) for e in events),
        idle_only=sum(e["status"] == "idle_only" for e in events),
        first_failure=failure and failure["fault_index"],
        failure_reason=failure and failure.get("stop_reason", failure["status"]),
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
    env = chain_environment()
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
