"""Fixed ResiHP and previous winner geometries for separate 8b, 32-card comparisons."""
import json

import torch
from experiments.e2e_eval.config import ATOMIC, MODELS, layout
from hcu_megatron.features_manager.nonuniform import nonuniform_recovery_engine as engine

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout
from megatron.core.nonuniform_parallel_recovery_policy import RecoveryAction, RecoveryDecision
from megatron.core.recovery_decision.constraints import RecoveryConstraintChecker
from megatron.core.recovery_decision.layout_gen import layout_from_spec
from megatron.core.recovery_decision.search import RecoverySearch
from megatron.core.recovery_decision.templates import proportional_shrink_idle


def _source():
    return NonuniformParallelLayout.from_dict(layout(MODELS["8b"], 32))


def _template(source, selection):
    spec, = proportional_shrink_idle(source, {13}, (1, 2, 4), 8)
    if selection == "top1":
        # The frozen pre-release winner, including physical rank order.
        stages = ((0, 1, 1, (15,)), (1, 6, 2, (12, 14)), (6, 17, 4, (8, 9, 10, 11)),
                  (17, 27, 4, (4, 5, 6, 7)), (27, 36, 4, (0, 1, 2, 3)))
        return ((0, 15, stages), (1, 17, spec[1][2]))
    damaged = spec[0][2]
    if ([(lo, hi, tp) for lo, hi, tp, _ in damaged] != [(0, 11, 4), (11, 21, 4), (21, 31, 4), (31, 36, 2)]
            or damaged[-1][3] != (12, 14)):
        raise ValueError("unexpected ResiHP rank-13 geometry")
    return spec


def check_pin_memory(spec: dict, args) -> None:
    """Check worst occupancy on every active card before the first training step."""
    if (args.micro_batch_size != 1 or args.global_batch_size != 32 or args.sequence_parallel
            or args.timing_log_level != 0 or spec.get("comparison_overlap") not in ("on", "off")
            or args.overlap_grad_reduce != (spec["comparison_overlap"] == "on")):
        raise ValueError("fixed runs require MBS1/GBS32, no SP, matching gradient overlap and timing level 0")
    source = _source()
    target = layout_from_spec(_template(source, spec["pin_resihp"]))
    if args.rank not in target.active_ranks:
        return
    memory = engine._memory_estimator(args, source, getattr(args, "recovery_calibration_data", None) or {})
    # Both frozen allocations saturate their pipeline slots and therefore
    # bound the peak for other positive splits of the same global batch.
    predicted, = [memory.for_replica_stage(stage, replica) for replica in target.replicas
                  for stage in replica.stages if args.rank in stage.tp_ranks]
    free, total = torch.cuda.mem_get_info()
    available = min(total, free + torch.cuda.memory_reserved())
    safe = min(available, engine._recovery_hbm_bytes_per_gpu()) * memory.hbm_budget_fraction
    print(json.dumps(dict(event="pin_memory_check", pin_resihp=spec["pin_resihp"], rank=args.rank,
                          predicted_peak_bytes=predicted, available_bytes=available,
                          safe_available_bytes=safe, fits=predicted <= safe)), flush=True)
    if predicted > safe:
        raise RuntimeError(f"pin_resihp rank {args.rank}: predicted {predicted} bytes exceed safe HBM {safe}")


def price_pin(source, param_schema, stack, memory, budget, physical, selection, calibration):
    """Score every positive split using planner Q/R/J and the same migration constraints."""
    if selection not in ("equal", "optimal", "top1"):
        raise ValueError("unknown comparison mode")
    spec = _template(source, selection)
    # Respect both the normal planning budget and physical headroom.
    checker = RecoveryConstraintChecker(
        source=source, failed_ranks={13}, model_dims=stack.model_dims, global_batch_size=32,
        micro_batch_size=1, hbm_bytes_per_gpu=min(physical, budget), stage_memory_bytes=memory,
        ranks_per_node=stack.qmodel.node_size,
    )
    search = RecoverySearch(
        source=source, failed_ranks={13}, param_schema=param_schema, checker=checker,
        qmodel=stack.qmodel, rmodel=stack.rmodel, hazard=stack.hazard, bw_lb=stack.bw_lb,
        mode="calibrated", legal_tps=stack.legal_tps,
    )
    cap = search.evaluate(spec)
    rows = {n: search.evaluate(spec, microbatches=(n, 32 - n)) for n in range(1, 32)}
    if any(row is None for row in rows.values()) or cap is None:
        raise ValueError("pin_resihp failed migration, topology or physical HBM safety checks")
    optimal = max(rows.values(), key=lambda row: row.j)
    chosen = optimal if selection == "optimal" else rows[spec[0][1]]
    peak = max(checker.estimate_bytes(s, r) for r in chosen.layout.replicas for s in r.stages)
    safe = budget * memory.hbm_budget_fraction
    report = dict(
        event="diagnostic_layout_pin", pin_resihp=selection, target=chosen.layout.to_dict(),
        microbatches=chosen.microbatches, optimal_microbatches=optimal.microbatches,
        cap_microbatches=cap.microbatches, recovery_microbatches=chosen.recovery_microbatches,
        predicted_step_s=32 / chosen.q, predicted_peak_bytes=peak,
        budget_bytes=budget, safe_budget_bytes=safe, production_eligible=peak <= safe,
        idle_ranks=sorted(checker.survivors - set(chosen.layout.active_ranks)),
        calibration=calibration, MTTI=stack.hazard.h(0), Q=chosen.q, R=chosen.r, J=chosen.j,
        Q_components=chosen.q_components, R_components=chosen.r_components,
    )
    return chosen, report


def install_pin(spec: dict) -> None:
    """Install only for the explicit atomic rank-13 comparison in this worker."""
    selection = spec["pin_resihp"]
    if (selection not in ("equal", "optimal", "top1")
            or (spec["mode"], spec["model_name"], spec["world_size"], spec["case_id"], spec["method"])
            != (ATOMIC, "8b", 32, "single_gpu", "soft")
            or [f["kill_ranks"] for f in spec["faults"]] != [[13]]):
        raise ValueError("pin_resihp requires an 8b/32 SOFT single_gpu rank-13 experiment")

    def replay(source, failed, args, param_schema, budget_ms):
        if failed != {13} or source.to_dict() != _source().to_dict():
            raise ValueError("pin_resihp source/fault mismatch")
        stack, library, note = engine._planner_inputs(source, failed, args)
        chosen, report = price_pin(
            source, param_schema, stack, engine._memory_estimator(args, source, library),
            engine._recovery_hbm_bytes_per_gpu(), torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory,
            selection, note,
        )
        print(json.dumps(report, sort_keys=True), flush=True)
        return RecoveryDecision(RecoveryAction.RECONFIGURE, source, chosen.layout, failed, (),
                                f"pin_resihp {selection} {note}")

    engine._planner_decision = replay
