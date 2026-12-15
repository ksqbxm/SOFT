"""Shared bounded planner entry and isolated CPU observer of live chain decisions."""
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from ..nonuniform_parallel_layout import NonuniformParallelLayout, ParameterSemanticId
from ..nonuniform_parallel_migration import ParameterSpec, param_schema_digest
from .compiler import decide
from .search import SearchConfig
from .stack import (
    DEFAULT_BUDGET_MS,
    DEFAULT_MAX_EVALUATIONS,
    MULTI_FAULT_BUDGET_MS,
    _apply_calibration_overrides,
    _cold_start_stack,
    _memory_estimator,
)


def bounded_search(source, failed, args, schema, stack, library, budget_ms, hbm, calibration,
                   *, recovery_limit_bytes=None, force_uniform_pp=None):
    """Run exactly the live planner with a finite deadline, without device imports."""
    return decide(
        source=source, failed_ranks=failed, param_schema=schema, model_dims=stack.model_dims,
        gbs=args.global_batch_size, mbs=args.micro_batch_size, qmodel=stack.qmodel,
        rmodel=stack.rmodel, hazard=stack.hazard, bw_lb=stack.bw_lb, legal_tps=stack.legal_tps,
        hbm_bytes_per_gpu=hbm, stage_memory_bytes=_memory_estimator(args, source, library),
        config=SearchConfig(budget_ms=budget_ms, max_evaluations=DEFAULT_MAX_EVALUATIONS,
                            calibration=calibration, recovery_limit_bytes=recovery_limit_bytes,
                            global_uniform=getattr(args, "global_uniform", False),
                            initial_pp=getattr(args, "initial_pp", 8),
                            allow_node0_idle=getattr(args, "allow_node0_idle", False),
                            bounded_wave_bytes=getattr(args, "bounded_wave_bytes", 0),
                            force_uniform_pp=force_uniform_pp),
        ranks_per_node=stack.qmodel.node_size, materialize_plan=False,
    )


def observe(source, event, args, schema, library, hbm, *, recovery_limit_bytes=None, ablation=None):
    """Compare an actual lookup with an independent decision under the same policy."""
    victims = frozenset(event["active_victims"])
    report = dict(fault_index=event["fault_index"], active_victims=sorted(victims),
                  executed_layout=event["layout"], online_layout=None, online_match=False)
    if not victims:
        return dict(report, status="idle_only", online_layout=source, online_match=source == event["layout"],
                    online_elapsed_s=0.0)
    started = time.perf_counter()
    try:
        layout = NonuniformParallelLayout.from_dict(source)
        if ablation is not None:
            from experiments.e2e_eval.chain_ablation import effective_victims

            report["ablation"] = ablation
            victims = effective_victims(ablation, layout, victims)
            if ablation != "drop_group_planner":
                from experiments.e2e_eval.chain_planner import GIB, _heuristic

                target, fields = _heuristic(layout, victims, schema, args, library,
                                            _memory_estimator(args, layout, library),
                                            hbm / GIB, recovery_limit_bytes)
                online = target.to_dict() if target is not None else None
                return dict(report, status=fields["status"], stop_reason=fields.get("stop_reason"),
                            evaluated=0, generated=0, truncated=False, proof_scope="no_search",
                            online_layout=online, online_match=online == event["layout"],
                            online_elapsed_s=time.perf_counter() - started)
        survivors = len(layout.active_ranks) - len(victims)
        stack = _cold_start_stack(args, survivors=survivors)
        if library:
            stack, _ = _apply_calibration_overrides(
                stack, library, world_size=len(layout.active_ranks), survivor_count=survivors)
        if ablation == "drop_group_planner":
            stack = replace(stack, legal_tps=(4,))
        budget = DEFAULT_BUDGET_MS if len(victims) == 1 else MULTI_FAULT_BUDGET_MS
        result = bounded_search(layout, victims, args, schema, stack, library, budget, hbm,
                                "calibration=hit" if library else "calibration=miss",
                                recovery_limit_bytes=recovery_limit_bytes, force_uniform_pp=event.get("force_uniform_pp"))
        out = result.outcome
        report.update(status="selected" if result.ok else "failed", budget_ms=budget,
                      evaluated=out.evaluated, truncated=out.truncated,
                      **out.certificate(stack.hazard.h(0)))
        if result.ok:
            target = result.new_layout.to_dict()
            report.update(online_layout=target, online_match=target == event["layout"])
    except Exception as exc:
        # A failed shadow must be visible, and must never become the live decision.
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    report["online_elapsed_s"] = time.perf_counter() - started
    return report


def main() -> None:
    """Receive only verified event indices from the worker, never modify its decision."""
    from experiments.e2e_eval.config import write_json

    job = json.loads(sys.stdin.readline())
    schema = {ParameterSemanticId(**key): ParameterSpec(**dict(fields, logical_shape=tuple(fields["logical_shape"])))
              for key, fields in job["schema"]}
    table = job["table"]
    actual = param_schema_digest(schema)
    args = SimpleNamespace(**job["args"])
    args.global_uniform = table.get("global_uniform", False)
    args.initial_pp = table.get("pp", 8)
    args.bounded_wave_bytes = table.get("recovery_profile", {}).get("wave_mib", 0) * 2**20
    args.allow_node0_idle = table.get("allow_node0_idle", False)
    if "dp_sync" in table:
        args.dp_sync = table["dp_sync"]
    for line in sys.stdin:
        index = int(line)
        if not index:
            return
        event = table["events"][index - 1]
        source = table["initial_layout"] if index == 1 else table["events"][index - 2]["layout"]
        result = observe(source, event, args, schema, job["library"], job["hbm"],
                         recovery_limit_bytes=table.get("recovery_limit_bytes"), ablation=table.get("ablation"))
        result.update(param_schema_digest=actual, schema_match=actual == table.get("param_schema_digest"))
        write_json(Path(job["out"]) / f"{index}.json", result)


if __name__ == "__main__":
    main()
