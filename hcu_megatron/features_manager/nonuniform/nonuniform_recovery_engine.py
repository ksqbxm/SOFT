"""Translate a recovery fault into a bounded planner decision.

Survivors exchange schemas and agree on the coordinator decision before world replacement.
"""

import json
import os

import torch
import torch.distributed as dist
from megatron.core.nonuniform_parallel_layout import (
    cross_node_tp_group_count, migration_is_feasible)
from megatron.core.nonuniform_parallel_recovery_policy import (
    RecoveryAction, RecoveryDecision, validate_fault_schedule,
    validate_first_fault_fits_hbm, validate_vocab_padding)
from megatron.core.recovery_decision.stack import \
    ANCHOR_TFLOPS as ANCHOR_TFLOPS
from megatron.core.recovery_decision.stack import DEFAULT_BUDGET_MS
from megatron.core.recovery_decision.stack import \
    DEFAULT_CALIBRATION_ROOT as DEFAULT_CALIBRATION_ROOT
from megatron.core.recovery_decision.stack import DEFAULT_MAX_EVALUATIONS
from megatron.core.recovery_decision.stack import \
    DEFAULT_MTTI_SECONDS as DEFAULT_MTTI_SECONDS
from megatron.core.recovery_decision.stack import \
    DEFAULT_P2P_SPEC_BYTES_PER_S as DEFAULT_P2P_SPEC_BYTES_PER_S
from megatron.core.recovery_decision.stack import \
    MEASURED_BEST_TFLOPS as MEASURED_BEST_TFLOPS
from megatron.core.recovery_decision.stack import (
    MULTI_FAULT_BUDGET_MS, _apply_calibration_overrides, _cold_start_stack)
from megatron.core.recovery_decision.stack import \
    _ColdStartStack as _ColdStartStack
from megatron.core.recovery_decision.stack import (_gpt_model_shape,
                                                   _memory_estimator)
from megatron.core.recovery_decision.stack import _merge_tau as _merge_tau
from megatron.core.recovery_decision.stack import \
    _model_fingerprint as _model_fingerprint
from megatron.core.recovery_decision.stack import \
    _validate_cross_layout_sync as _validate_cross_layout_sync
from megatron.core.recovery_decision.stack import \
    calibration_library_path_for_args
from megatron.core.recovery_decision.stack import \
    validate_recovery_startup as validate_recovery_startup

# Budget includes modeled activations and leaves room for allocator/runtime overhead.
RECOVERY_HBM_FRACTION = 0.7

# Engine selection constants consumed by the feature's argument validation
# (the old engine module's names, reborn over the two live implementations).
ENGINE_STUB = "stub"
ENGINE_PLANNER = "planner"

# Tokenizer types the hcu build_tokenizer wrapper pads with the rank's LOCAL
# TP (hcu_megatron/core/tokenizers/utils/build_tokenizer.py). Megatron core
# pads with the layout's TP lcm instead, which agrees on every rank.
_LOCAL_TP_PADDED_TOKENIZERS = ("Llama3Tokenizer", "QwenTokenizer")


def _recovery_hbm_bytes_per_gpu() -> float:
    """Per-card HBM budget for recovered stages (same card model everywhere,
    so every survivor computes the same budget)."""
    total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    budget = total * RECOVERY_HBM_FRACTION
    prealloc_gib = int(os.environ.get("NU_PREALLOC_VRAM_GB", "0") or 0)
    return min(budget, prealloc_gib * 2**30) if prealloc_gib > 0 else budget


def _planner_hbm_limit(library) -> float:
    """Apply the chain cap once, independently of the 8B B7 estimator."""
    budget = _recovery_hbm_bytes_per_gpu()
    return min(budget, 30.6 * 2**30) if library.get("model_name") == "14b" else budget


def _validate_vocab_padding(args, layout) -> None:
    if getattr(args, "tokenizer_type", None) not in _LOCAL_TP_PADDED_TOKENIZERS:
        return
    from types import SimpleNamespace

    from megatron.training.global_vars import get_tokenizer

    from hcu_megatron.core.tokenizers.utils.build_tokenizer import \
        _vocab_size_with_padding

    orig_vocab_size = get_tokenizer().vocab_size
    validate_vocab_padding(
        layout,
        lambda tp: _vocab_size_with_padding(
            orig_vocab_size,
            SimpleNamespace(
                make_vocab_size_divisible_by=args.make_vocab_size_divisible_by,
                tensor_model_parallel_size=tp,
                rank=-1,
            ),
            logging_enabled=False,
        ),
    )


def _param_schema_from_model(source_layout, rank, model, *, local_only=False):
    from functools import partial

    from megatron.core.nonuniform_parallel_layout import \
        semantic_id_for_dense_gpt_parameter_name
    from megatron.core.nonuniform_parallel_recovery_landing import (
        _collect_local_parameter_records, _derive_param_schema,
        _gather_param_schema)

    chunks = model if isinstance(model, (list, tuple)) else [model]
    coordinates = source_layout.stage_rank(rank)
    stage = source_layout.get_replica(coordinates.replica_id).stages[coordinates.stage_id]
    records = _collect_local_parameter_records(
        chunks, semantic_id_for_param_name=partial(
            semantic_id_for_dense_gpt_parameter_name, decoder_layer_offset=stage.layer_start,
        ),
    )
    local_schema = _derive_param_schema(source_layout, rank, records)
    if dist.is_initialized() and not local_only:
        # Merge semantics from every survivor before coordinator-only search.
        return _gather_param_schema(local_schema)
    return local_schema


def _check_surviving_coverage(source_layout, failed):
    if not migration_is_feasible(source_layout, failed):
        raise RuntimeError(
            "COVERAGE_GAP: failed ranks "
            f"{sorted(failed)} leave some layer without a surviving owner; "
            "physically unrecoverable (design §10-3 ①)"
        )


def decide_recovery_via_store(source_layout, failed_ranks, model, args, store):
    """Use only surviving hosts until the final active world is known."""
    import hashlib
    from dataclasses import asdict

    from megatron.core.nonuniform_parallel_layout import (
        NonuniformParallelLayout, ParameterSemanticId, ReplicaMicrobatchPlan)
    from megatron.core.nonuniform_parallel_migration import ParameterSpec

    if hasattr(args, "_chain_targets"):
        from .chain_table import lookup

        return lookup(source_layout, failed_ranks, args, store)
    _check_surviving_coverage(source_layout, frozenset(failed_ranks))
    members = sorted(set(source_layout.active_ranks) - set(failed_ranks))
    rank = args.rank
    try:
        schema = _param_schema_from_model(source_layout, rank, model, local_only=True)
        local = [[asdict(key), asdict(value)] for key, value in schema.items()]
    except Exception as exc:
        local = f"{type(exc).__name__}: {exc}"
    store.set(f"schema/{rank}", json.dumps(local))
    if rank == members[0]:
        try:
            if not migration_is_feasible(source_layout, frozenset(failed_ranks)):
                raise RuntimeError(f"COVERAGE_GAP: no surviving owner for all slices after {sorted(failed_ranks)}")
            merged = {}
            for peer in members:
                rows = json.loads(store.get(f"schema/{peer}"))
                if isinstance(rows, str):
                    raise ValueError(f"rank {peer}: {rows}")
                for key, fields in rows:
                    key = ParameterSemanticId(**key)
                    fields["logical_shape"] = tuple(fields["logical_shape"])
                    spec = ParameterSpec(**fields)
                    if merged.setdefault(key, spec) != spec:
                        raise ValueError(f"inconsistent schema for {key} from rank {peer}")
            budget = DEFAULT_BUDGET_MS if len(failed_ranks) == 1 else MULTI_FAULT_BUDGET_MS
            decision = _planner_decision(source_layout, frozenset(failed_ranks), args, merged, budget)
            message = dict(layout=decision.target_layout.to_dict(), action=decision.action.value,
                           retired=decision.retired_replica_ids, reason=decision.reason,
                           plans={k: asdict(v) for k, v in (decision.planner_microbatch_plans or {}).items()})
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
        store.set("decision", json.dumps(message))
    message = json.loads(store.get("decision"))
    if isinstance(message, str):
        raise RuntimeError(f"coordinator recovery search failed: {message}")
    target = NonuniformParallelLayout.from_dict(message["layout"])
    decision = RecoveryDecision(RecoveryAction(message["action"]), source_layout, target,
                                frozenset(failed_ranks), tuple(message["retired"]), message["reason"],
                                {int(k): ReplicaMicrobatchPlan(**v) for k, v in message["plans"].items()} or None)
    digest = hashlib.sha256(json.dumps(target.to_dict(), sort_keys=True).encode()).hexdigest()
    store.set(f"agreement/{rank}", digest)
    if rank == members[0]:
        agreed = all(store.get(f"agreement/{peer}").decode() == digest for peer in members)
        store.set("agreed", "1" if agreed else "0")
    if store.get("agreed") != b"1":
        raise RuntimeError("store recovery decisions diverged across survivors")
    return decision


def verify_recovery_decision_agreement(decision, *, group=None) -> None:
    """Verify the decoded target layout before replacing any subgroups."""
    if not dist.is_initialized():
        return
    import hashlib

    payload = json.dumps(decision.target_layout.to_dict(), sort_keys=True)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    gathered = [None] * dist.get_world_size(group)
    dist.all_gather_object(gathered, digest)
    distinct = sorted(set(gathered))
    if len(distinct) > 1:
        raise RuntimeError(
            "recovery planner decisions diverged across survivors "
            f"({len(distinct)} distinct target layouts); refusing to rebuild "
            "a world on disagreement instead of hanging in subgroup "
            "construction"
        )


def decide_recovery(
    source_layout,
    failed_ranks,
    model=None,
    args=None,
    param_schema=None,
    budget_ms: float | None = None,
):
    """Executor seam: one fault -> policy-contract decision (pure CPU).

    Dispatches on ``args.recovery_engine``: ``stub`` (the arg default)
    delegates to the restored deterministic stub engine; ``planner`` runs the
    rebuilt decision layer (cold-start until calibration lands). ``model``
    (live chunks) and ``args`` arrive positionally from the wiring call site;
    the param schema is derived from the live parameters via the landing
    capture unless an explicit ``param_schema`` is supplied.
    """
    engine = getattr(args, "recovery_engine", ENGINE_STUB) if args is not None else ENGINE_STUB
    if engine == ENGINE_STUB:
        from megatron.core.nonuniform_parallel_recovery_stub import \
            decide_recovery as stub_decide_recovery

        return stub_decide_recovery(source_layout, failed_ranks)
    failed = frozenset(failed_ranks)
    if budget_ms is None:
        budget_ms = DEFAULT_BUDGET_MS if len(failed) == 1 else MULTI_FAULT_BUDGET_MS
    _check_surviving_coverage(source_layout, failed)
    if args is None:
        raise ValueError("decide_recovery needs args (call-site wiring provides it)")
    if param_schema is None:
        if model is None:
            raise ValueError(
                "decide_recovery needs the live model to derive the param schema"
            )
        param_schema = _param_schema_from_model(source_layout, args.rank, model)

    distributed = dist.is_initialized()
    if not distributed:
        return _planner_decision(source_layout, failed, args, param_schema, budget_ms)

    # All survivors take the same collective, including when the coordinator
    # finds no feasible layout. Rank zero is relative to the rebuilt world.
    message = [None]
    if dist.get_rank() == 0:
        try:
            message[0] = _planner_decision(source_layout, failed, args, param_schema, budget_ms)
        except Exception as exc:
            message[0] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(message, src=0)
    if isinstance(message[0], str):
        raise RuntimeError(f"coordinator recovery search failed: {message[0]}")
    return message[0]


def _planner_inputs(source_layout, failed, args):
    """Resolve the same cost coefficients for online search and fixed-layout diagnostics."""
    stack = _cold_start_stack(args, survivors=len(source_layout.active_ranks) - len(failed))
    lib_path = calibration_library_path_for_args(args)
    try:
        from megatron.core.recovery_decision.calibration import \
            CalibrationLibrary

        library_data = getattr(args, "recovery_calibration_data", None) or CalibrationLibrary.load(lib_path).data
    except (OSError, ValueError):
        if getattr(args, "recovery_calibration_mode", None) == "require":
            raise
        library_data = {}
        calibration_note = "calibration=miss"
    else:
        stack, provenance = _apply_calibration_overrides(
            stack, library_data, world_size=len(source_layout.active_ranks),
            survivor_count=len(source_layout.active_ranks) - len(failed),
        )
        calibration_note = "calibration=" + ",".join(
            f"{section}:{source}"
            for section, source in sorted(provenance.items())
        )

    return stack, library_data, calibration_note


def _planner_decision(source_layout, failed, args, param_schema, budget_ms):
    from megatron.core.recovery_decision.online import bounded_search

    stack, library_data, calibration_note = _planner_inputs(source_layout, failed, args)
    decision = bounded_search(
        source_layout, failed, args, param_schema, stack, library_data,
        budget_ms, _planner_hbm_limit(library_data), calibration_note,
    )
    if not decision.ok:
        print(json.dumps(dict(event="recovery_search", failed_ranks=sorted(failed),
                              truncated=decision.outcome.truncated, evaluated=decision.outcome.evaluated,
                              **decision.outcome.certificate(stack.hazard.h(0)))), flush=True)
        raise RuntimeError(f"no recovery incumbent: {decision.outcome.stop_reason}")
    for row in decision.outcome.candidates:
        print(json.dumps(dict(row, event="recovery_candidate"), sort_keys=True), flush=True)
    selected = next(row for row in decision.outcome.candidates
                    if row["layout"] == decision.new_layout.to_dict() and row["J"] == decision.outcome.best.j)
    print(json.dumps(dict(
        event="recovery_search", truncated=decision.outcome.truncated, failed_ranks=sorted(failed),
        selected=dict(target=selected["layout"], **{k: selected[k] for k in (
            "predicted_peak_bytes", "predicted_step_s", "microbatches", "Q", "R", "J", "MTTI", "calibration",
        )}),
        evaluated=decision.outcome.evaluated, counts_by_class=decision.outcome.counts_by_class,
        remaining_classes=decision.outcome.remaining_classes,
        **decision.outcome.certificate(stack.hazard.h(0)),
        elapsed_ms=decision.outcome.elapsed_ms, selected_layout=decision.new_layout.to_dict(),
        selected_microbatches=decision.outcome.best.microbatches,
    ), sort_keys=True), flush=True)
    retired = tuple(sorted({r.replica_id for r in source_layout.replicas}
                           - {r.replica_id for r in decision.new_layout.replicas}))
    cross_node = cross_node_tp_group_count(decision.new_layout, stack.qmodel.node_size)
    return RecoveryDecision(
        action=RecoveryAction.RECONFIGURE,
        source_layout=source_layout,
        target_layout=decision.new_layout,
        failed_ranks=failed,
        retired_replica_ids=retired,
        planner_microbatch_plans=decision.recovery_microbatch_plans,
        reason=(
            f"recovery_decision v1 [{decision.mode_label}] "
            f"evaluated={decision.outcome.evaluated} "
            f"pruned={decision.outcome.skipped_by_pruning} "
            f"budget_ms={budget_ms} {calibration_note} "
            f"decide_ms={decision.outcome.elapsed_ms:.0f} "
            f"cross_node_tp_groups={cross_node}"
        ),
    )


def _scheduled_faults(args) -> tuple:
    elastic = getattr(args, "nonuniform_parallel_prototype_elastic", None)
    return tuple(getattr(elastic, "faults", ()) or ())


def install_recovery_engine(*, args, runtime, model=None):
    """Startup seam: validate the scheduled fault chain, install the engine.

    Returns ``(engine, artifacts)`` mirroring the pre-rebuild contract the
    executor consumes. The stub path loads the YAML fault table, replays the
    whole chain against the source layout (misconfiguration fails HERE, not
    mid-flight), installs the deterministic engine, and returns
    ``(engine, None)``. The planner path has no offline compile table any
    more — the compile runs inline per fault in :func:`decide_recovery` — so
    it validates per-fault coverage plus a structural chain walk and returns
    ``(ENGINE_PLANNER, None)``; there are no startup compile artifacts.
    Both engines first run the launch fail-fast checks (fault schedule,
    vocab padding); the planner also checks the first fault against the
    recovery HBM budget.
    """
    engine_name = str(getattr(args, "recovery_engine", ENGINE_STUB) or ENGINE_STUB)
    # Only a verified agent-owned store may outlive a sibling worker on node zero.
    verified = False
    proof = os.environ.get("SOFT_CHAIN_NODE0_RECEIPT")
    library = getattr(args, "recovery_calibration_data", None) or {}
    # The directed 16-rank chain smoke has no library and exits rank 7.
    # It needs exactly the same independent agent-store receipt as the full chain.
    chain = os.environ.get("SOFT_CHAIN_TABLE")
    if proof and engine_name == ENGINE_PLANNER and (chain or library.get("model_name") == "14b"):
        from pathlib import Path

        from experiments.e2e_eval.node0_evidence import checked_probe

        verified = int(os.environ.get("LOCAL_WORLD_SIZE", "0")) == 8 and checked_probe(Path(proof))
    validate_fault_schedule(
        _scheduled_faults(args),
        iterations_to_skip=getattr(args, "iterations_to_skip", None),
        eval_iters=getattr(args, "eval_iters", 0),
        eval_interval=getattr(args, "eval_interval", None),
        verified_agent_store=verified,
    )
    _validate_vocab_padding(args, runtime.topology.layout)
    if engine_name == ENGINE_STUB:
        from megatron.core.nonuniform_parallel_recovery_stub import (
            set_active_recovery_engine, validate_stub_fault_table)

        stub = validate_stub_fault_table(
            args.nonuniform_parallel_prototype_elastic_config,
            source_layout=runtime.topology.layout,
        )
        set_active_recovery_engine(stub)
        print("recovery engine: stub (YAML-driven, deterministic)", flush=True)
        return stub, None
    if engine_name != ENGINE_PLANNER:
        raise ValueError(
            f"--recovery-engine must be {ENGINE_STUB} or {ENGINE_PLANNER}, "
            f"got {engine_name!r}"
        )
    faults = _scheduled_faults(args)
    validate_planner_coverage(args, faults)
    from megatron.core.recovery_decision.model_shape import stage_param_count

    layout = runtime.topology.layout
    shape = _gpt_model_shape(args)
    # The startup bound uses only state that is invariant under repartition.
    # Layout-dependent activation and resident peaks are checked per candidate.
    validate_first_fault_fits_hbm(
        layout, faults,
        stage_memory_bytes=lambda stage: stage_param_count(
            stage.num_layers, first=stage.layer_start == 0, last=stage.layer_end == layout.num_layers,
            model=shape, tp=stage.tp_size,
        ) * shape.bytes_factor / stage.tp_size,
        hbm_bytes_per_gpu=_planner_hbm_limit(library),
        ranks_per_node=int(os.environ.get("LOCAL_WORLD_SIZE", 8)),
    )
    # Structural chain walk (permissive by construction): every scheduled
    # kill set must live among the survivors of the previous fault. This is
    # a necessary condition under ANY legal recovery, so it never rejects a
    # runnable schedule; layout-specific coverage gates re-run at decision
    # time inside decide_recovery.
    survivors = set(runtime.topology.layout.active_ranks)
    for index, fault in enumerate(faults):
        failed = frozenset(fault.kill_ranks)
        unknown = sorted(failed - survivors)
        if unknown:
            raise ValueError(
                f"faults[{index}].kill_ranks are not present among the "
                f"survivors of the previous fault: {unknown}"
            )
        survivors -= failed
    if chain:
        from .chain_table import install

        # ParameterSpec encodes logical shapes, not TP-local sizes. Capture
        # the live schema once, with every owner still present, before t0.
        schema = _param_schema_from_model(layout, args.rank, model)
        capacity = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        install(args, layout, faults, schema, capacity, min(_planner_hbm_limit(library), 30.6 * 2**30))
        print(f"recovery engine: T3 table, bounded CPU shadow, scheduled_faults={len(faults)}", flush=True)
        return ENGINE_PLANNER, None
    print(
        f"recovery engine: planner (inline compile, cold-start) "
        f"scheduled_faults={len(faults)}",
        flush=True,
    )
    return ENGINE_PLANNER, None


def validate_planner_coverage(args, faults) -> None:
    """Feature-validation hook for --recovery-engine=planner.

    The rebuilt planner has no depth/cardinality ceiling: it reaches every
    fault whose coverage gate passes. The old UNSEEN_RECOVERY_CONTEXT failure
    mode therefore collapses to the coverage gate itself, checked up front.
    """
    layout = getattr(args, "nonuniform_parallel_layout", None)
    if layout is None:
        raise AssertionError(
            "--recovery-engine=planner requires a nonuniform parallel layout"
        )
    for fault in faults:
        failed = frozenset(fault.kill_ranks)
        if not failed:
            raise AssertionError("fault schedule entries must kill at least one rank")
        if not failed <= set(layout.active_ranks):
            raise AssertionError(
                f"fault {sorted(failed)} names ranks absent from the layout"
            )
        if not migration_is_feasible(layout, failed):
            raise AssertionError(
                f"fault {sorted(failed)} leaves a COVERAGE_GAP; the planner "
                "cannot decide a physically unrecoverable fault"
            )
