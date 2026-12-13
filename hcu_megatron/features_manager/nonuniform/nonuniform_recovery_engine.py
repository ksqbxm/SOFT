"""Translate a recovery fault into a bounded planner decision.

Survivors exchange schemas and agree on the coordinator decision before world replacement.
"""

import json
import os
from dataclasses import dataclass, replace

import torch
import torch.distributed as dist
from megatron.core.nonuniform_parallel_layout import (
    cross_node_tp_group_count, migration_is_feasible)
from megatron.core.nonuniform_parallel_recovery_policy import (
    RecoveryAction, RecoveryDecision, validate_fault_schedule,
    validate_first_fault_fits_hbm, validate_vocab_padding)

# Step-0 measured best (multi/check_nodes/probe_matmul_peak.py, 2026-09-20);
# no credible vendor spec offline -> no-floor label until calibration lands.
MEASURED_BEST_TFLOPS = 361.17
ANCHOR_TFLOPS = 149.7  # vanilla-path anchor efficiency reference
DEFAULT_MTTI_SECONDS = 3600.0
# Optimistic per-GPU p2p capacity for the L1 transfer cut; refined by E5.
DEFAULT_P2P_SPEC_BYTES_PER_S = 25.6e9
# Budget for the coordinator's online search, in milliseconds.
DEFAULT_BUDGET_MS = 100.0
MULTI_FAULT_BUDGET_MS = 450.0
DEFAULT_MAX_EVALUATIONS = 256
# Budget includes modeled activations and leaves room for allocator/runtime overhead.
RECOVERY_HBM_FRACTION = 0.7

# Engine selection constants consumed by the feature's argument validation
# (the old engine module's names, reborn over the two live implementations).
ENGINE_STUB = "stub"
ENGINE_PLANNER = "planner"

# Calibration library (design §8): the offline profiling seed lands here
# (scripts/offline_profile.sh -> scripts/build_calibration_library.py) and
# decide_recovery consumes it. Missing or malformed file -> analytic
# cold-start (calibration is a quality switch, not a functional one).
DEFAULT_CALIBRATION_ROOT = "exp/calibration"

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


def _model_fingerprint(args) -> str:
    """Architecture fingerprint keying the library filename (param part).

    The landing-derived param schema is not reproducible offline (it needs
    the live model plus the survivor-world merge), so the library name keys
    on the architecture dims instead; the offline builder imports this
    exact helper, which keeps offline and online names bit-identical.
    """
    import hashlib

    parts = [
        str(getattr(args, "num_layers", 0) or 0),
        str(getattr(args, "hidden_size", 0) or 0),
        str(getattr(args, "ffn_hidden_size", 0) or 0),
        str(getattr(args, "num_attention_heads", 0) or 0),
        str(getattr(args, "num_query_groups", 0) or 0),
        str(getattr(args, "kv_channels", None) or args.hidden_size // args.num_attention_heads),
        str(
            getattr(args, "padded_vocab_size", None)
            or getattr(args, "vocab_size", 0)
            or 0
        ),
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def calibration_library_path_for_args(args) -> str:
    """Library file this training context consumes (may not exist yet)."""
    from megatron.core.recovery_decision.calibration import hw_digest

    seq = getattr(args, "decoder_seq_length", None) or args.seq_length
    hw = hw_digest(
        seq_length=seq,
        micro_batch_size=args.micro_batch_size,
        impl="local",
    )
    root = (
        getattr(args, "recovery_calibration_root", None)
        or DEFAULT_CALIBRATION_ROOT
    )
    if getattr(args, "recovery_calibration_mode", None) and not getattr(args, "recovery_calibration_root", None):
        root = os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "e2e_eval", "calibration")
        root = os.path.abspath(root)
    filename = f"calibration_{_model_fingerprint(args)}_{hw}.json"
    return os.path.join(root, filename)


def validate_recovery_startup(args):
    """Resolve the library after tokenizer padding, before model or data setup."""
    mode = getattr(args, "recovery_calibration_mode", None)
    if mode is None:
        return
    mtti = getattr(args, "recovery_mtti_seconds", None)
    if mode == "require" and (mtti is None or not 0 < mtti < float("inf")):
        raise ValueError("formal evaluation requires a finite positive --recovery-mtti-seconds")
    from megatron.core.recovery_decision.calibration import (
        CALIBRATION_LIBRARY_VERSION, CalibrationLibrary)

    path = calibration_library_path_for_args(args)
    try:
        data = CalibrationLibrary.load(path).data
    except FileNotFoundError as exc:
        if mode == "build":
            if getattr(args, "rank", 0) == 0:
                print(f"recovery calibration miss (build): {path}", flush=True)
            return
        raise ValueError(f"required recovery calibration unavailable: {path}") from exc
    if (data.get("version") != CALIBRATION_LIBRARY_VERSION
            or data.get("model_fingerprint") != _model_fingerprint(args)
            or os.path.basename(path) != f"calibration_{data['model_fingerprint']}_{data.get('hw_digest')}.json"
            or not all(data["compute"].get(side, {}).get("theta_us_per_layer") for side in ("fwd", "bwd"))):
        raise ValueError(f"invalid calibration fingerprint or missing compute fit: {path}")
    if data.get("model_name") == "14b":
        _validate_cross_layout_sync(data)
    args.recovery_calibration_data = data
    if getattr(args, "rank", 0) == 0:
        print(f"recovery calibration hit: {path} mtti_s={mtti}", flush=True)


def _validate_cross_layout_sync(data):
    """Allow original E1 priors and separately measured 32-card supplements."""
    source = data.get("provenance", {}).get("cross_layout_sync")
    comm = data.get("comm", {})
    if source == "prior" and "gradient_bytes_per_s" not in comm and "sync_probe" not in data:
        return
    evidence = data.get("sync_probe", {})
    expected = dict(model="14b", nodes=4, dp=2, global_batch_size=32, fit="narrow", holdout="holdout")
    observed = [evidence.get(k) for k in ("control_exposed_s", "fit_exposed_s", "holdout_exposed_s")]
    bandwidth = comm.get("gradient_bytes_per_s")
    if (source != "measured_14b_dp2" or any(evidence.get(k) != v for k, v in expected.items())
            or any(type(v) not in (int, float) or not 0 <= v < float("inf") for v in observed)
            or observed[1] <= observed[0] or type(bandwidth) not in (int, float)
            or not 0 < bandwidth < float("inf") or bandwidth != evidence.get("gradient_bytes_per_s")
            or not isinstance(evidence.get("base_digest"), str) or len(evidence["base_digest"]) != 64):
        raise ValueError("invalid cross-layout gradient sync calibration or missing DP2 evidence")


def _merge_tau(tau, fit):
    """Fitted (theta, delta, role) values over a StageTau, per measured tp.

    The E1 fit covers only the tp values the grid embedded; tp entries the
    fit did not measure keep their analytic priors (mixed provenance,
    design §3-3), and tp values outside the legal set are ignored.
    """
    if not fit:
        return tau
    widths = tau.theta_us_per_layer
    overrides = {}
    for name in ("theta_us_per_layer", "delta_us", "delta_F_us", "delta_L_us"):
        measured = fit.get(name)
        if measured is None:
            continue
        if isinstance(measured, dict):
            prior = getattr(tau, name)
            values = dict(prior) if isinstance(prior, dict) else dict.fromkeys(widths, prior)
            values.update({int(k): float(v) for k, v in measured.items()
                           if int(k) in widths and v is not None})
            overrides[name] = values
        elif name in ("delta_F_us", "delta_L_us"):
            overrides[name] = float(measured)  # older scalar role fits
    return replace(tau, **overrides)


def _apply_calibration_overrides(stack, lib_data, *, world_size=None, survivor_count=None):
    """Apply measured coefficients and retain priors at unmeasured widths."""
    from megatron.core.recovery_decision.qmodel import (BoundaryTransport,
                                                        QModel)
    from megatron.core.recovery_decision.rmodel import BwTrack

    provenance = {
        "compute": "cold-start",
        "pipeline": "cold-start",
        "comm": "cold-start",
        "recovery": "cold-start",
    }
    qm = stack.qmodel

    compute = lib_data.get("compute") or {}
    tau_fwd = _merge_tau(qm.tau_fwd, compute.get("fwd"))
    tau_bwd = _merge_tau(qm.tau_bwd, compute.get("bwd"))
    if compute.get("fwd") or compute.get("bwd"):
        provenance["compute"] = "library"

    pipeline = lib_data.get("pipeline") or {}
    rho_sync = qm.rho_sync
    t_residual_s = qm.t_residual_s
    delta_t_s = qm.delta_t_s
    if pipeline.get("rho_sync") is not None:
        rho_sync = float(pipeline["rho_sync"])
        provenance["pipeline"] = "library"
    # B2 holdout residuals already contain the missing payload and fan-out.
    # Keep the old fits and recompute this residual from the saved profiles.
    legacy_audit = "accounted_ratio_median" in pipeline and not (
        pipeline.get("boundary_transport_accounted") and pipeline.get("gradient_sync_accounted")
        and pipeline.get("rendezvous_accounted")
    )
    if pipeline.get("t_residual_us") is not None and not legacy_audit:
        t_residual_s = float(pipeline["t_residual_us"]) * 1e-6
        provenance["pipeline"] = "library"
    if pipeline.get("delta_t_s") is not None:
        delta_t_s = float(pipeline["delta_t_s"])
        provenance["pipeline"] = "library"
    comm = lib_data.get("comm") or {}
    qmodel = QModel(
        core=qm.core, workload=qm.workload, gbs=qm.gbs, node_size=qm.node_size,
        c_sync_s=qm.c_sync_s, tau_fwd=tau_fwd, tau_bwd=tau_bwd,
        link_latency_us=float(comm.get("link_intra_us", qm.link_latency_us)),
        inter_node_link_latency_us=comm.get("link_inter_us", qm.inter_node_link_latency_us),
        boundary_transport=BoundaryTransport(
            float(comm.get("p2p_intra_bytes_per_s", qm.boundary_transport.intra_bytes_per_s)),
            float(comm.get("p2p_inter_bytes_per_s", qm.boundary_transport.inter_bytes_per_s)),
            {int(tp): float(v) for tp, v in comm.get("boundary_broadcast_us", {}).items()},
            int(comm.get("boundary_payload_bytes", 0)),
        ),
        delta_t_s=delta_t_s, rho_sync=rho_sync, t_residual_s=t_residual_s,
        # A single leader P2P stream does not measure sharded all-reduce bandwidth.
        grad_bytes_per_s=comm.get("gradient_bytes_per_s", qm.grad_bytes_per_s),
    )
    if lib_data.get("model_name") == "14b":
        provenance["cross_layout_sync"] = lib_data["provenance"]["cross_layout_sync"]
    bw_lb = stack.bw_lb
    transfer_track = None
    if comm.get("p2p_idle_bytes_per_s"):
        bw_lb = replace(bw_lb, per_gpu_bytes_per_s=float(comm["p2p_idle_bytes_per_s"]), name="idle")
    if comm.get("p2p_intra_bytes_per_s") and comm.get("p2p_inter_bytes_per_s"):
        transfer_track = BwTrack(
            per_gpu_bytes_per_s=float(comm["p2p_intra_bytes_per_s"]),
            inter_node_bytes_per_s=float(comm["p2p_inter_bytes_per_s"]),
            node_size=qm.node_size, name="measured",
        )
    if bw_lb is not stack.bw_lb or transfer_track or "link_intra_us" in comm or "link_inter_us" in comm:
        provenance["comm"] = "library"

    rm = stack.rmodel
    recovery = lib_data.get("recovery") or {}
    updates = {k: float(recovery[k]) for k in ("w_const_s", "z_i_s", "recovery_step_s")
               if recovery.get(k) is not None}
    for field, table, size_key, requested in (
        ("w_const_s", "world_connect_s_by_size", "world_size", survivor_count),
        ("recovery_step_s", "recovery_step_s_by_size", "recovery_step_world_size", world_size),
    ):
        if requested is None:
            continue
        if str(requested) in recovery.get(table, {}):
            updates[field] = float(recovery[table][str(requested)])
        elif recovery.get(table) or recovery.get(size_key) not in (None, requested):
            updates.pop(field, None)
    if recovery.get("rho_overlap") is not None:
        updates["rho_overlap"] = min(1.0, max(0.0, float(recovery["rho_overlap"])))
    if recovery.get("world_connect_s_by_size"):
        updates["world_connect_s_by_size"] = {
            int(size): float(value) for size, value in recovery["world_connect_s_by_size"].items()
        }
    if recovery.get("abort_per_group_s") is not None:
        updates["abort_per_group_s"] = float(recovery["abort_per_group_s"])
    if recovery.get("group_create_s_by_size"):
        updates["group_create_s_by_size"] = {
            int(size): float(seconds) for size, seconds in recovery["group_create_s_by_size"].items()
        }
    if updates:
        provenance["recovery"] = "library"
    if survivor_count is not None:
        provenance["world"] = "library" if "w_const_s" in updates else "cold-start"
    if world_size is not None:
        provenance["recovery_step"] = "library" if "recovery_step_s" in updates else "cold-start"
    rmodel = replace(rm, **updates, transfer_track=transfer_track)
    calibrated = _ColdStartStack(
        qmodel=qmodel,
        rmodel=rmodel,
        hazard=stack.hazard,
        bw_lb=bw_lb,
        model_dims=stack.model_dims,
        workload=stack.workload,
        legal_tps=stack.legal_tps,
    )
    return calibrated, provenance


@dataclass(frozen=True)
class _ColdStartStack:
    """The Q/R/hazard objects built from args without calibration data."""

    qmodel: object
    rmodel: object
    hazard: object
    bw_lb: object
    model_dims: object
    workload: object
    legal_tps: tuple


def _gpt_model_shape(args):
    from megatron.core.recovery_decision.model_shape import qwen3_8b_shape

    return qwen3_8b_shape(
        hidden_size=args.hidden_size, num_attention_heads=args.num_attention_heads,
        num_query_groups=getattr(args, "num_query_groups", None) or args.num_attention_heads,
        ffn_hidden_size=args.ffn_hidden_size,
        vocab_size=getattr(args, "padded_vocab_size", None) or getattr(args, "vocab_size", 0),
        kv_channels=getattr(args, "kv_channels", None),
        recompute_full=getattr(args, "recompute_granularity", None) == "full",
        sequence_parallel=bool(getattr(args, "sequence_parallel", False)),
        flash_attention=bool(getattr(args, "use_flash_attn", False)),
    )


def _memory_estimator(args, layout, library):
    from megatron.core.recovery_decision.model_shape import \
        replica_stage_memory_estimator

    # Untagged historical values describe storage before old-state release.
    memory = library.get("memory") or {}
    resident = 0.0
    if memory.get("resident_fraction_basis") == "post_install_release":
        resident = memory.get("resident_fraction")
        if isinstance(resident, bool) or not isinstance(resident, (int, float)):
            raise ValueError("post_install_release requires a numeric resident_fraction")
    return replica_stage_memory_estimator(
        _gpt_model_shape(args), layout.num_layers,
        seq_length=getattr(args, "decoder_seq_length", None) or args.seq_length,
        micro_batch_size=args.micro_batch_size, source=layout, resident_fraction=resident,
    )


def _cold_start_stack(args, *, survivors: int) -> _ColdStartStack:
    from megatron.core.nonuniform_parallel import _env_flag
    from megatron.core.recovery_decision.constraints import ModelDims
    from megatron.core.recovery_decision.legal_tp import legal_tp_sizes
    from megatron.core.recovery_decision.objective import ExponentialHazard
    from megatron.core.recovery_decision.qmodel import (
        DEFAULT_GRADIENT_BYTES_PER_S, BoundaryTransport, PhysicalCore, QModel,
        StageTau, WorkloadSpec)
    from megatron.core.recovery_decision.rmodel import (T1_ABORT_S, BwTrack,
                                                        RModel)

    model_dims = ModelDims(
        hidden_size=args.hidden_size,
        num_attention_heads=args.num_attention_heads,
        ffn_hidden_size=args.ffn_hidden_size,
        num_query_groups=getattr(args, "num_query_groups", None),
        padded_vocab_size=getattr(args, "padded_vocab_size", None),
    )
    shape = _gpt_model_shape(args)
    seq = getattr(args, "decoder_seq_length", None) or args.seq_length
    workload = WorkloadSpec(
        seq_length=seq, micro_batch_size=args.micro_batch_size, model_shape=shape,
        activation_bytes_per_element=(4 if getattr(args, "fp32_residual_connection", False)
                                      or not (getattr(args, "bf16", False) or getattr(args, "fp16", False)) else 2),
        sequence_parallel=bool(getattr(args, "sequence_parallel", False)),
        synchronize_backward=(getattr(args, "timing_log_level", 0) >= 2
                              and bool(getattr(args, "overlap_grad_reduce", False))),
    )
    core = PhysicalCore(
        peak_tflops=MEASURED_BEST_TFLOPS, peak_source="measured-best"
    )
    legal = tuple(
        tp
        for tp in legal_tp_sizes(
            hidden_size=model_dims.hidden_size,
            num_attention_heads=model_dims.num_attention_heads,
            ffn_hidden_size=model_dims.ffn_hidden_size,
            num_query_groups=model_dims.num_query_groups,
            padded_vocab_size=model_dims.padded_vocab_size,
        )
        if tp <= survivors
    )
    # Cold-start tau (design §3-3): physical core x anchor efficiency.
    efficiency = ANCHOR_TFLOPS / MEASURED_BEST_TFLOPS
    tokens = seq * args.micro_batch_size

    def per_microbatch_flops(params: float) -> float:
        return 2.0 * params * tokens

    effective = core.peak_tflops * 1e12 * efficiency
    theta = {
        tp: per_microbatch_flops(shape.decoder_params_per_layer)
        / (tp * effective)
        * 1e6
        for tp in legal
    }
    delta = {tp: 0.0 for tp in legal}
    tau_fwd = StageTau(
        theta_us_per_layer=theta,
        delta_us=delta,
        delta_F_us={tp: per_microbatch_flops(shape.embedding_params) / (effective * tp) * 1e6 for tp in legal},
        delta_L_us={tp: per_microbatch_flops(shape.output_params + shape.final_norm_params)
                    / (effective * tp) * 1e6 for tp in legal},
    )
    tau_bwd = StageTau(
        theta_us_per_layer={tp: 2.0 * v for tp, v in theta.items()},
        delta_us=dict(delta),
        delta_F_us={tp: 2.0 * v for tp, v in tau_fwd.delta_F_us.items()},
        delta_L_us={tp: 2.0 * v for tp, v in tau_fwd.delta_L_us.items()},
    )
    mtti = getattr(args, "recovery_mtti_seconds", None)
    if mtti is None and getattr(args, "recovery_calibration_mode", None) != "require":
        mtti = DEFAULT_MTTI_SECONDS
    if mtti is None or not 0 < mtti < float("inf"):
        raise ValueError("planner requires a finite positive --recovery-mtti-seconds")
    node_size = int(os.environ.get("LOCAL_WORLD_SIZE", 8))
    qmodel = QModel(
        core=core,
        tau_fwd=tau_fwd,
        tau_bwd=tau_bwd,
        workload=workload,
        gbs=args.global_batch_size,
        link_latency_us=0.0, node_size=node_size,
        boundary_transport=BoundaryTransport(DEFAULT_P2P_SPEC_BYTES_PER_S, DEFAULT_P2P_SPEC_BYTES_PER_S, {}),
        grad_bytes_per_s=DEFAULT_GRADIENT_BYTES_PER_S,
    )
    return _ColdStartStack(
        qmodel=qmodel,
        rmodel=RModel(
            w_const_s=0.0, rho_overlap=0.0, z_i_s=0.0, use_rccl_prior=True, abort_per_group_s=T1_ABORT_S,
            reuse_groups=_env_flag("NU_RECOVERY_REUSE_GROUPS"),
            defer_abort=_env_flag("NU_RECOVERY_DEFER_ABORT"),
            sequence_parallel=getattr(args, "sequence_parallel", None),
            parallel_abort=not _env_flag("NU_RECOVERY_SERIAL_ABORT"),
            parallel_init=(
                getattr(args, "sequence_parallel", None) is False
                and _env_flag("NU_DISABLE_SPLIT_GROUP") and not _env_flag("NU_RECOVERY_SERIAL_WARMUP")
            ),
        ),
        hazard=ExponentialHazard(rate=1.0 / mtti),
        bw_lb=BwTrack(
            per_gpu_bytes_per_s=DEFAULT_P2P_SPEC_BYTES_PER_S, name="spec", node_size=node_size
        ),
        model_dims=model_dims,
        workload=workload,
        legal_tps=legal,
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
    from megatron.core.recovery_decision.compiler import decide
    from megatron.core.recovery_decision.search import SearchConfig

    stack, library_data, calibration_note = _planner_inputs(source_layout, failed, args)
    decision = decide(
        source=source_layout,
        failed_ranks=failed,
        param_schema=param_schema,
        model_dims=stack.model_dims,
        gbs=args.global_batch_size,
        mbs=args.micro_batch_size,
        qmodel=stack.qmodel,
        rmodel=stack.rmodel,
        hazard=stack.hazard,
        bw_lb=stack.bw_lb,
        legal_tps=stack.legal_tps,
        hbm_bytes_per_gpu=_planner_hbm_limit(library_data),
        stage_memory_bytes=_memory_estimator(args, source_layout, library_data),
        config=SearchConfig(
            budget_ms=budget_ms, max_evaluations=DEFAULT_MAX_EVALUATIONS, calibration=calibration_note,
        ),
        ranks_per_node=stack.qmodel.node_size, materialize_plan=False,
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


def install_recovery_engine(*, args, runtime):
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
    if proof and engine_name == ENGINE_PLANNER and library.get("model_name") == "14b":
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
            model=shape,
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
