"""Device-independent planner context, calibration loading and cost models."""
import os
from dataclasses import dataclass, replace

# Step-0 measured best (multi/check_nodes/probe_matmul_peak.py, 2026-09-20);
# no credible vendor spec offline -> no-floor label until calibration lands.
MEASURED_BEST_TFLOPS = 361.17
ANCHOR_TFLOPS = 149.7  # vanilla-path anchor efficiency reference
DEFAULT_MTTI_SECONDS = 3600.0
# Optimistic per-GPU p2p capacity for the L1 transfer cut; refined by E5.
DEFAULT_P2P_SPEC_BYTES_PER_S = 25.6e9
# Budget for the coordinator's online search, in milliseconds.
DEFAULT_BUDGET_MS = 5000.0
MULTI_FAULT_BUDGET_MS = DEFAULT_BUDGET_MS
DEFAULT_MAX_EVALUATIONS = 256

# Calibration library (design §8): the offline profiling seed lands here
# (scripts/offline_profile.sh -> scripts/build_calibration_library.py) and
# decide_recovery consumes it. Missing or malformed file -> analytic
# cold-start (calibration is a quality switch, not a functional one).
DEFAULT_CALIBRATION_ROOT = "exp/calibration"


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
    from .calibration import hw_digest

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
        root = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "experiments", "e2e_eval", "calibration")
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
    from .calibration import CALIBRATION_LIBRARY_VERSION, CalibrationLibrary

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
    if data.get("model_name") == "14b" or "sync_probe" in data:
        _validate_cross_layout_sync(data)
    args.recovery_calibration_data = data
    if getattr(args, "rank", 0) == 0:
        print(f"recovery calibration hit: {path} mtti_s={mtti}", flush=True)


def _validate_cross_layout_sync(data):
    """Allow original E1 priors and measured, model-specific DP2 supplements."""
    source = data.get("provenance", {}).get("cross_layout_sync")
    comm = data.get("comm", {})
    if source == "prior" and "gradient_bytes_per_s" not in comm and "sync_probe" not in data:
        return
    evidence = data.get("sync_probe", {})
    model = data.get("model_name")
    nodes = {"8b": 4, "14b": 4, "32b": 8, "g6b7": 4, "g13b": 4, "g30b": 6}
    if model not in nodes:
        raise ValueError("unknown cross-layout sync model")
    expected = dict(model=model, nodes=nodes[model], dp=2,
                    global_batch_size=32, fit="narrow", holdout="holdout")
    observed = [evidence.get(k) for k in ("control_exposed_s", "fit_exposed_s", "holdout_exposed_s")]
    bandwidth = comm.get("gradient_bytes_per_s")
    if (source != f"measured_{model}_dp2" or any(evidence.get(k) != v for k, v in expected.items())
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
    from .qmodel import BoundaryTransport, QModel
    from .rmodel import BwTrack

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
    c_sync_s = qm.c_sync_s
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
    if "sync_probe" in lib_data:
        _validate_cross_layout_sync(lib_data)
        # The control is exposed time already. Only the excess fits the cross-layout term.
        c_sync_s = float(lib_data["sync_probe"]["control_exposed_s"])
        rho_sync = 1.0
        provenance["dp_gradient_sync"] = "peak_bytes_ring" if qm.dp_sync else "measured_dp2_constant"
    comm = lib_data.get("comm") or {}
    qmodel = QModel(
        core=qm.core, workload=qm.workload, gbs=qm.gbs, node_size=qm.node_size,
        dp_sync=qm.dp_sync, c_sync_s=c_sync_s, tau_fwd=tau_fwd, tau_bwd=tau_bwd,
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
    if lib_data.get("model_name") == "14b" or "sync_probe" in lib_data:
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
    from .model_shape import qwen3_8b_shape

    return qwen3_8b_shape(
        hidden_size=args.hidden_size, num_attention_heads=args.num_attention_heads,
        num_query_groups=getattr(args, "num_query_groups", None) or args.num_attention_heads,
        ffn_hidden_size=args.ffn_hidden_size,
        vocab_size=getattr(args, "padded_vocab_size", None) or getattr(args, "vocab_size", 0),
        kv_channels=getattr(args, "kv_channels", None),
        learned_positions=(args.max_position_embeddings if getattr(args, "position_embedding_type", None)
                           == "learned_absolute" and not getattr(args, "swiglu", True) else 0),
        recompute_full=getattr(args, "recompute_granularity", None) == "full",
        sequence_parallel=bool(getattr(args, "sequence_parallel", False)),
        flash_attention=bool(getattr(args, "use_flash_attn", False)),
    )


def _memory_estimator(args, layout, library):
    from .model_shape import replica_stage_memory_estimator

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
    from ..nonuniform_parallel_groups import _env_flag
    from .constraints import ModelDims
    from .legal_tp import legal_tp_sizes
    from .objective import ExponentialHazard
    from .qmodel import (
        DEFAULT_GRADIENT_BYTES_PER_S,
        BoundaryTransport,
        DPSync,
        PhysicalCore,
        QModel,
        StageTau,
        WorkloadSpec,
    )
    from .rmodel import T1_ABORT_S, BwTrack, RModel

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
        dp_sync=DPSync.from_args(args, shape) if getattr(args, "dp_sync", None) else None,
    )
    return _ColdStartStack(
        qmodel=qmodel,
        rmodel=RModel(
            w_const_s=0.0, rho_overlap=0.0, z_i_s=0.0, use_rccl_prior=True, abort_per_group_s=T1_ABORT_S,
            reuse_groups=_env_flag("NU_RECOVERY_REUSE_GROUPS"),
            defer_abort=_env_flag("NU_RECOVERY_DEFER_ABORT"),
            sequence_parallel=getattr(args, "sequence_parallel", None),
            parallel_abort=not _env_flag("NU_RECOVERY_SERIAL_ABORT"),
            warm_singletons=not _env_flag("NU_DISABLE_SPLIT_GROUP"),
            parallel_init=False,  # Blocking warmup in global creation order.
        ),
        hazard=ExponentialHazard(rate=1.0 / mtti),
        bw_lb=BwTrack(
            per_gpu_bytes_per_s=DEFAULT_P2P_SPEC_BYTES_PER_S, name="spec", node_size=node_size
        ),
        model_dims=model_dims,
        workload=workload,
        legal_tps=legal,
    )
