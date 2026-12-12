"""Recovery-engine adapter: the executor's ``decide_recovery`` seam over the
rebuilt decision layer (``megatron.core.recovery_decision``).

The original engine module (stub / exact-planner selection) was removed
together with the old decision package; the executor wiring keeps consuming
this single function, so the module is reborn as a thin adapter:

- coverage gate first (COVERAGE_GAP faults are unrecoverable by definition);
- derive the param schema from the live model via the landing capture path;
- build the Q/R model stack COLD-START (no-floor physical track at the
  measured-best peak times the anchor efficiency constant, design doc §3-3)
  until the calibration library lands real numbers;
- run ``recovery_decision.compiler.decide`` over the surgical-template plus
  E1-grid universe within the anytime budget (fast first solution, improved
  while the budget lasts);
- translate to the policy contract the executor consumes.

Distributed agreement (planner engine): every survivor calls
``decide_recovery`` independently, so the executor rebuilds the survivor
world FIRST and the adapter (a) merges the per-rank param schemas on that
world (:func:`_param_schema_from_model`) and (b) exposes
:func:`verify_recovery_decision_agreement` for the caller to refuse a
divergent decision loudly. Outside those two collectives this module is
pure CPU decision making; process groups are never created or destroyed here.
"""

import os
from dataclasses import dataclass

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
# No wall-clock cutoff: every survivor runs the search independently, so the
# incumbent must not depend on timing. The deterministic evaluation cap below
# is the only truncation; verify_recovery_decision_agreement catches any
# residual divergence.
DEFAULT_BUDGET_MS = float("inf")
DEFAULT_MAX_EVALUATIONS = 256
# Share of per-card HBM a recovered stage's parameter state may use; the rest
# is headroom for activations.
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
    return total * RECOVERY_HBM_FRACTION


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
    args.recovery_calibration_data = data
    if getattr(args, "rank", 0) == 0:
        print(f"recovery calibration hit: {path} mtti_s={mtti}", flush=True)


def _merge_tau(tau, fit):
    """Fitted (theta, delta, role) values over a StageTau, per measured tp.

    The E1 fit covers only the tp values the grid embedded; tp entries the
    fit did not measure keep their analytic priors (mixed provenance,
    design §3-3), and tp values outside the legal set are ignored.
    """
    if not fit:
        return tau
    from megatron.core.recovery_decision.qmodel import StageTau

    theta = dict(tau.theta_us_per_layer)
    delta = dict(tau.delta_us)
    for key, table in (("theta_us_per_layer", theta), ("delta_us", delta)):
        for tp_str, value in (fit.get(key) or {}).items():
            tp = int(tp_str)
            if tp in table and value is not None:
                table[tp] = float(value)
    return StageTau(
        theta_us_per_layer=theta,
        delta_us=delta,
        delta_F_us=(
            float(fit["delta_F_us"])
            if fit.get("delta_F_us") is not None
            else tau.delta_F_us
        ),
        delta_L_us=(
            float(fit["delta_L_us"])
            if fit.get("delta_L_us") is not None
            else tau.delta_L_us
        ),
    )


def _apply_calibration_overrides(stack, lib_data):
    """Library values over the cold-start stack; absent fields keep priors.

    Pure function of (stack, raw section dicts) -> (stack, provenance):
    CPU-testable without distributed state, and every survivor applies the
    identical overrides from the identical file, so the agreement contract
    (verify_recovery_decision_agreement) still backstops divergence.
    """
    from megatron.core.recovery_decision.qmodel import QModel
    from megatron.core.recovery_decision.rmodel import BwTrack, RModel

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
    if pipeline.get("t_residual_us") is not None:
        t_residual_s = float(pipeline["t_residual_us"]) * 1e-6
        provenance["pipeline"] = "library"
    if pipeline.get("delta_t_s") is not None:
        delta_t_s = float(pipeline["delta_t_s"])
        provenance["pipeline"] = "library"
    qmodel = QModel(
        core=qm.core,
        tau_fwd=tau_fwd,
        tau_bwd=tau_bwd,
        workload=qm.workload,
        gbs=qm.gbs,
        link_latency_us=qm.link_latency_us,
        delta_t_s=delta_t_s,
        rho_sync=rho_sync,
        c_sync_s=qm.c_sync_s,
        t_residual_s=t_residual_s,
    )

    rm = stack.rmodel
    recovery = lib_data.get("recovery") or {}
    w_const_s = rm.w_const_s
    z_i_s = rm.z_i_s
    rho_overlap = rm.rho_overlap
    if recovery.get("w_const_s") is not None:
        w_const_s = float(recovery["w_const_s"])
        provenance["recovery"] = "library"
    if recovery.get("z_i_s") is not None:
        z_i_s = float(recovery["z_i_s"])
        provenance["recovery"] = "library"
    if recovery.get("rho_overlap") is not None:
        rho_overlap = min(1.0, max(0.0, float(recovery["rho_overlap"])))
        provenance["recovery"] = "library"
    rmodel = RModel(w_const_s=w_const_s, rho_overlap=rho_overlap, z_i_s=z_i_s)

    comm = lib_data.get("comm") or {}
    bw_lb = stack.bw_lb
    # The measured idle curve replaces the spec constant on the optimistic
    # track (idle capacity >= contended capacity, so the bound stays
    # admissible); the contended curve and the >30% decay verdict stay
    # advisory in v1 (design §4-3 track switch is a human-reviewed change).
    if comm.get("p2p_idle_bytes_per_s"):
        bw_lb = BwTrack(
            per_gpu_bytes_per_s=float(comm["p2p_idle_bytes_per_s"]),
            name="idle",
        )
        provenance["comm"] = "library"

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
    from megatron.core.recovery_decision.model_shape import ModelShape

    hidden = args.hidden_size
    heads = args.num_attention_heads
    kv_groups = getattr(args, "num_query_groups", 0) or heads
    ffn = args.ffn_hidden_size
    vocab = getattr(args, "padded_vocab_size", None) or getattr(
        args, "vocab_size", 0
    )
    head_dim = hidden // heads
    attention = 2 * hidden * hidden + 2 * hidden * (kv_groups * head_dim)
    mlp = 3 * hidden * ffn
    per_layer = attention + mlp + 2 * hidden
    return ModelShape(
        decoder_params_per_layer=float(per_layer),
        embedding_params=float(vocab * hidden),
        output_params=float(vocab * hidden),
        final_norm_params=float(hidden),
    )


def _cold_start_stack(args, *, survivors: int) -> _ColdStartStack:
    from megatron.core.recovery_decision.constraints import ModelDims
    from megatron.core.recovery_decision.legal_tp import legal_tp_sizes
    from megatron.core.recovery_decision.objective import ExponentialHazard
    from megatron.core.recovery_decision.qmodel import (PhysicalCore, QModel,
                                                        StageTau, WorkloadSpec)
    from megatron.core.recovery_decision.rmodel import BwTrack, RModel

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
        seq_length=seq, micro_batch_size=args.micro_batch_size, model_shape=shape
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
        delta_F_us=per_microbatch_flops(shape.embedding_params) / effective * 1e6,
        delta_L_us=per_microbatch_flops(
            shape.output_params + shape.final_norm_params
        )
        / effective
        * 1e6,
    )
    tau_bwd = StageTau(
        theta_us_per_layer={tp: 2.0 * v for tp, v in theta.items()},
        delta_us=dict(delta),
        delta_F_us=tau_fwd.delta_F_us,
        delta_L_us=tau_fwd.delta_L_us,
    )
    qmodel = QModel(
        core=core,
        tau_fwd=tau_fwd,
        tau_bwd=tau_bwd,
        workload=workload,
        gbs=args.global_batch_size,
        link_latency_us=0.0,
    )
    return _ColdStartStack(
        qmodel=qmodel,
        rmodel=RModel(w_const_s=0.0, rho_overlap=0.0, z_i_s=0.0),
        hazard=ExponentialHazard(rate=1.0 / DEFAULT_MTTI_SECONDS),
        bw_lb=BwTrack(
            per_gpu_bytes_per_s=DEFAULT_P2P_SPEC_BYTES_PER_S, name="spec"
        ),
        model_dims=model_dims,
        workload=workload,
        legal_tps=legal,
    )


def _param_schema_from_model(source_layout, rank, model):
    from megatron.core.nonuniform_parallel_recovery_landing import (
        _collect_local_parameter_records, _derive_param_schema,
        _gather_param_schema)

    chunks = model if isinstance(model, (list, tuple)) else [model]
    records = _collect_local_parameter_records(
        chunks, semantic_id_for_param_name=None
    )
    local_schema = _derive_param_schema(source_layout, rank, records)
    if dist.is_initialized():
        # Every survivor decides INDEPENDENTLY; a rank-local schema prices
        # only this rank's semantics and the decisions would diverge. Merge
        # the per-rank schemas on the (already rebuilt) survivor world so the
        # search sees identical inputs everywhere. No distributed context
        # (pure-CPU tests) keeps the rank-local schema.
        return _gather_param_schema(local_schema)
    return local_schema


def verify_recovery_decision_agreement(decision, *, group=None) -> None:
    """Fail loudly unless every survivor derived the identical target layout.

    The planner's decision must be a distributed agreement: each survivor
    runs the search locally, and any divergence (timing, inputs) that reached
    the world rebuild would surface as a subgroup hang. This check turns that
    into a startup-loud RuntimeError: hash the canonical target layout,
    all-gather the digests, and refuse to continue on mismatch.
    """
    if not dist.is_initialized():
        return
    import hashlib
    import json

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
    budget_ms: float = DEFAULT_BUDGET_MS,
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
    if not migration_is_feasible(source_layout, failed):
        raise RuntimeError(
            "COVERAGE_GAP: failed ranks "
            f"{sorted(failed)} leave some layer without a surviving owner; "
            "physically unrecoverable (design §10-3 ①)"
        )
    if args is None:
        raise ValueError("decide_recovery needs args (call-site wiring provides it)")
    if param_schema is None:
        if model is None:
            raise ValueError(
                "decide_recovery needs the live model to derive the param schema"
            )
        param_schema = _param_schema_from_model(source_layout, args.rank, model)

    from megatron.core.recovery_decision.compiler import decide
    from megatron.core.recovery_decision.model_shape import \
        replica_stage_memory_estimator
    from megatron.core.recovery_decision.search import SearchConfig
    from megatron.core.recovery_decision.templates import surgical_candidates

    stack = _cold_start_stack(args, survivors=len(source_layout.active_ranks) - len(failed))
    lib_path = calibration_library_path_for_args(args)
    try:
        from megatron.core.recovery_decision.calibration import \
            CalibrationLibrary

        library_data = getattr(args, "recovery_calibration_data", None) or CalibrationLibrary.load(lib_path).data
    except (OSError, ValueError):
        if getattr(args, "recovery_calibration_mode", None) == "require":
            raise
        calibration_note = "calibration=miss"
    else:
        stack, provenance = _apply_calibration_overrides(stack, library_data)
        calibration_note = "calibration=" + ",".join(
            f"{section}:{source}"
            for section, source in sorted(provenance.items())
        )

    # Universe: the surgical templates only. The E1 grid enumeration grows
    # combinatorially with the survivor count (it never returns past ~16
    # survivors), so it is not part of the online universe.
    universe = [
        spec for _kind, spec in surgical_candidates(
            source_layout, failed, legal_tps=stack.legal_tps
        )
    ]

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
        hbm_bytes_per_gpu=_recovery_hbm_bytes_per_gpu(),
        stage_memory_bytes=replica_stage_memory_estimator(
            stack.workload.model_shape, source_layout.num_layers
        ),
        config=SearchConfig(
            budget_ms=budget_ms, max_evaluations=DEFAULT_MAX_EVALUATIONS
        ),
        universe=universe,
    )
    retired = tuple(
        sorted(
            replica.replica_id
            for replica in source_layout.replicas
            if not (set(replica.ranks) - failed)
        )
    )
    # Logged only (no node rule yet): TP groups the decision spreads over
    # nodes. Unknown when the launcher does not export LOCAL_WORLD_SIZE.
    ranks_per_node = os.environ.get("LOCAL_WORLD_SIZE")
    cross_node = (
        cross_node_tp_group_count(decision.new_layout, int(ranks_per_node))
        if ranks_per_node
        else "unknown"
    )
    return RecoveryDecision(
        action=RecoveryAction.RECONFIGURE,
        source_layout=source_layout,
        target_layout=decision.new_layout,
        failed_ranks=failed,
        retired_replica_ids=retired,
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
    # Launch-configuration fail-fast, both engines (checks only).
    validate_fault_schedule(
        _scheduled_faults(args),
        iterations_to_skip=getattr(args, "iterations_to_skip", None),
        eval_iters=getattr(args, "eval_iters", 0),
        eval_interval=getattr(args, "eval_interval", None),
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
    from megatron.core.recovery_decision.model_shape import \
        replica_stage_memory_estimator

    validate_first_fault_fits_hbm(
        runtime.topology.layout,
        faults,
        stage_memory_bytes=replica_stage_memory_estimator(
            _gpt_model_shape(args), runtime.topology.layout.num_layers
        ),
        hbm_bytes_per_gpu=_recovery_hbm_bytes_per_gpu(),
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
