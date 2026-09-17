# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Startup compile of the online recovery decision store.

Profiles the hardware, runs the offline reachable-state argmax-chain BFS —
:func:`megatron.core.recovery_decision.coverage.process_source_layer` for
the distance-0 layer, then
:func:`megatron.core.recovery_decision.coverage.expand_chain` with a
:class:`megatron.core.recovery_decision.search.Certifier` materializing
each record until its argmax is certified (strict SC2: the best materialized
utility dominates the strongest absent bound) — freezes the records, and
assembles the :class:`~megatron.core.recovery_decision.engine.DecisionStore`
(decisions keyed by exact ``(source, failed)`` identity + the derived
key-coverage set). Profiling is all-rank; the recompile runs on the active
group's rank 0 only and ``(decisions, covered_keys)`` are broadcast, saving
the per-rank duplication of the deterministic CPU segment. Callers without
a distributed process group (single-process tests, exp scripts) compile the
whole thing locally, bit-identically to the all-rank behavior. The elastic
fault schedule is consumed only for runtime fault injection and startup
validation, not for compilation.

The compile is EXACT and runs to completion: there is no wall-clock budget,
no ε stop rule and no gap certificate, so a compile either produces a fully
certified decision table or raises. Measured throughput enters through the
FROZEN table an independent calibration job produced
(``--recovery-measurement-table``) — never a live in-process probe — so the
compile's scores cannot move under it. Unmeasured identities keep the
analytical estimate, which is a declared estimate rather than a measurement
and never blocks the compile.
"""

from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from megatron.core.nonuniform_parallel_layout import (
    NonuniformParallelLayout,
    stage_local_model_dims,
)
from megatron.core.recovery_decision import (
    bounds,
    placement,
    shape_rank,
    shape_space,
    skeleton_library,
)
from megatron.core.recovery_decision.coverage import (
    Realization,
    Representative,
    expand_chain,
    process_source_layer,
)
from megatron.core.recovery_decision.engine import DecisionStore, OnlineRecoveryEngine
from megatron.core.recovery_decision.fault_cycle import FaultModel
from megatron.core.recovery_decision.measurement import MeasurementTable
from megatron.core.recovery_decision.perf_models import ModelByteBudget, RecoveryProfile
from megatron.core.recovery_decision.physical_topology import LinkClass, PhysicalTopology
from megatron.core.recovery_decision.primitive_profiler import (
    PrimitiveProfiler,
    apply_fault_injection_calibration,
)
from megatron.core.recovery_decision.search import Certifier

_LOGGER = logging.getLogger(__name__)


def _profile_groups(runtime: Any, topology: PhysicalTopology) -> dict[str, Any]:
    """Return explicit, globally ordered TP groups from the active runtime."""

    from megatron.core.nonuniform_parallel import get_or_create_nonuniform_parallel_group

    groups = {}
    for index, ranks in enumerate(runtime.topology.tp_groups):
        groups[f"tp-{len(ranks):04d}-{index:04d}"] = get_or_create_nonuniform_parallel_group(
            ranks, namespace="nonuniform-parallel-recovery-profile"
        )
    for link in (LinkClass.CROSS_NODE, LinkClass.CROSS_RACK):
        pair = next(
            (
                (left, right)
                for left_index, left in enumerate(topology.ranks)
                for right in topology.ranks[left_index + 1 :]
                if topology.link_class(left, right) is link
            ),
            None,
        )
        if pair is not None:
            groups[f"link-{link.name.lower().replace('_', '-')}"] = (
                get_or_create_nonuniform_parallel_group(
                    pair, namespace="nonuniform-parallel-recovery-profile"
                )
            )
    return groups


def _fault_injection_calibration(profile: RecoveryProfile, args: Any) -> RecoveryProfile:
    """Overlay measured recovery constants when a calibration path is set.

    ``--recovery-fault-calibration`` names a JSON document of measured fixed
    recovery costs and state-transfer bandwidths (see
    ``apply_fault_injection_calibration``), including the bound-side
    ``recovery_time_lb``. Unset (the default) keeps the probe-derived
    scoring heuristics and a zero recovery-time floor.
    """

    path = getattr(args, "recovery_fault_calibration", None)
    if not path:
        return profile
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    calibrated = apply_fault_injection_calibration(profile, document)
    _LOGGER.info(
        "recovery_fault_calibration applied source=%r communicator_s=%.6g restart_s=%.6g "
        "warmup_s=%.6g recovery_time_lb=%.6g bandwidth_by_link=%s",
        document.get("source"),
        float(calibrated.communicator_seconds),
        float(calibrated.restart_seconds),
        float(calibrated.warmup_seconds),
        float(calibrated.recovery_time_lb),
        {link.name: calibrated.bw_for_link(link) for link in LinkClass},
    )
    return calibrated


def build_recovery_profile(args: Any, runtime: Any, topology: PhysicalTopology) -> RecoveryProfile:
    enabled = getattr(args, "recovery_primitive_profile", "real") == "real"
    if enabled and not torch.cuda.is_available():
        _LOGGER.warning(
            "--recovery-primitive-profile=real requires CUDA; using the synthetic primitive "
            "profile (pass --recovery-primitive-profile none to silence this warning)"
        )
        enabled = False
    tp_sizes = tuple(
        sorted(
            {
                stage.tp_size
                for replica in runtime.topology.layout.replicas
                for stage in replica.stages
            }
        )
    )
    if not enabled:
        profile = PrimitiveProfiler(
            topology,
            profile_groups={f"tp-{size}": None for size in tp_sizes},
            rank=int(getattr(args, "rank", 0)),
            device=torch.device("cpu"),
            enabled=False,
        ).run()
    else:
        device = torch.device("cuda", int(getattr(args, "local_rank", 0)))
        gemm_dtype = torch.float16 if getattr(args, "fp16", False) else torch.bfloat16
        hidden = int(getattr(args, "hidden_size", 0) or 0)
        ffn = int(getattr(args, "ffn_hidden_size", 0) or 0)
        layers = int(getattr(args, "num_layers", 0) or 0)
        stage_shape = (hidden, ffn, layers) if hidden and ffn and layers else None
        profile = PrimitiveProfiler(
            topology,
            profile_groups=_profile_groups(runtime, topology),
            rank=int(getattr(args, "rank", dist.get_rank() if dist.is_initialized() else 0)),
            device=device,
            enabled=True,
            sync_group=runtime.process_groups.active,
            gemm_dtype=gemm_dtype,
            stage_shape=stage_shape,
        ).run()
    if _LOGGER.isEnabledFor(logging.INFO):
        # The full resolved profile, once per compile: the fault-injection
        # calibration reads these numbers straight from the e2e logs.
        _LOGGER.info(
            "recovery_primitive_profile mode=%s compute_by_tp=%s collective_by_tp=%s "
            "p2p_by_link=%s bandwidth_by_link=%s communicator_s=%.6g restart_s=%.6g "
            "warmup_s=%.6g recovery_time_lb=%.6g",
            "real" if enabled else "synthetic",
            dict(profile.compute_seconds_by_tp),
            dict(profile.collective_seconds_by_tp),
            {link.name: float(profile.p2p_seconds_by_link[link]) for link in LinkClass},
            {link.name: float(profile.bw_for_link(link)) for link in LinkClass},
            float(profile.communicator_seconds),
            float(profile.restart_seconds),
            float(profile.warmup_seconds),
            float(profile.recovery_time_lb),
        )
    return _fault_injection_calibration(profile, args)


def load_measurement_table(
    path: str | Path, *, fingerprint: Any = None
) -> MeasurementTable:
    """Load and validate the frozen measured-results artifact.

    The path may point at either form, detected by its own contents:

    * a frozen CALIBRATION artifact (``fingerprint`` + ``items`` +
      ``measurements``) — the calibration job's output — whose fingerprint
      must match this run. A table measured under a different model, batch,
      precision, topology, software stack or executor version describes a
      different machine: reusing it is refused, not warned about. This is
      the only form a production compile (which always supplies its
      ``fingerprint``) accepts — a bare table carries no identity evidence,
      so it can never be proven to describe this machine.
    * a bare measurement table (``schema_version`` + ``samples``), accepted
      ONLY from test harnesses (``fingerprint=None``, the explicit test
      seam): the caller vouches for the table's relevance itself.

    A table that recorded a communication failure is refused outright: it
    describes a broken measurement environment, and accepting it would
    launder a failed run into the decision store. Re-running the calibration
    is the only remedy.
    """

    document = json.loads(Path(path).read_text(encoding="utf-8"))
    bare = not ("fingerprint" in document and "measurements" in document)
    if bare:
        if fingerprint is not None:
            raise RuntimeError(
                f"measurement table {path!r} is a bare table: it carries no run "
                "fingerprint, so a production compile cannot prove it was measured "
                "for this configuration. Freeze it through the calibration driver "
                "(nonuniform_calibration_driver) or load it with fingerprint=None "
                "from a test harness."
            )
        from megatron.core.recovery_decision.measurement import MeasurementTable

        table = MeasurementTable.from_document(document)
        if not table.complete:
            raise RuntimeError(
                f"measurement artifact {path!r} recorded a communication failure; it cannot price "
                "a compile. Re-run the calibration job in a healthy environment."
            )
        return table
    from megatron.core.recovery_decision.calibration import FrozenCalibration

    if fingerprint is None:
        raise RuntimeError(
            f"measurement artifact {path!r} is a frozen calibration and requires the "
            "current run's fingerprint to be checked against; the compile must supply it"
        )
    frozen = FrozenCalibration.from_document(document)
    if frozen.fingerprint != fingerprint:
        raise RuntimeError(
            f"frozen calibration {path!r} was measured under a different run "
            "configuration:\n"
            f"  artifact: {frozen.fingerprint.to_document()}\n"
            f"  this run: {fingerprint.to_document()}\n"
            "Re-run the calibration job for this configuration."
        )
    table = frozen.table()
    if not table.complete:
        raise RuntimeError(
            f"measurement artifact {path!r} recorded a communication failure; it cannot price "
            "a compile. Re-run the calibration job in a healthy environment."
        )
    _LOGGER.info(
        "recovery_measurement_table source=%r measured=%d infeasible=%d",
        table.source,
        table.measured_count,
        len(table.infeasible),
    )
    return table


@dataclass(frozen=True)
class CompileArtifacts:
    """Opt-in compile by-products for tests and measurement scripts.

    Populated only on the rank that ran the recompile (src); empty elsewhere
    in distributed mode. Never part of the broadcast payload.
    """

    realizations: tuple[Realization, ...] = ()
    representatives: tuple[Representative, ...] = ()
    measurement: MeasurementTable = field(default_factory=MeasurementTable)
    certifier_stats: dict = field(default_factory=dict)


def _session_identity(
    *,
    profile: RecoveryProfile,
    fault_model: FaultModel,
    budget: ModelByteBudget,
    layer_flops: float | None,
    model_dims,
    cardinality: int,
    depth: int,
    k: int,
    topology: PhysicalTopology,
    source_layout: NonuniformParallelLayout,
) -> dict:
    """The session base identity: every deterministic-segment input.

    The measurement table is deliberately absent — its content is ROUND
    state (the snapshot carries the verdict overlay and the table version),
    so a session survives table rounds under one identity.
    """

    from megatron.core.recovery_decision.precompile import version_key

    full = version_key(
        profile=profile,
        fault_model=fault_model,
        byte_budget=budget,
        layer_flops=layer_flops,
        model_dims=model_dims,
        cardinality=cardinality,
        depth=depth,
        representatives=k,
        measurement=MeasurementTable(),
        topology=topology,
        source_layout=source_layout,
    )
    full.pop("measurement")
    return full


def _restore_session(
    session,
    *,
    topology: PhysicalTopology,
    profile: RecoveryProfile,
    budget: ModelByteBudget,
    fault_model: FaultModel,
    model_dims,
    layer_flops: float | None,
    measurement: MeasurementTable,
    source_layout: NonuniformParallelLayout,
) -> tuple[CoverageBuild, Certifier, dict]:
    """Rebuild ``(build, certifier, chain)`` from the session's last commit."""

    from megatron.core.recovery_decision.coverage import CoverageBuild
    from megatron.core.recovery_decision.persist import restore_base_assets, restore_session_state

    build = CoverageBuild(infeasible=frozenset(measurement.infeasible))
    stream_checkpoints = {}
    if session.restored_base is not None:
        stream_checkpoints = restore_base_assets(session.restored_base, build=build)
    chain = restore_session_state(session.restored, build=build)
    certifier = Certifier(
        build,
        topology=topology,
        profile=profile,
        budget=budget,
        measurement=measurement,
        fault_model=fault_model,
        model_dims=model_dims,
        num_ranks=source_layout.num_active_ranks,
        layer_flops=layer_flops,
    )
    certifier.attach_stream_checkpoints(stream_checkpoints)
    return build, certifier, chain


def _assemble_store(build) -> DecisionStore:
    """Store assembly: one decision per record identity.

    Each record's ``best`` is its certified argmax, scored exactly once at
    certification; the store is a pure relabeling of the build's records.
    """

    return DecisionStore(
        decisions={
            (record.source, record.delta): record.best for record in build.publish_view()
        },
        covered_keys=frozenset(build.covered_keys),
    )


def _certify_and_assemble(
    build,
    *,
    source_layout: NonuniformParallelLayout,
    topology: PhysicalTopology,
    profile: RecoveryProfile,
    budget: ModelByteBudget,
    fault_model: FaultModel,
    cardinality: int,
    depth: int,
    model_dims,
    layer_flops: float | None,
    measurement: MeasurementTable,
    chain: dict | None = None,
    on_commit=None,
    certifier: Certifier | None = None,
) -> tuple[OnlineRecoveryEngine, CompileArtifacts]:
    """The deterministic compile segment shared by the local and distributed
    rank-0 paths: certify the chain, freeze the build, assemble the engine and
    the artifacts. One definition so the two paths cannot drift apart. A
    resumed session supplies the pre-built ``certifier`` carrying the stream
    replay obligations and the restored ``chain`` container.
    """

    if certifier is None:
        certifier = Certifier(
            build,
            topology=topology,
            profile=profile,
            budget=budget,
            measurement=measurement,
            fault_model=fault_model,
            model_dims=model_dims,
            num_ranks=source_layout.num_active_ranks,
            layer_flops=layer_flops,
        )
    expand_chain(
        build,
        source_layout=source_layout,
        topology=topology,
        profile=profile,
        budget=budget,
        cardinality=cardinality,
        depth=depth,
        model_dims=model_dims,
        certifier=certifier,
        chain=chain,
        on_commit=on_commit,
    )
    realizations = build.freeze()
    store = _assemble_store(build)
    engine = OnlineRecoveryEngine(
        topology=topology, decisions=store.decisions, covered_keys=store.covered_keys
    )
    artifacts = CompileArtifacts(
        realizations=realizations,
        representatives=tuple(build.representatives),
        measurement=measurement,
        certifier_stats=dict(certifier.stats),
    )
    return engine, artifacts


def _table_digest(table: MeasurementTable) -> str:
    """The frozen-table content digest (the publication layer's table summary)."""

    import hashlib
    import json as _json

    return hashlib.sha256(
        _json.dumps(table.to_document(), sort_keys=True).encode("utf-8")
    ).hexdigest()


def _assemble(
    build,
    *,
    certifier: Certifier,
    measurement: MeasurementTable,
    topology: PhysicalTopology,
) -> tuple[OnlineRecoveryEngine, CompileArtifacts]:
    """Freeze the build and assemble the engine + artifacts (the compile's tail)."""

    realizations = build.freeze()
    store = _assemble_store(build)
    engine = OnlineRecoveryEngine(
        topology=topology, decisions=store.decisions, covered_keys=store.covered_keys
    )
    artifacts = CompileArtifacts(
        realizations=realizations,
        representatives=tuple(build.representatives),
        measurement=measurement,
        certifier_stats=dict(certifier.stats),
    )
    return engine, artifacts


def _run_round(
    *,
    build,
    certifier: Certifier,
    chain: dict,
    table: MeasurementTable,
    prior_table: MeasurementTable,
    source_layout: NonuniformParallelLayout,
    topology: PhysicalTopology,
    profile: RecoveryProfile,
    budget: ModelByteBudget,
    cardinality: int,
    depth: int,
    model_dims,
    on_commit=None,
) -> None:
    """Apply a new frozen table to a completed session (the incremental round).

    ``prior_table`` is the table the restored state was certified under (the
    commit snapshot carries it); the diff against it scopes the round.
    """

    from megatron.core.recovery_decision.rounds import RecoverySession

    session = RecoverySession(
        build=build,
        certifier=certifier,
        chain=chain,
        source_layout=source_layout,
        topology=topology,
        profile=profile,
        budget=budget,
        cardinality=cardinality,
        depth=depth,
        model_dims=model_dims,
        measurement=prior_table,
        on_commit=on_commit,
    )
    session.apply_frozen_table(table)


def _compile_local(
    *,
    source_layout: NonuniformParallelLayout,
    topology: PhysicalTopology,
    profile: RecoveryProfile,
    budget: ModelByteBudget,
    fault_model: FaultModel,
    k: int,
    cardinality: int,
    depth: int,
    model_dims,
    measurement: MeasurementTable,
    layer_flops: float | None = None,
    session=None,
) -> tuple[OnlineRecoveryEngine, CompileArtifacts]:
    """Run the whole deterministic compile in-process (tests, exp scripts).

    With a ``session``, the run resumes from the last commit (or cold-starts)
    and commits after every certification step — a kill anywhere costs only
    the work after the last commit. A session whose compile had COMPLETED
    under a different frozen table re-derives the affected decisions
    incrementally (the round path), bit-identical to a cold compile.
    """

    restored_chain = None
    restored_certifier = None
    build = None
    if session is not None and session.restored is not None:
        publish = session.store.load_publish() or {}
        build, restored_certifier, restored_chain = _restore_session(
            session,
            topology=topology,
            profile=profile,
            budget=budget,
            fault_model=fault_model,
            model_dims=model_dims,
            layer_flops=layer_flops,
            measurement=measurement,
            source_layout=source_layout,
        )
        if publish.get("complete"):
            # The restored compile finished. Same frozen table: the session
            # hit serves directly. A DIFFERENT table: the incremental round
            # re-derives the affected decisions.
            if _table_digest(measurement) != publish.get("table_digest"):
                prior_table = MeasurementTable.from_document(
                    session.restored.get("table") or {"schema_version": 1, "samples": []}
                )
                _run_round(
                    build=build,
                    certifier=restored_certifier,
                    chain=restored_chain,
                    table=measurement,
                    prior_table=prior_table,
                    source_layout=source_layout,
                    topology=topology,
                    profile=profile,
                    budget=budget,
                    cardinality=cardinality,
                    depth=depth,
                    model_dims=model_dims,
                    on_commit=lambda certifier, chain: session.commit(
                        build=build,
                        chain=chain,
                        source_layout=source_layout,
                        stream_checkpoints=certifier.stream_checkpoints(),
                        publish={
                            "stage": "table-round",
                            "table_digest": _table_digest(measurement),
                        },
                        table_document=measurement.to_document(),
                    ),
                )
            session.mark_complete()
            return _assemble(
                build, certifier=restored_certifier, measurement=measurement, topology=topology
            )
    if build is None:
        build = process_source_layer(
            source_layout=source_layout,
            topology=topology,
            profile=profile,
            budget=budget,
            cardinality=cardinality,
            depth=depth,
            model_dims=model_dims,
            num_representatives=k,
            infeasible=frozenset(measurement.infeasible),
        )

    def _commit(certifier, chain):
        if session is None:
            return
        session.commit(
            build=build,
            chain=chain,
            source_layout=source_layout,
            stream_checkpoints=certifier.stream_checkpoints(),
            publish={"stage": "chain-expansion", "table_digest": _table_digest(measurement)},
            table_document=measurement.to_document(),
        )

    engine, artifacts = _certify_and_assemble(
        build,
        source_layout=source_layout,
        topology=topology,
        profile=profile,
        budget=budget,
        fault_model=fault_model,
        cardinality=cardinality,
        depth=depth,
        model_dims=model_dims,
        layer_flops=layer_flops,
        measurement=measurement,
        chain=restored_chain,
        on_commit=_commit,
        certifier=restored_certifier,
    )
    if session is not None:
        session.mark_complete()
    return engine, artifacts

def _broadcast_object(payload, group, *, log_label: str):
    """Broadcast one picklable object from the group's rank 0 to every member.

    ``group_src`` (a group-relative rank) is used rather than ``src`` (a
    global rank) because the active group's rank 0 need not be global rank 0
    once faults have removed ranks. ``device`` is pinned for NCCL, which
    otherwise resolves it implicitly from the current device.
    """

    is_src = dist.get_rank(group=group) == 0
    holder = [payload if is_src else None]
    dist.broadcast_object_list(
        holder,
        group=group,
        group_src=0,
        device=(
            torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else None
        ),
    )
    if is_src and _LOGGER.isEnabledFor(logging.INFO):
        _LOGGER.info(
            "recovery compile %s broadcast bytes=%d", log_label, len(pickle.dumps(payload))
        )
    return holder[0]


def _distributed_compile(
    *,
    source_layout: NonuniformParallelLayout,
    active_group,
    topology: PhysicalTopology,
    profile: RecoveryProfile,
    budget: ModelByteBudget,
    fault_model: FaultModel,
    k: int,
    cardinality: int,
    depth: int,
    model_dims,
    measurement: MeasurementTable,
    layer_flops: float | None = None,
    session=None,
) -> tuple[OnlineRecoveryEngine, CompileArtifacts]:
    """Compile on the active group's rank 0 only; broadcast the frozen store.

    A failure on the src rank rides the next broadcast as an ``("error",
    text)`` sentinel so every rank raises the same message before entering
    any further collective. Non-src ranks rebuild the engine from the
    broadcast ``(decisions, covered_keys)`` — the entire online surface.
    The session (rank-0 owned) resumes/commits around the src rank's
    deterministic segment exactly as the local path does.
    """

    is_src = dist.get_rank(group=active_group) == 0

    def _source_layer():
        return process_source_layer(
            source_layout=source_layout,
            topology=topology,
            profile=profile,
            budget=budget,
            cardinality=cardinality,
            depth=depth,
            model_dims=model_dims,
            num_representatives=k,
            infeasible=frozenset(measurement.infeasible),
        )

    def _session_prepare():
        if session is None or session.restored is None:
            return None, None, None
        return _restore_session(
            session,
            topology=topology,
            profile=profile,
            budget=budget,
            fault_model=fault_model,
            model_dims=model_dims,
            layer_flops=layer_flops,
            measurement=measurement,
            source_layout=source_layout,
        )[:3]

    def _commit(certifier, chain):
        if session is not None:
            session.commit(
                build=build,
                chain=chain,
                source_layout=source_layout,
                stream_checkpoints=certifier.stream_checkpoints(),
                publish={"stage": "chain-expansion"},
            )

    engine = None
    artifacts = CompileArtifacts()
    payload = None
    if is_src:
        try:
            build, restored_certifier, restored_chain = _session_prepare()
            if build is None:
                build = _source_layer()
            engine, artifacts = _certify_and_assemble(
                build,
                source_layout=source_layout,
                topology=topology,
                profile=profile,
                budget=budget,
                fault_model=fault_model,
                cardinality=cardinality,
                depth=depth,
                model_dims=model_dims,
                layer_flops=layer_flops,
                measurement=measurement,
                chain=restored_chain,
                on_commit=_commit,
                certifier=restored_certifier,
            )
            if session is not None:
                session.mark_complete(engine)
            payload = ("ok", engine.decisions, engine.covered_keys)
        except Exception as error:  # noqa: BLE001 -- the sentinel needs any failure
            payload = ("error", f"{type(error).__name__}: {error}")
    received = _broadcast_object(payload, active_group, log_label="artifacts")
    if received[0] == "error":
        raise RuntimeError(f"recovery portfolio compile failed on the source rank: {received[1]}")
    if not is_src:
        _, decisions, covered_keys = received
        engine = OnlineRecoveryEngine(
            topology=topology, decisions=decisions, covered_keys=covered_keys
        )
    return engine, artifacts


def clear_compile_caches() -> None:
    """Drop every module-level memoization populated by one compile.

    Called once from ``compile_recovery_portfolio``'s ``finally`` — after
    the compile, never between materialization rounds (the cross-round
    reuse is where the compile's amortization comes from). Idempotent and
    harmless on ranks that never populated the caches.
    """

    placement.clear_compile_caches()
    skeleton_library.clear_compile_caches()
    shape_space.clear_compile_caches()
    shape_rank.clear_compile_caches()
    bounds.clear_factor_grid_cache()


def _layer_flops_from_args(args: Any) -> float | None:
    """Per-microbatch per-layer training FLOPs (the roofline floor's numerator).

    The standard dense-transformer approximation ``6 * parameters * tokens``:
    attention projections plus the two MLP projections dominate, so
    ``per_layer_parameters = 4*h^2 + 2*h*ffn``. Only the populated-GEMM-floor
    path of ``BoundsTables.build`` reads it (the synthetic fallback reproduces
    the per-matmul arithmetic without it); ``None`` when the model dimensions
    are absent.
    """

    hidden = int(getattr(args, "hidden_size", 0) or 0)
    if hidden <= 0:
        return None
    ffn = int(getattr(args, "ffn_hidden_size", 0) or 4 * hidden)
    tokens = max(1, int(getattr(args, "seq_length", 1) or 1)) * max(
        1, int(getattr(args, "micro_batch_size", 1) or 1)
    )
    per_layer_parameters = 4 * hidden * hidden + 2 * hidden * ffn
    return 6.0 * per_layer_parameters * tokens


def compile_recovery_portfolio(
    *,
    args: Any,
    runtime: Any,
    source_layout: NonuniformParallelLayout,
    return_artifacts: bool = False,
    profile: RecoveryProfile | None = None,
    fingerprint: Any = None,
) -> OnlineRecoveryEngine | tuple[OnlineRecoveryEngine, CompileArtifacts]:
    """Profile and compile the recovery decision store for every reachable context.

    Profiling is all-rank (the primitive profiler contains collectives); the
    recompile — coverage BFS, argmax certification, store assembly — runs on
    the active group's rank 0 only and the frozen ``decisions`` +
    ``covered_keys`` are broadcast, saving the per-rank duplication of the
    deterministic CPU segment. Callers without a distributed process group
    (single-process tests, exp scripts) compile the whole thing locally,
    bit-identically to the all-rank behavior. ``return_artifacts=True``
    additionally returns the compile by-products (realizations,
    representatives, measurement table) for tests and measurement scripts —
    populated only on the rank that ran the recompile.

    ``profile`` is the single injection seam for a pre-built profile: when
    given, the compile never re-probes. ``None`` (the production default)
    builds the profile internally. ``fingerprint`` is the current run's
    configuration identity, required when the measurement artifact is a
    frozen calibration (see ``load_measurement_table``).
    """

    topology = PhysicalTopology.from_args(args)
    topology.validate_against_layout(source_layout)
    # ``runtime.process_groups.active`` is the caller-supplied group over the
    # active ranks; its presence plus an initialized default backend is the
    # capability gate for the broadcast path — SimpleNamespace test runtimes
    # carry no process groups and stay on the local path.
    active_group = getattr(getattr(runtime, "process_groups", None), "active", None)
    distributed = active_group is not None and dist.is_available() and dist.is_initialized()
    try:
        if profile is None:
            profile = build_recovery_profile(args, runtime, topology)
        fault_model = FaultModel(
            float(getattr(args, "recovery_weibull_k", 1.0)),
            float(getattr(args, "recovery_weibull_eta", 3600.0)),
        )
        budget = ModelByteBudget.from_args(args)
        k = int(getattr(args, "recovery_representative_count", 3))
        cardinality = int(getattr(args, "recovery_coverage_cardinality", 1))
        depth = int(getattr(args, "recovery_coverage_depth", 1))
        model_dims = stage_local_model_dims(args)
        layer_flops = _layer_flops_from_args(args)
        table_path = getattr(args, "recovery_measurement_table", None)
        measurement = (
            load_measurement_table(table_path, fingerprint=fingerprint)
            if table_path
            else MeasurementTable()
        )

        # The precompile store: an exact-profile hit assembles the store
        # directly — the deterministic compile segment is skipped (primitive
        # probing still runs: the profile prices the version key).
        store = None
        version = None
        store_path = getattr(args, "recovery_precompile_store", None)
        elastic = getattr(args, "nonuniform_parallel_prototype_elastic", None)
        if store_path:
            from megatron.core.recovery_decision.precompile import PrecompileStore, version_key

            store = PrecompileStore(store_path)
            version = version_key(
                profile=profile,
                fault_model=fault_model,
                byte_budget=budget,
                layer_flops=layer_flops,
                model_dims=model_dims,
                cardinality=cardinality,
                depth=depth,
                representatives=k,
                measurement=measurement,
                topology=topology,
                source_layout=source_layout,
            )
            rows = store.lookup(version, source_layout)
            if rows is not None:
                from megatron.core.recovery_decision.precompile import engine_from_rows

                engine = engine_from_rows(rows, source_layout=source_layout, topology=topology)
                if elastic is not None and elastic.faults:
                    engine.validate_recovery_schedule(source_layout, elastic.faults)
                if return_artifacts:
                    return engine, CompileArtifacts(measurement=measurement)
                return engine

        compile_kwargs = dict(
            source_layout=source_layout,
            topology=topology,
            profile=profile,
            budget=budget,
            fault_model=fault_model,
            k=k,
            cardinality=cardinality,
            depth=depth,
            model_dims=model_dims,
            measurement=measurement,
            layer_flops=layer_flops,
        )
        # The session store: opt-in resumable compile (rank-0 only in the
        # distributed path — the non-src ranks receive the broadcast payload
        # and must not race the session directory). Without it the compile
        # runs the identical in-memory path.
        session = None
        session_path = getattr(args, "recovery_session_store", None)
        if session_path and (not distributed or dist.get_rank(group=active_group) == 0):
            from megatron.core.recovery_decision.persist import CompileSession, SessionStore

            session = CompileSession(
                SessionStore(session_path),
                identity=_session_identity(
                    profile=profile,
                    fault_model=fault_model,
                    budget=budget,
                    layer_flops=layer_flops,
                    model_dims=model_dims,
                    cardinality=cardinality,
                    depth=depth,
                    k=k,
                    topology=topology,
                    source_layout=source_layout,
                ),
            )
            session.begin()
            compile_kwargs["session"] = session
        if not distributed:
            engine, artifacts = _compile_local(**compile_kwargs)
        else:
            engine, artifacts = _distributed_compile(
                active_group=active_group, **compile_kwargs
            )

        # Write-back: the compile rank only (non-src ranks received the
        # broadcast payload and must not race the store file).
        if store is not None and (not distributed or dist.get_rank(group=active_group) == 0):
            store.update(version, engine)

        if elastic is not None and elastic.faults:
            engine.validate_recovery_schedule(source_layout, elastic.faults)
        if return_artifacts:
            return engine, artifacts
        return engine
    finally:
        clear_compile_caches()


__all__ = [
    "CompileArtifacts",
    "clear_compile_caches",
    "compile_recovery_portfolio",
    "load_measurement_table",
]
