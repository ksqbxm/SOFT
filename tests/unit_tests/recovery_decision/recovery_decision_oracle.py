# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Reference transcription of the certified-argmax recovery spec (Rule R).

SPEC CHANGE (called out, 2026-09-02): this module was retranscribed from the
chain-spec pipeline (argmax-chain coverage + k-subset Rule R table, pinned
2026-08-31) to the certified-argmax spec — the equivalence that matters is
"served argmax == exhaustive argmax", so the oracle compiles the same
reachable record set (one record per feasible delta; a record's only
expanded child is its exhaustive argmax's landing layout), fully
materializes every record it keeps, and the decision store carries exactly
one entry per record identity: the record's exhaustive argmax. The k-subset
selection, its certificates, and the audit tail are gone from the spec this
file defines.

It deliberately imports the stable primitives (``place``, ``realize_skeleton``,
``enumerate_skeletons``, ``static_eval``, ``utility``, the record dataclasses)
rather than reimplementing them — those are independently pinned by the
brute-force placement parity tests and the golden placement/score snapshots.
Only the orchestration under change is transcribed: the oracle places through
the raw ``place``/``realize_skeleton`` seam (no canonical supply views, no
statics memo), fully materializes every record it keeps (no laziness), and
derives the ``(-utility, name)`` order inline instead of calling
``portfolio.score_candidates`` — so the production shortcuts and the
production ordering seam both stay checkable against it. Later edits to
``coverage.py`` / ``compiler.py`` must not touch this file; if the oracle
ever needs a fix, the capture was faulty and the change must be called out.
The one standing exception: the measurement-table load below may track
``compiler.load_measurement_table`` verbatim — it delegates to the production
loader rather than transcribing it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Mapping

from megatron.core.nonuniform_parallel_layout import (
    NonuniformParallelLayout,
    migration_is_feasible,
    stage_local_model_dims,
)
from megatron.core.recovery_decision.compiler import (
    build_recovery_profile,
    load_measurement_table,
)
from megatron.core.recovery_decision.context import canonicalize
from megatron.core.recovery_decision.coverage import Realization, RecordEntry, Representative
from megatron.core.recovery_decision.engine import OnlineRecoveryEngine
from megatron.core.recovery_decision.fault_cycle import FaultModel
from recovery_decision_test_shims import DeltaQStore
from megatron.core.recovery_decision.perf_models import ModelByteBudget
from megatron.core.recovery_decision.physical_topology import PhysicalTopology
from megatron.core.recovery_decision.placement import (
    RealizedPlacement,
    place,
    prepare_placement_context,
)
from megatron.core.recovery_decision.portfolio import CandidateEvaluation, static_eval, utility
from megatron.core.recovery_decision.skeleton_library import (
    Skeleton,
    enumerate_skeletons,
    realize_skeleton,
)
from megatron.core.recovery_decision.static_identity import physical_features


def _enumerate_faults(active_ranks, *, cardinality: int):
    """Yield non-empty fault subsets of ``active_ranks`` of size 1..``cardinality``."""

    ranks = tuple(active_ranks)
    upper = min(cardinality, len(ranks))
    for size in range(1, upper + 1):
        for combo in combinations(ranks, size):
            yield combo


def _dims_ok(layout: NonuniformParallelLayout, model_dims: Mapping[str, int]) -> bool:
    try:
        layout.validate_stage_local_model_dims(**model_dims)
    except Exception:
        return False
    return True


@dataclass
class _OracleRecord:
    """One fully materialized oracle record: (source, delta, statics)."""

    source: NonuniformParallelLayout
    delta: frozenset[int]
    statics: list = field(default_factory=list)  # (candidate, realized, static) triples


@dataclass
class OracleCoverageBuild:
    """The oracle's mutable compile state: plain lists, fully materialized."""

    records: list = field(default_factory=list)
    covered_keys: set = field(default_factory=set)
    representatives: list = field(default_factory=list)

    def freeze(self, *, measurement: DeltaQStore, fault_model: FaultModel) -> tuple[Realization, ...]:
        return tuple(
            Realization(
                record.source,
                record.delta,
                tuple(RecordEntry(*triple) for triple in record.statics),
                _argmax(record.statics, measurement=measurement, fault_model=fault_model),
            )
            for record in self.records
        )


def _realize(context, candidate) -> RealizedPlacement:
    """Place and realize one candidate through the raw primitives (no production wrapper)."""

    placement = place(context, candidate)
    child = realize_skeleton(candidate, placement)
    realized = Skeleton(
        layout=child,
        is_retire=candidate.is_retire,
        retired_replica_ids=candidate.retired_replica_ids,
        name=candidate.name,
    )
    features = physical_features(child, context.topology, context.source_owner)
    return RealizedPlacement(realized=realized, placement=placement, features=features)


def _argmax(statics, *, measurement: DeltaQStore, fault_model: FaultModel) -> CandidateEvaluation:
    """The record's exhaustive argmax, per the canonical ``(-utility, name)`` order."""

    return min(
        (
            CandidateEvaluation(
                realized, *utility(static, measurement=measurement, fault_model=fault_model)
            )
            for _, realized, static in statics
        ),
        key=lambda item: (-item.utility, item.skeleton.name),
    )


def oracle_process_source_layer(
    *,
    source_layout: NonuniformParallelLayout,
    topology: PhysicalTopology,
    profile: object,
    budget: ModelByteBudget,
    cardinality: int,
    depth: int,
    model_dims: Mapping[str, int] | None,
    num_representatives: int,
) -> OracleCoverageBuild:
    """Distance-0 pass of the certified-argmax spec: exhaustive equivalents.

    Every delta with a non-empty dims-filtered candidate set is processed;
    feasible deltas keep an exhaustively materialized record, and data-lost
    deltas contribute representatives while the quota is live (skipped whole
    once it is full — their placements have no observer). No child is
    expanded here; that decision belongs to :func:`oracle_expand_chain`,
    under the calibrated store.
    """

    build = OracleCoverageBuild()
    for delta in _enumerate_faults(source_layout.active_ranks, cardinality=cardinality):
        candidates = enumerate_skeletons(source_layout, delta)
        if model_dims is not None:
            candidates = tuple(s for s in candidates if _dims_ok(s.layout, model_dims))
        if not candidates:
            continue
        feasible = migration_is_feasible(source_layout, delta)
        want_reps = len(build.representatives) < num_representatives
        if not (feasible or want_reps):
            continue
        kappa = canonicalize(source_layout, delta, topology)
        surviving = tuple(rank for rank in source_layout.active_ranks if rank not in delta)
        context = prepare_placement_context(source_layout, surviving, topology)
        record = None
        if feasible:
            record = _OracleRecord(source_layout, frozenset(delta))
            build.records.append(record)
            build.covered_keys.add(kappa.recovery_key)
        for candidate in candidates:
            realized_placement = _realize(context, candidate)
            realized = realized_placement.realized
            if len(build.representatives) < num_representatives:
                static = static_eval(realized_placement, profile=profile, budget=budget)
                build.representatives.append(Representative(realized, static))
            elif feasible:
                static = static_eval(realized_placement, profile=profile, budget=budget)
            else:
                continue  # quota full and data-lost: no observer for this placement
            if feasible:
                record.statics.append((candidate, realized, static))
    return build


def oracle_expand_chain(
    build: OracleCoverageBuild,
    *,
    source_layout: NonuniformParallelLayout,
    topology: PhysicalTopology,
    profile: object,
    budget: ModelByteBudget,
    cardinality: int,
    depth: int,
    model_dims: Mapping[str, int] | None,
    measurement: DeltaQStore,
    fault_model: FaultModel,
) -> None:
    """Chain expansion of the certified-argmax spec: one argmax child per feasible delta.

    Mutates ``build`` in place and returns nothing. The seed scores every
    distance-0 record (at entry the build holds only that layer) and enqueues
    each one's exhaustive argmax landing layout; from distance 1 on, data-lost
    deltas are skipped entirely and every feasible delta keeps its full record
    — exhaustively materialized, the oracle has no laziness — expanding at
    non-leaf distances to that record's argmax landing layout.
    """

    if depth <= 1:
        return
    visited: set[NonuniformParallelLayout] = {source_layout}
    frontier: deque[tuple[NonuniformParallelLayout, int]] = deque()
    for record in build.records:
        child = _argmax(record.statics, measurement=measurement, fault_model=fault_model).skeleton.layout
        if child not in visited:
            visited.add(child)
            frontier.append((child, 1))
    while frontier:
        layout, distance = frontier.popleft()
        expand_children = distance + 1 < depth
        for delta in _enumerate_faults(layout.active_ranks, cardinality=cardinality):
            if not migration_is_feasible(layout, delta):
                continue
            candidates = enumerate_skeletons(layout, delta)
            if model_dims is not None:
                candidates = tuple(s for s in candidates if _dims_ok(s.layout, model_dims))
            if not candidates:
                continue
            kappa = canonicalize(layout, delta, topology)
            surviving = tuple(rank for rank in layout.active_ranks if rank not in delta)
            context = prepare_placement_context(layout, surviving, topology)
            record = _OracleRecord(layout, frozenset(delta))
            for candidate in candidates:
                realized_placement = _realize(context, candidate)
                static = static_eval(realized_placement, profile=profile, budget=budget)
                record.statics.append((candidate, realized_placement.realized, static))
            build.records.append(record)
            build.covered_keys.add(kappa.recovery_key)
            if expand_children:
                child = _argmax(
                    record.statics, measurement=measurement, fault_model=fault_model
                ).skeleton.layout
                if child not in visited:
                    visited.add(child)
                    frontier.append((child, distance + 1))


@dataclass(frozen=True)
class OracleCompile:
    """The frozen oracle compile product, mirroring the production artifacts."""

    realizations: tuple[Realization, ...]
    covered_keys: frozenset
    representatives: tuple[Representative, ...]


def oracle_compile_coverage_graph(
    *,
    source_layout: NonuniformParallelLayout,
    topology: PhysicalTopology,
    profile: object,
    budget: ModelByteBudget,
    cardinality: int,
    depth: int,
    model_dims: Mapping[str, int] | None,
    num_representatives: int,
    measurement: DeltaQStore,
    fault_model: FaultModel,
) -> OracleCompile:
    """Both certified-argmax segments under one supplied residual store.

    The no-interleave composition for callers that do not calibrate between
    the segments; the full driver below interleaves explicitly instead.
    """

    build = oracle_process_source_layer(
        source_layout=source_layout,
        topology=topology,
        profile=profile,
        budget=budget,
        cardinality=cardinality,
        depth=depth,
        model_dims=model_dims,
        num_representatives=num_representatives,
    )
    oracle_expand_chain(
        build,
        source_layout=source_layout,
        topology=topology,
        profile=profile,
        budget=budget,
        cardinality=cardinality,
        depth=depth,
        model_dims=model_dims,
        measurement=measurement,
        fault_model=fault_model,
    )
    return OracleCompile(
        realizations=build.freeze(measurement=measurement, fault_model=fault_model),
        covered_keys=frozenset(build.covered_keys),
        representatives=tuple(build.representatives),
    )


def oracle_compile_recovery_portfolio(
    *, args: Any, runtime: Any, source_layout: NonuniformParallelLayout
) -> OnlineRecoveryEngine:
    """Certified-argmax mirror of ``compiler.compile_recovery_portfolio``.

    Driver order mirrors the production compile: source layer, the frozen
    measurement table, the chain expansion under that table, then the
    argmax-only decision store.
    """

    topology = PhysicalTopology.from_args(args)
    topology.validate_against_layout(source_layout)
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

    build = oracle_process_source_layer(
        source_layout=source_layout,
        topology=topology,
        profile=profile,
        budget=budget,
        cardinality=cardinality,
        depth=depth,
        model_dims=model_dims,
        num_representatives=k,
    )
    table_path = getattr(args, "recovery_measurement_table", None)
    measurement = load_measurement_table(table_path) if table_path else DeltaQStore()
    oracle_expand_chain(
        build,
        source_layout=source_layout,
        topology=topology,
        profile=profile,
        budget=budget,
        cardinality=cardinality,
        depth=depth,
        model_dims=model_dims,
        measurement=measurement,
        fault_model=fault_model,
    )
    realizations = build.freeze(measurement=measurement, fault_model=fault_model)
    return OnlineRecoveryEngine(
        topology=topology,
        decisions={
            (realization.source, realization.delta): realization.argmax
            for realization in realizations
        },
        covered_keys=frozenset(build.covered_keys),
    )
