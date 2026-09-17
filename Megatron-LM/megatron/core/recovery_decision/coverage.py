# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Offline reachable-state argmax-chain compile.

Enumerates the reachable stable-layout space from the initial layout under
``failure -> recovery`` transitions — but the chain rule bounds the frontier:
a record's only expanded child is the layout its certified argmax decision
lands on, so one child per feasible delta instead of every candidate's. The
decision store scores under the same ``(delta_q, fault_model)`` as the
certifier, so the runtime hop always lands on a layout the compile expanded —
the chain is closed by construction, and an end-of-expansion assertion pins
it. Data-lost deltas contribute distance-0 representatives and nothing else:
the engine aborts them (COVERAGE_GAP) before any lookup, so their children
are unreachable and are not expanded.

Every layer is ONE record form. A ``RecordBuild`` accumulates materialized
candidates lazily — the always-materialized RETIRE entry plus the distance-0
representative prefix at creation, everything else on demand — and
``search.Certifier`` materializes (bound-descending, batched per candidate
space) until each record's best entry strictly dominates the strongest absent
bound: the certified argmax, equal to the exhaustive compile's argmax over
the same pool. Entries carry only Delta-Q-free statics; scoring happens once,
inside the certifier. Records keep discovery order; entry order within a
record is insertion order and is order-insensitive downstream (the argmax is
decided by the ``(-utility, name)`` order, never by position). Candidate
spaces are pure functions of ``(survivors, layers, microbatches)``; the
model-dimension filter reduces to a TP-size set (``shape_space``), and an
empty candidate space skips the delta exactly as the exhaustive enumeration
did.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from itertools import combinations
from typing import Mapping

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout, migration_is_feasible
from megatron.core.recovery_decision.context import RecoveryKey, canonicalize
from megatron.core.recovery_decision.perf_models import ModelByteBudget, RecoveryProfile
from megatron.core.recovery_decision.physical_topology import PhysicalTopology
from megatron.core.recovery_decision.placement import (
    PlacementContext,
    RealizedPlacement,
    prepare_placement_context,
    realize_candidate,
)
from megatron.core.recovery_decision.portfolio import (
    CandidateEvaluation,
    StaticEval,
    static_eval,
    structural_key,
)
from megatron.core.recovery_decision.shape_space import (
    allowed_tp_sizes,
    any_dims_ok_shape,
    shape_dims_ok,
    shapes,
)
from megatron.core.recovery_decision.skeleton_library import (
    Skeleton,
    reconfigure_skeleton,
    retire_skeleton,
)
from megatron.core.recovery_decision.static_identity import placement_fingerprint
from megatron.core.recovery_decision.tasks import HandleInfo, HandleReason


def enumerate_faults(active_ranks, *, cardinality: int):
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


class _StaticsMemo:
    """Per-compile ``StaticEval`` memo keyed by (structural identity, fingerprint).

    Two (record, candidate) pairs whose skeletons share a structural key and
    whose realized placements share a physical fingerprint compute identical
    static features bit-for-bit (see ``static_identity``), so the first
    evaluation is reused for the rest. The memo lives inside one compile: its
    key does not include the profile or budget — the cached features are a
    pure function of both — so the first evaluation pins their identity and
    any later evaluation under a different profile or budget raises instead
    of silently returning features computed with the wrong inputs.
    """

    def __init__(self) -> None:
        self.statics: dict[tuple, StaticEval] = {}
        self._identity: tuple[int, int] | None = None

    def evaluate(
        self,
        candidate: Skeleton,
        realized_placement: RealizedPlacement,
        *,
        profile: RecoveryProfile,
        budget: ModelByteBudget,
    ) -> StaticEval:
        identity = (id(profile), id(budget))
        if self._identity is None:
            self._identity = identity
        elif self._identity != identity:
            raise ValueError(
                "one CoverageBuild cannot evaluate statics under different profiles or budgets"
            )
        key = (structural_key(candidate), placement_fingerprint(realized_placement.features))
        static = self.statics.get(key)
        if static is None:
            static = static_eval(realized_placement, profile=profile, budget=budget)
            self.statics[key] = static
        return static


@dataclass(frozen=True)
class RecordEntry:
    """One materialized (candidate, realized, static) triple of a record.

    ``static`` is Delta-Q-free; the certifier scores each entry at most once,
    so the triple never carries a utility itself.
    """

    candidate: Skeleton
    realized: Skeleton
    static: StaticEval


@dataclass(frozen=True)
class Realization:
    """One feasible realization ``omega = (source, delta)`` with its certified argmax.

    ``entries`` keeps materialization (insertion) order; downstream consumers
    are order-insensitive — the argmax was decided by the ``(-utility, name)``
    order over the scored entries. Constructible directly with a
    caller-derived ``argmax``: the frozen oracle builds these with its own
    inline ordering.
    """

    source: NonuniformParallelLayout
    delta: frozenset[int]
    entries: tuple[RecordEntry, ...]
    argmax: CandidateEvaluation


@dataclass(frozen=True)
class Representative:
    """One distance-0 realized sample for sparse Delta-Q profiling."""

    skeleton: Skeleton
    static: StaticEval


@dataclass
class RecordBuild:
    """One feasible realization whose candidates materialize on demand.

    ``entries`` is insertion-ordered and keyed by structural key (O(1)
    membership for the absent-bound walk) and holds PERMANENT static
    assets: place/realize/statics survive every later round, only their
    scoring is round-scoped. ``scored``/``best`` belong to the certifier —
    each entry is scored at most once per round, on the first certify pass
    that touches it, and ``best`` is the running argmax under exactly the
    ``score_candidates`` ``(-utility, name)`` order. Entries inserted after
    a record's certification are audit-only: they are never scored, and
    certification's strict dominance makes them unable to flip ``best``.

    ``walk_pos``/``walk_seen`` are the certifier's walk cursor into the
    space's bound-ordered member stream: positions before ``walk_pos`` held
    shapes present in this record when the walk passed them (production
    never removes entries, so the cursor only moves forward; a shrink
    rewinds the cursor to 0 and drops the suspension certificates), and
    ``walk_seen`` is the entry-count high-water that detects the shrink.

    The dead-set bookkeeping of the pre-task design is gone. ``suspended``
    holds the :class:`tasks.SkipCertificate` list the walk registered —
    tier-B candidate skips and tier-A/bulk region stops — and certification
    is the DERIVED condition ``L_r > max U_t`` over the record's open proof
    tasks (see ``tasks.py``), never a latch. ``handled`` maps the
    structural keys the current frozen table's resource verdict excludes to
    their :class:`tasks.HandleInfo` (reason + table version); the entry
    itself stays in ``entries`` (a permanent static asset priced q=0 under
    the same table), so a later round retracting the verdict flips the
    handled entry and re-judges the position — zero bookkeeping beyond the
    flip. ``queries`` holds the record's open measurement-query targets
    (:class:`tasks.MeasurementQueryTask`, empty until phase 2).
    """

    source: NonuniformParallelLayout
    delta: frozenset[int]
    surviving: tuple[int, ...]
    entries: dict = field(default_factory=dict)
    handled: dict = field(default_factory=dict)
    suspended: list = field(default_factory=list)
    queries: list = field(default_factory=list)
    scored: dict = field(default_factory=dict)
    best: CandidateEvaluation | None = None
    walk_pos: int = 0
    walk_seen: int = 0
    distance: int = 0

    @property
    def space(self) -> tuple[int, int, int]:
        """The ``(survivors, layers, microbatches)`` candidate space this record draws from."""

        return (len(self.surviving), self.source.num_layers, self.source.total_num_microbatches)


class FeasibilityOverlay:
    """The round-scoped feasibility layer over the permanent static assets.

    The current frozen measurement table's deterministic resource verdicts —
    the ``(template_id, descriptor)`` identities whose measured transition
    hit OOM or an illegal layout. Statics are permanent (place/realize/
    evaluate once, reuse across rounds); the overlay is what a ROUND adds
    on top: under the current table an overlaid identity prices at q=0
    (``MeasurementTable.q_hat_post`` serves 0.0 for its own infeasible
    keys), so the argmax excludes it naturally and a retraction is a flip
    of the handled stamp plus a re-judge of one position — zero
    bookkeeping. An empty set (the uncalibrated default) filters nothing.
    """

    def __init__(self, infeasible: frozenset = frozenset()) -> None:
        self.infeasible = infeasible

    def is_infeasible(self, static: StaticEval) -> bool:
        """Whether the current frozen table's resource verdict excludes this identity."""

        if not self.infeasible:
            return False
        key = (static.template_id, static.descriptor)
        return key in self.infeasible

    def with_verdicts(self, infeasible: frozenset) -> "FeasibilityOverlay":
        """The next round's overlay: same layer semantics, new frozen table."""

        return FeasibilityOverlay(infeasible)


class CoverageBuild:
    """Mutable compile state: lazy records, representatives, shared memo.

    Materialization is split by lifetime: :meth:`place_and_realize` produces
    the PERMANENT static assets (placement, realization, ``StaticEval`` —
    memoized by ``_StaticsMemo``, which is provably table-independent), and
    :class:`FeasibilityOverlay` is the round-scoped verdict layer the
    current frozen measurement table contributes on top. An overlaid
    identity stays in ``entries`` — scoring prices it at q=0 — and its
    handled stamp (``tasks.HandleInfo``) carries the table version that
    produced the verdict, so a later round can retract it by flipping the
    stamp and re-judging one position.
    """

    def __init__(self, infeasible: frozenset = frozenset()) -> None:
        self.overlay = FeasibilityOverlay(infeasible)
        self.table_version = 0
        self.publish_filter: set | None = None
        self.records: list[RecordBuild] = []
        self.covered_keys: set[RecoveryKey] = set()
        self.by_space: dict[tuple[int, int, int], list[RecordBuild]] = {}
        self.representatives: list[Representative] = []
        self.memo = _StaticsMemo()
        self._contexts: dict[tuple[NonuniformParallelLayout, tuple[int, ...]], PlacementContext] = (
            {}
        )

    def context_of(
        self,
        layout: NonuniformParallelLayout,
        surviving: tuple[int, ...],
        topology: PhysicalTopology,
    ) -> PlacementContext:
        """Cache the placement context of one ``(layout, surviving)`` pair.

        Materialization places many skeletons on one fixed surviving set; the
        ownership index and canonical supply view are derived once in
        ``prepare_placement_context`` and shared by every candidate.
        """

        key = (layout, tuple(sorted(surviving)))
        context = self._contexts.get(key)
        if context is None:
            context = prepare_placement_context(layout, key[1], topology)
            self._contexts[key] = context
        return context

    def place_and_realize(
        self,
        layout: NonuniformParallelLayout,
        skeleton: Skeleton,
        surviving: tuple[int, ...],
        *,
        topology: PhysicalTopology,
        profile: RecoveryProfile,
        budget: ModelByteBudget,
    ) -> tuple[Skeleton, StaticEval]:
        """Place, realize, and statically evaluate one candidate on one surviving set.

        The PERMANENT half of materialization: the placement context, the
        realized skeleton and the ``StaticEval`` are table-independent
        statics — the memo keys are structural (``_StaticsMemo``), so the
        assets are reusable across rounds verbatim and only their scoring
        is round-scoped.
        """

        context = self.context_of(layout, surviving, topology)
        realized_placement = realize_candidate(context, skeleton)
        static = self.memo.evaluate(skeleton, realized_placement, profile=profile, budget=budget)
        return realized_placement.realized, static

    def add_record(
        self,
        kappa_recovery_key: RecoveryKey,
        source: NonuniformParallelLayout,
        delta,
        surviving,
    ) -> RecordBuild:
        """Create one feasible record and register it in the build's indexes."""

        record = RecordBuild(source=source, delta=frozenset(delta), surviving=surviving)
        self.records.append(record)
        self.covered_keys.add(kappa_recovery_key)
        self.by_space.setdefault(record.space, []).append(record)
        return record

    def insert_entry(
        self, record: RecordBuild, skeleton: Skeleton, realized: Skeleton, static: StaticEval
    ) -> None:
        """Insert one materialized triple into a record; one entry per structural key."""

        key = structural_key(skeleton)
        # Duplicate tripwire: a repeated structural key would make the record
        # distinguishable from the exhaustive compile's.
        if key in record.entries:
            raise RuntimeError("duplicate structural key in record")
        record.entries[key] = RecordEntry(skeleton, realized, static)

    def materialize(
        self,
        record: RecordBuild,
        skeleton: Skeleton,
        *,
        topology: PhysicalTopology,
        profile: RecoveryProfile,
        budget: ModelByteBudget,
    ) -> RecordEntry:
        """Materialize one candidate into a record (place, realize, statics — no scoring).

        The candidate ALWAYS lands in ``entries`` — a permanent static asset.
        When the current round's overlay flags its identity infeasible (a
        measured OOM / illegal layout), the entry stays but scores at q=0
        under the same table (``MeasurementTable.q_hat_post``), so the
        argmax excludes it naturally, and the verdict is stamped into
        ``record.handled`` with the build's table version: a later round
        retracting the verdict flips the stamp and re-judges the position.
        """

        realized, static = self.place_and_realize(
            record.source,
            skeleton,
            record.surviving,
            topology=topology,
            profile=profile,
            budget=budget,
        )
        self.insert_entry(record, skeleton, realized, static)
        if self.overlay.is_infeasible(static):
            record.handled[structural_key(skeleton)] = HandleInfo(
                HandleReason.MEASURED_INFEASIBLE, self.table_version
            )
        return record.entries[structural_key(skeleton)]

    def is_infeasible(self, static: StaticEval) -> bool:
        """Whether the current frozen table's resource verdict excludes this identity."""

        return self.overlay.is_infeasible(static)

    def freeze(self) -> tuple[Realization, ...]:
        """Freeze every record with its certified argmax, in discovery order.

        A round's publication filter (``publish_filter``) restricts the
        frozen view to the records reachable under the current winners; the
        other records keep their certified assets in the session.
        """

        realizations = []
        for record in self.publish_view():
            if record.best is None:
                # Gate guarantee (RETIRE or a non-empty dims-ok shape space)
                # plus certification implies a non-empty best; None here is a
                # compile bug, not a recoverable state.
                raise RuntimeError(
                    f"record froze without a certified argmax: source={record.source!r} "
                    f"delta={sorted(record.delta)}"
                )
            realizations.append(
                Realization(
                    record.source, record.delta, tuple(record.entries.values()), record.best
                )
            )
        return tuple(realizations)

    def publish_view(self) -> list:
        """The records publication reads: the publish filter's subset, or all."""

        if self.publish_filter is None:
            return self.records
        return [record for record in self.records if id(record) in self.publish_filter]


def _record_gate(
    layout: NonuniformParallelLayout, delta, *, allowed, model_dims
) -> tuple[Skeleton | None, bool, bool]:
    """Return ``(retire, retire_ok, space_ok)`` — the closed-form creation gate.

    ``retire_ok or space_ok`` reproduces the exhaustive compile's
    empty-candidate skip; both halves are pinned bit-for-bit against the
    frozen oracle.
    """

    retire = retire_skeleton(layout, frozenset(delta))
    retire_ok = retire is not None and (model_dims is None or _dims_ok(retire.layout, model_dims))
    num_survivors = layout.num_active_ranks - len(delta)
    cap = min(num_survivors, layout.total_num_microbatches)
    space_ok = model_dims is None or any_dims_ok_shape(
        num_survivors, layout.num_layers, cap, allowed
    )
    return retire, retire_ok, space_ok


def process_source_layer(
    *,
    source_layout: NonuniformParallelLayout,
    topology: PhysicalTopology,
    profile: RecoveryProfile,
    budget: ModelByteBudget,
    cardinality: int,
    depth: int,
    model_dims: Mapping[str, int] | None,
    num_representatives: int,
    infeasible: frozenset = frozenset(),
) -> CoverageBuild:
    """BFS distance-0 pass: lazy records plus every representative.

    Runs the initial layer only — one uniform ``_process_delta`` per delta,
    at every depth — and enqueues nothing: every expanded child is chosen
    later, under the calibrated store, by :func:`expand_chain`. Splitting
    here is what lets the sparse ΔQ calibration interleave: the
    representatives it profiles all come from this layer, and the chain
    expansion needs the calibrated store to score children. Data-lost deltas
    are still processed here (while the quota is live, their candidates
    supply representatives; once it is full they are skipped whole — their
    placements had no observer); from distance 1 on they are skipped
    entirely. The skeleton-layout and realized-child model-dimension checks
    collapse into one filter here — relabeling preserves each stage's
    ``(layer range, tp_size)`` and the validator reads only those.
    """

    build = CoverageBuild(infeasible=infeasible)
    allowed = (
        allowed_tp_sizes(model_dims, source_layout.num_active_ranks)
        if model_dims is not None
        else None
    )
    for delta in enumerate_faults(source_layout.active_ranks, cardinality=cardinality):
        kappa = canonicalize(source_layout, delta, topology)
        feasible = migration_is_feasible(source_layout, delta)
        want_reps = len(build.representatives) < num_representatives
        _process_delta(
            build,
            layout=source_layout,
            delta=delta,
            kappa=kappa,
            topology=topology,
            profile=profile,
            budget=budget,
            allowed=allowed,
            model_dims=model_dims,
            feasible=feasible,
            want_reps=want_reps,
            collect_reps=True,
            num_representatives=num_representatives,
        )
    return build


def expand_chain(
    build: CoverageBuild,
    *,
    source_layout: NonuniformParallelLayout,
    topology: PhysicalTopology,
    profile: RecoveryProfile,
    budget: ModelByteBudget,
    cardinality: int,
    depth: int,
    model_dims: Mapping[str, int] | None,
    certifier,
    chain: dict | None = None,
    on_commit=None,
) -> dict:
    """Certify the source layer and expand the argmax chain to the depth bound.

    Mutates ``build`` in place and returns the live chain state
    ``{"frontier": [(layout, distance)], "visited": set, "landings": [...]}`` — a fresh caller
    passes ``None`` (the seed loop runs) and a resumed session passes the
    restored container (the seed loop is skipped: its records came back
    certified in the snapshot, and certification is idempotent for anything
    a kill cost). The chain rule: a record's only expanded child is its
    CERTIFIED argmax's landing layout, so one child per feasible delta
    instead of every candidate's. The seed loop certifies every distance-0
    record first (they were created before the ΔQ calibration, so they
    cannot be certified at creation); the BFS certifies each record at its
    creation point. Data-lost deltas contribute no record and no child from
    distance 1 on: the engine aborts them (COVERAGE_GAP) before any lookup,
    so their children are unreachable by construction. ``source_layout`` is
    passed explicitly (the build does not store it): it seeds ``visited``
    and the shape filter is derived from its rank count exactly as the
    source pass derived its own. ``on_commit(chain)`` fires after each
    record's certification so a session can checkpoint between chain steps.
    """

    allowed = (
        allowed_tp_sizes(model_dims, source_layout.num_active_ranks)
        if model_dims is not None
        else None
    )
    if chain is None:
        chain = {"frontier": deque(), "visited": set(), "landings": []}
        if depth <= 1:
            # The source layer is the leaf layer; nothing to expand, but every
            # record still needs its certified argmax for the decision store.
            for record in build.records:
                certifier.certify(record)
                if on_commit is not None:
                    on_commit(certifier, chain)
            return chain
        # Seed: at entry the build holds only the source layer, so its records
        # are exactly the distance-0 set, in discovery order.
        chain["visited"].add(source_layout)
        for record in build.records:
            certifier.certify(record)
            child = record.best.skeleton.layout
            chain["landings"].append(child)
            if child not in chain["visited"]:
                chain["visited"].add(child)
                chain["frontier"].append((child, 1))
        # One commit for the whole seed layer: its records and landings are
        # atomic in the snapshot, so a restore never sees a half-seeded
        # source layer.
        if on_commit is not None:
            on_commit(certifier, chain)
    else:
        chain["frontier"] = deque(chain["frontier"])
    while chain["frontier"]:
        layout, distance = chain["frontier"].popleft()
        expand_children = distance + 1 < depth
        for delta in enumerate_faults(layout.active_ranks, cardinality=cardinality):
            if not migration_is_feasible(layout, delta):
                continue  # data-lost: runtime-aborted before any lookup
            kappa = canonicalize(layout, delta, topology)
            record = _process_delta(
                build,
                layout=layout,
                delta=delta,
                kappa=kappa,
                topology=topology,
                profile=profile,
                budget=budget,
                allowed=allowed,
                model_dims=model_dims,
                feasible=True,
                want_reps=False,
                collect_reps=False,
                num_representatives=0,
            )
            if record is None:
                continue  # the exhaustive compile's empty-candidate skip
            record.distance = distance
            certifier.certify(record)
            if expand_children:
                child = record.best.skeleton.layout
                chain["landings"].append(child)
                if child not in chain["visited"]:
                    chain["visited"].add(child)
                    chain["frontier"].append((child, distance + 1))
            if on_commit is not None:
                on_commit(certifier, chain)
    _assert_chain_closed(
        build,
        chain["landings"],
        source_layout=source_layout,
        cardinality=cardinality,
        allowed=allowed,
        model_dims=model_dims,
    )
    return chain


def _assert_chain_closed(
    build: CoverageBuild,
    landings,
    *,
    source_layout: NonuniformParallelLayout,
    cardinality: int,
    allowed,
    model_dims,
) -> None:
    """Fail fast unless every expanded landing layout is covered by the build.

    A landing layout ``L`` is covered iff it is the initial source, or some
    record of the build sits on it, or ``L`` is a degenerate terminal — every
    feasible delta of ``L`` fails the record-creation gate (closed-form, no
    placement). A degenerate terminal is a legal state the exhaustive compile
    also produces: at runtime, a data-lost fault on ``L`` aborts COVERAGE_GAP
    and a feasible-but-gate-empty one surfaces UNSEEN — current behavior, not
    a compile bug. Anything else means the chain rule lost a hop.
    """

    sources = {record.source for record in build.records}
    for landing in landings:
        if landing == source_layout or landing in sources:
            continue
        for delta in enumerate_faults(landing.active_ranks, cardinality=cardinality):
            if not migration_is_feasible(landing, delta):
                continue
            _, retire_ok, space_ok = _record_gate(
                landing, delta, allowed=allowed, model_dims=model_dims
            )
            if retire_ok or space_ok:
                raise RuntimeError(
                    f"chain rule lost a hop: landing layout {landing!r} has a coverable "
                    "delta but no record"
                )


def _process_delta(
    build: CoverageBuild,
    *,
    layout: NonuniformParallelLayout,
    delta,
    kappa,
    topology: PhysicalTopology,
    profile: RecoveryProfile,
    budget: ModelByteBudget,
    allowed,
    model_dims,
    feasible: bool,
    want_reps: bool,
    collect_reps: bool,
    num_representatives: int,
) -> RecordBuild | None:
    """Create one delta's lazy record; return it (``None`` when nothing is kept).

    The ``retire_ok or space_ok`` gate and the ``feasible or want_reps`` gate
    look redundant — they are not: the first reproduces the exhaustive
    compile's empty-candidate skip, the second its data-lost-delta skip, and
    both are pinned bit-for-bit against the frozen oracle. The global
    representative quota is re-read LIVE inside the loop
    (``len(build.representatives) < num_representatives``) because earlier
    candidates of this same delta can fill it — callers must not snapshot it.
    The caller owns the frontier: which child (if any) is expanded from the
    record is the chain rule's decision, made in :func:`expand_chain`.
    """

    retire, retire_ok, space_ok = _record_gate(
        layout, delta, allowed=allowed, model_dims=model_dims
    )
    if not (retire_ok or space_ok):
        return None  # the exhaustive compile's empty-candidate skip
    if not (feasible or want_reps):
        return None
    surviving = tuple(rank for rank in layout.active_ranks if rank not in delta)
    record = None
    if feasible:
        record = build.add_record(kappa.recovery_key, layout, delta, surviving)
    if collect_reps and len(build.representatives) < num_representatives:
        # Representative prefix: canonical candidate order (RETIRE last),
        # feasibility-agnostic, global cap across deltas.
        for skeleton in _candidate_order(layout, delta, allowed, retire, retire_ok):
            realized, static = build.place_and_realize(
                layout, skeleton, surviving, topology=topology, profile=profile, budget=budget
            )
            if build.is_infeasible(static):
                # The same deterministic resource verdict the overlay stamps
                # at materialization: a representative must be a candidate,
                # and an infeasible one is not.
                continue
            build.representatives.append(Representative(realized, static))
            if record is not None:
                build.insert_entry(record, skeleton, realized, static)
            if len(build.representatives) >= num_representatives:
                break
    if record is not None and retire_ok:
        # RETIRE is record-agnostic, so every feasible record carries it from
        # creation — the one candidate no certification round may miss.
        if not any(entry.candidate is retire for entry in record.entries.values()):
            build.materialize(record, retire, topology=topology, profile=profile, budget=budget)
    return record


def _candidate_order(layout, delta, allowed, retire, retire_ok):
    """Canonical candidate order: dims-ok reconfigures, then RETIRE last.

    ``allowed`` must be ``None`` exactly when the coverage build ran without
    model dimensions — an ``allowed`` of ``None`` here skips the shape filter,
    so the caller's None-means-no-dims coupling is load-bearing.
    """

    num_survivors = layout.num_active_ranks - len(delta)
    total_microbatches = layout.total_num_microbatches
    for shape in shapes(num_survivors, layout.num_layers, min(num_survivors, total_microbatches)):
        if allowed is not None and not shape_dims_ok(shape, allowed):
            continue
        yield reconfigure_skeleton(shape, total_microbatches)
    if retire_ok:
        yield retire


__all__ = [
    "CoverageBuild",
    "Realization",
    "RecordBuild",
    "RecordEntry",
    "Representative",
    "expand_chain",
    "process_source_layer",
]
