# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Per-record argmax certification over the lazy coverage records.

The records built by the coverage build (``coverage.process_source_layer``
plus ``coverage.expand_chain``) start with their RETIRE entry and whatever
the distance-0 representative prefix materialized; everything else
materializes here, on demand, until the record's argmax is CERTIFIED:

* SC2 — a record is certified when its best materialized utility STRICTLY
  dominates the bounds of every absent candidate. The walk reads members
  from ``SpaceSearch``'s lazy quotient stream (``quotient.QuotientStream``)
  in the eager scan's exact stable order (own ``utility_ub`` desc, canonical
  member key asc); the position's bound is the member's own tier-A bound,
  so the stop at the first absent candidate below best certifies every
  deeper absent with it — and the stream's generation frontier (the
  water-filling prefix bound, which dominates every ungenerated member
  bound) doubles as a bulk tail certificate: the walk never generates below
  best. On the way, the tighter TIER-B bound (``absent_bound_ub`` — the
  tier-A bound with the erl factor re-evaluated at the absent shape's
  per-record r floor, constants plus ``bytes_lb``/``beta_ub``) skips
  candidates tier A cannot certify, so the erl evaluation stays pops-scale,
  never walk-scale. Both bounds are admissible over every realization of a
  shape, so no skipped candidate can reach ``best.utility`` — not even tie
  it — and the ``(-utility, name)`` order among the materialized entries
  decides the argmax exactly as the exhaustive compile's full-pool order
  would. Equality materializes (strict check): a tied absent candidate
  could win by name, so it must be brought into the pool. Skip verdicts
  are monotone-safe (best only improves and the bounds never change), so
  the walk cursor advances past skipped positions for good.

Soundness and termination:

* Each certification step materializes the record's strongest absent shape
  (first in the stream's order) into EVERY record of that space. At
  certification, every shape earlier in the stream is already present in
  the record, so any shape materialized later — for this record or a
  sibling — sits at a deeper bound position with bound at most the
  certified one: post-certification inserts can only tie or trail ``best``
  and never flip it (monotone). Their scoring is skipped — they are
  audit-only statics. Each record walks the shared stream through its own
  cursor, so a record created after earlier walks drained deeper positions
  still finds its own strongest absent shape.
* Termination never depends on bound tightness: each step adds one shape to
  the record — as a scored entry, or as a ``rejected`` key when the frozen
  table's resource verdict drops it — the space is finite, and a record
  holding every dims-ok shape of its space (present or rejected) is
  exhaustive.

Scoring happens exactly once per entry, on the first certify pass that
touches it (distance-0 records are created before the ΔQ calibration, so
nothing can be scored at insertion). The running ``best`` shares the
literal ``(-utility, name)`` comparison of ``portfolio.score_candidates``
— the single ordering seam — and each scored evaluation carries the
entry's REALIZED skeleton, which is what the decision store serves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from megatron.core.recovery_decision.bounds import FP_SLACK, BoundsTables
from megatron.core.recovery_decision.bounds import bytes_lb as bytes_lb_bound
from megatron.core.recovery_decision.bounds import q_post_ub
from megatron.core.recovery_decision.coverage import CoverageBuild, RecordBuild
from megatron.core.recovery_decision.fault_cycle import FaultModel, expected_residual_life
from megatron.core.recovery_decision.measurement import MeasurementTable
from megatron.core.recovery_decision.perf_models import ModelByteBudget, RecoveryProfile
from megatron.core.recovery_decision.physical_topology import PhysicalTopology
from megatron.core.recovery_decision.physical_topology import reachable_link_classes
from megatron.core.recovery_decision.portfolio import CandidateEvaluation, structural_key, utility
from megatron.core.recovery_decision.quotient import QuotientStream
from megatron.core.recovery_decision.shape_space import allowed_tp_sizes
from megatron.core.recovery_decision.skeleton_library import reconfigure_skeleton
from megatron.core.recovery_decision.static_identity import source_class_counts, target_class_counts
from megatron.core.recovery_decision.warm_start import family_shapes


def absent_bound_ub(
    shape,
    total_microbatches: int,
    tables: BoundsTables,
    bytes_lb_value: float,
    fault_model: FaultModel,
) -> float:
    """Tier-B certify bound: the tier-A utility bound with the erl factor
    re-evaluated at the absent shape's per-record r floor (constants +
    bytes_lb / beta_ub), CREDIT-CORRECTED.

    Admissible by construction: ``q_post_ub`` composes, ``bytes_lb`` is a
    transportation lower bound on the record's own migration bytes,
    ``beta_ub`` never underestimates the effective bandwidth (drop-the-term
    when the bandwidth table is partial), and the erl factor is
    ``bounds.credit_factor_ub`` — the pause-progress credit ``G/q`` (one
    target iteration over the bound's own ``q_ub``) subtracted from the
    floor before erl is evaluated, with the clamped regime bounded
    separately. A floor-only factor could sit above the model's true
    ``[R_wall - G/q]+`` for a credit-bearing candidate, and the strict SC2
    skip would then discard the genuine argmax. Under zero coverage
    (``r_const == 0`` and ``bytes_lb_value / inf == 0.0``) the factor is
    exactly ``erl(0) == MTTF``, so the uncalibrated values are unchanged.
    Module-level so the certify monkeypatch tests can pin it directly.
    """

    from megatron.core.recovery_decision.bounds import credit_factor_ub

    q_ub = q_post_ub(shape, total_microbatches, tables)
    r_floor = tables.r_const + bytes_lb_value / tables.beta_ub
    factor = credit_factor_ub(
        tables,
        r_floor=r_floor,
        q_ub=q_ub,
        credit_samples=float(total_microbatches * tables.micro_batch_size),
    )
    return q_ub * factor * FP_SLACK


@dataclass
class SpaceSearch:
    """Lazy member stream over one ``(survivors, layers, microbatches)`` space.

    The space is never scanned or materialized: ``quotient.QuotientStream``
    generates fold classes best-first under the water-filling prefix bound
    and emits members in (own ``utility_ub`` desc, canonical member key asc)
    order — the eager scan's stable order bit-for-bit, unconditionally, at
    lazy-generation cost instead of O(|space|). The tier-A comparison value
    is the kernel's own bound, computed from ``tables`` and pinned to
    ``utility_ub`` by the differential harness. Positions index the emitted
    prefix; records resume through ``positions_from(start)``, each holding
    its own cursor, so only a record's first walk pulls the prefix and later
    walks continue where they stopped.
    """

    num_ranks: int
    num_layers: int
    total_microbatches: int
    allowed: frozenset[int] | None
    tables: BoundsTables
    stats: dict
    _stream: QuotientStream | None = field(default=None, repr=False)

    @property
    def cap(self) -> int:
        return min(self.num_ranks, self.total_microbatches)

    def stream(self) -> QuotientStream:
        if self._stream is None:
            self._stream = QuotientStream(
                num_ranks=self.num_ranks,
                num_layers=self.num_layers,
                total_microbatches=self.total_microbatches,
                allowed=self.allowed,
                tables=self.tables,
                stats=self.stats,
            )
        return self._stream

    def positions_from(self, start: int, *, stop_below: float | None = None):
        """Yield ``(position, shape, bound)`` at/after ``start``.

        ``start`` must not exceed the emitted prefix length; ``stop_below``
        (the walk's current best utility) arms the stream's bulk tail
        certificate. See ``QuotientStream.positions``.
        """

        yield from self.stream().positions(start, stop_below=stop_below)


class Certifier:
    """Materialize each record until its argmax is certified (SC2, strict)."""

    def __init__(
        self,
        build: CoverageBuild,
        *,
        topology: PhysicalTopology,
        profile: RecoveryProfile,
        budget: ModelByteBudget,
        measurement: MeasurementTable,
        fault_model: FaultModel,
        model_dims: Mapping[str, int | None] | None,
        num_ranks: int,
        layer_flops: float | None = None,
    ) -> None:
        self.build = build
        self.topology = topology
        self.profile = profile
        self.budget = budget
        self.measurement = measurement
        self.fault_model = fault_model
        self.allowed = allowed_tp_sizes(model_dims, num_ranks) if model_dims is not None else None
        self.tables = BoundsTables.build(
            profile=profile,
            measurement=measurement,
            fault_model=fault_model,
            num_ranks=num_ranks,
            micro_batch_size=budget.micro_batch_size,
            layer_flops=layer_flops,
            reachable_tp_links=reachable_link_classes(topology),
        )
        self.spaces: dict[tuple[int, int, int], SpaceSearch] = {}
        self._shape_keys: dict = {}  # (shape, microbatches) -> structural key
        self.stats = {
            "pops": 0,
            "replay_steps": 0,
            "skips": 0,
            "bytes_lb_calls": 0,
            "clusters_seen": 0,
            "members_emitted": 0,
        }
        self._bytes_lb_memo: dict = {}  # (source, delta, shape) -> byte floor
        self._last_stop_bound: float | None = None  # tier-A stop of one walk
        self._warm_start_cache: dict = {}  # space -> RateTables for the U* family

    # -- space plumbing ---------------------------------------------------------

    def space_of(self, record: RecordBuild) -> SpaceSearch:
        space_key = record.space
        space = self.spaces.get(space_key)
        if space is None:
            space = SpaceSearch(
                num_ranks=space_key[0],
                num_layers=space_key[1],
                total_microbatches=space_key[2],
                allowed=self.allowed,
                tables=self.tables,
                stats=self.stats,
            )
            self.spaces[space_key] = space
        return space

    def _shape_key(self, shape, total_microbatches: int):
        memo_key = (shape, total_microbatches)
        key = self._shape_keys.get(memo_key)
        if key is None:
            key = structural_key(reconfigure_skeleton(shape, total_microbatches))
            self._shape_keys[memo_key] = key
        return key

    def _materialize_into_space(self, space_key: tuple[int, int, int], shape) -> None:
        """Materialize one shape into every record of its space lacking the key.

        One pop amortizes across the space's siblings: they share the
        candidate space, so the shape that unblocks one record usually
        unblocks them all. Terminal records are skipped: their certified
        argmax is latched (strict SC2 dominance makes every later insert
        unable to flip it), so materializing into them is pure waste — the
        terminal bulk tail makes this the common case at scale.
        """

        skeleton = reconfigure_skeleton(shape, space_key[2])
        key = self._shape_key(shape, space_key[2])
        for record in self.build.by_space[space_key]:
            if record.stream_terminal:
                continue
            if key not in record.entries and key not in record.rejected:
                entry = self.build.materialize(
                    record,
                    skeleton,
                    topology=self.topology,
                    profile=self.profile,
                    budget=self.budget,
                )
                if entry is None:
                    # The frozen table's resource verdict dropped the
                    # candidate: latch the rejection so this record's walk
                    # advances past the shape instead of re-serving it (the
                    # strongest absent shape would otherwise repeat forever).
                    record.rejected.add(key)

    # -- certification ------------------------------------------------------------

    def _bytes_lb(self, record: RecordBuild, shape) -> float:
        """The record's own transportation byte floor for ``shape`` (memoized per identity).

        Exact per record by construction — the record's surviving set fixes
        the source ownership classes — so the tier-B bound built on it is
        admissible even for records that join a space late. The shard bytes
        are priced per target class, exactly what ``estimate_migration_bytes``
        charges per mismatched slot.
        """

        key = (record.source, record.delta, shape)
        value = self._bytes_lb_memo.get(key)
        if value is None:
            context = self.build.context_of(record.source, record.surviving, self.topology)
            targets = target_class_counts(shape)
            budget_bytes = self.budget.total_bytes
            num_layers = self.budget.num_layers

            def shard_bytes(owner_class):
                start, end, tp = owner_class
                return budget_bytes * (end - start) / num_layers / tp

            value = bytes_lb_bound(
                source_class_counts(context.source_owner, record.surviving),
                targets,
                shard_bytes,
            )
            self._bytes_lb_memo[key] = value
            self.stats["bytes_lb_calls"] += 1
        return value

    def strongest_absent(self, record: RecordBuild):
        """The strongest shape absent from ``record``: ``(shape, bound)`` or ``None``.

        Walks the quotient stream from the record's cursor; the memoized shape
        keys make the membership test O(1) on the record's entry dict. The
        position's bound is the member's own ``utility_ub`` — the same
        tier-A value the eager scan compared, in the same order. An absent
        candidate is skipped when a bound certifies it STRICTLY below the
        current best: the tier-A bound first (when it fires, the
        bound-descending stream certifies every deeper absent too — and the
        generation frontier's water-filling top certifies every UNGENERATED
        member, so the walk never generates below best: terminal), and only
        for candidates tier A cannot certify, the tier-B bound
        (``absent_bound_ub`` with the record's own ``bytes_lb``) — so the
        erl evaluation stays pops-scale, never walk-scale. A tier-B skip's
        verdict is monotone-safe (best only improves and the bound never
        changes), so the cursor advances past it for good; positions before
        the cursor are present or certified-below-at-the-time, each examined
        once per record. A record whose entries shrank (tests weakening a
        record) rewinds to 0 and replays from the top, re-judging every
        skip against the demoted best. ``None`` means certification: every
        remaining absent is certified below best (``self._last_stop_bound``
        carries the stopping bound — the terminal position's tier-A bound or
        the frontier top) or the space is exhausted.
        """

        space = self.space_of(record)
        self._last_stop_bound = None
        if len(record.entries) < record.walk_seen:
            # Entries were removed after the cursor advanced over them:
            # replay from the top (production never removes entries).
            record.walk_pos = 0
            record.stream_terminal = False
        if record.stream_terminal:
            return None  # certified terminal, or the space is fully drained
        # The stop threshold: strict SC2 (equality materializes), so the
        # record's declared best itself is the bound.
        stop_below = record.best.utility if record.best is not None else None
        for position, shape, bound in space.positions_from(record.walk_pos, stop_below=stop_below):
            self.stats["replay_steps"] += 1
            record.walk_seen = len(record.entries)
            key = self._shape_key(shape, space.total_microbatches)
            if key in record.entries or key in record.rejected:
                # Present, or dropped by the frozen table's resource verdict —
                # either way the position is handled: advance past it.
                record.walk_pos = position + 1
                continue
            if record.best is not None and bound < stop_below:
                # Tier A certifies this absent candidate below best — and
                # the stream descends by bound, so every deeper absent is
                # certified with it. Terminal: the cursor jumps past the
                # position and the flag latches it.
                self._last_stop_bound = bound
                record.walk_pos = position + 1
                record.stream_terminal = True
                return None
            tier_b = absent_bound_ub(
                shape,
                space.total_microbatches,
                self.tables,
                self._bytes_lb(record, shape),
                self.fault_model,
            )
            if record.best is not None and tier_b < stop_below:
                self.stats["skips"] += 1
                record.walk_pos = position + 1
                continue
            record.walk_pos = position
            return shape, bound
        # The stream ended: either exhausted, or the bulk tail certificate
        # (the generation frontier's top, below the walk's best) stopped it.
        if space.stream().stopped_below is not None:
            self._last_stop_bound = space.stream().stopped_below
            record.stream_terminal = True
        return None

    @staticmethod
    def _beats(candidate: CandidateEvaluation, incumbent: CandidateEvaluation) -> bool:
        # Literally the ``score_candidates`` sort key: descending utility,
        # skeleton name breaking ties.
        return (-candidate.utility, candidate.skeleton.name) < (
            -incumbent.utility,
            incumbent.skeleton.name,
        )

    def _score_pending(self, record: RecordBuild) -> None:
        """Score every not-yet-scored entry of ``record`` exactly once, updating ``best``."""

        for key, entry in record.entries.items():
            if key in record.scored:
                continue
            evaluation = CandidateEvaluation(
                entry.realized,
                *utility(entry.static, measurement=self.measurement, fault_model=self.fault_model),
            )
            record.scored[key] = evaluation
            if record.best is None or self._beats(evaluation, record.best):
                record.best = evaluation

    def certify(self, record: RecordBuild) -> CandidateEvaluation:
        """Serve the record's decision: the certified exact argmax.

        The U* family rides in first (the warm-start incumbent — every family
        member is a real space candidate, so injection only converts would-be
        pops into skips and never moves the served face), then the walk inside
        ``strongest_absent`` terminates at the first absent candidate the
        stop rule certifies below ``best`` (the bound-descending stream
        certifying every deeper absent, and the generation frontier
        certifying every ungenerated member), skipping on the way any
        candidate the tighter tier-B bound certifies below it (equality
        materializes — a tied absent candidate could win by name). The walk
        runs to completion: an incomplete search never publishes a decision.
        """

        self._inject_warm_start(record)
        self._score_pending(record)
        while True:
            absent = self.strongest_absent(record)
            if absent is None:
                break
            shape, _bound = absent
            # No bound certifies this candidate below best: materialize.
            # The shape lands in EVERY record of the space, so one step
            # amortizes across siblings.
            self.stats["pops"] += 1
            self._materialize_into_space(record.space, shape)
            # Score this record's new entries immediately so the next
            # absent check reads a fresh best (a stale best only causes
            # extra materializations, but they are pure waste).
            self._score_pending(record)
        if record.best is None:
            raise RuntimeError(
                f"record exhausted with no candidate: source={record.source!r} "
                f"delta={sorted(record.delta)}"
            )
        return record.best

    def _inject_warm_start(self, record: RecordBuild) -> None:
        """Materialize the record's U* family (the warm-start incumbent).

        Every family member is a real dims-ok candidate of the record's
        space, so this only converts would-be pops into skips: the served
        decision and the walk's stop face are provably unmoved (the
        warm-start invariance test pins this).
        """

        if record.stream_terminal:
            return
        for shape in family_shapes(record, self.allowed, self.tables, self._warm_start_cache):
            skeleton = reconfigure_skeleton(shape, record.space[2])
            key = structural_key(skeleton)
            if key in record.entries or key in record.rejected:
                continue
            if (
                self.build.materialize(
                    record,
                    skeleton,
                    topology=self.topology,
                    profile=self.profile,
                    budget=self.budget,
                )
                is None
            ):
                # Same resource-verdict latch as the certification walk: a
                # dropped warm-start member must not come back as the
                # record's strongest absent shape.
                record.rejected.add(key)


__all__ = ["Certifier", "SpaceSearch", "absent_bound_ub"]
