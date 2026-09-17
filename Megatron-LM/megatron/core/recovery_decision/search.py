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
  per-record r floor, ``max(F + bytes_lb/beta_ub, r_const)``) skips
  candidates tier A cannot certify, so the erl evaluation stays pops-scale,
  never walk-scale. Both bounds are admissible over every realization of a
  shape, so no skipped candidate can reach ``best.utility`` — not even tie
  it — and the ``(-utility, name)`` order among the materialized entries
  decides the argmax exactly as the exhaustive compile's full-pool order
  would. Equality materializes (strict check): a tied absent candidate
  could win by name, so it must be brought into the pool. Skip verdicts
  are monotone-safe WITHIN a round (best only improves and the bounds
  never change), so the walk advances past skipped positions for good —
  advancing by REGISTERING a suspension certificate
  (``tasks.SkipCertificate``): a tier-B skip as a candidate task, the
  terminal stop as a region task, so a later round with a lower incumbent
  re-opens exactly the tasks whose bound no longer certifies.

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
* Termination never depends on bound tightness: each step adds one shape
  to the record — as a scored entry (a resource-infeasible identity
  enters too, stamped ``handled`` and priced q=0 by the frozen table) —
  the space is finite, and a record holding every dims-ok shape of its
  space is exhaustive.

Scoring happens exactly once per entry per round, on the first certify
pass that touches it (distance-0 records are created before the ΔQ
calibration, so nothing can be scored at insertion). The running ``best``
shares the literal ``(-utility, name)`` comparison of
``portfolio.score_candidates`` — the single ordering seam — and each
scored evaluation carries the entry's REALIZED skeleton, which is what
the decision store serves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from megatron.core.recovery_decision.bounds import FP_SLACK, BoundsTables
from megatron.core.recovery_decision.bounds import bytes_lb as bytes_lb_bound
from megatron.core.recovery_decision.bounds import q_post_ub
from megatron.core.recovery_decision.coverage import CoverageBuild, RecordBuild
from megatron.core.recovery_decision.fault_cycle import FaultModel
from megatron.core.recovery_decision.measurement import MeasurementTable
from megatron.core.recovery_decision.perf_models import ModelByteBudget, RecoveryProfile
from megatron.core.recovery_decision.physical_topology import (
    PhysicalTopology,
    reachable_link_classes,
)
from megatron.core.recovery_decision.portfolio import CandidateEvaluation, structural_key, utility
from megatron.core.recovery_decision.query import TemplateCoverageIndex
from megatron.core.recovery_decision.quotient import QuotientStream
from megatron.core.recovery_decision.shape_space import allowed_tp_sizes
from megatron.core.recovery_decision.skeleton_library import reconfigure_skeleton
from megatron.core.recovery_decision.static_identity import source_class_counts, target_class_counts
from megatron.core.recovery_decision.tasks import (
    AnalyticTailTask,
    PendingScoreTask,
    SkipCertificate,
    SuspendedCandidateTask,
    SuspendedRegionTask,
)
from megatron.core.recovery_decision.warm_start import family_shapes


def absent_bound_ub(
    shape,
    total_microbatches: int,
    tables: BoundsTables,
    bytes_lb_value: float,
    fault_model: FaultModel,
) -> float:
    """Tier-B certify bound: the tier-A utility bound with the erl factor
    re-evaluated at the absent shape's per-record r floor
    (``bounds.recovery_floor_lb``: ``max(F + bytes_lb / beta_ub, r_const)``),
    CREDIT-CORRECTED.

    Admissible by construction: ``q_post_ub`` composes, ``recovery_floor_lb``
    mirrors the scoring side's own ``r_hat`` max composition term for term —
    ``F`` is the measured fixed-recovery constant the score itself adds,
    ``bytes_lb`` is a transportation lower bound on the record's own
    migration bytes, ``beta_ub`` never underestimates the effective
    bandwidth (drop-the-term when the bandwidth table is partial), and
    ``r_const`` is the proven floor — so the floor never exceeds the scored
    recovery time. The former additive form ``r_const + bytes_lb /
    beta_ub`` is NOT admissible when the proven floor dominates the scored
    estimate (it would certify against a recovery time the score never
    serves), and the erl factor is ``bounds.credit_factor_ub`` — the
    pause-progress credit ``G/q`` (one target iteration over the bound's
    own ``q_ub``) subtracted from the floor before erl is evaluated, with
    the clamped regime bounded separately. A floor-only factor could sit
    above the model's true ``[R_wall - G/q]+`` for a credit-bearing
    candidate, and the strict SC2 skip would then discard the genuine
    argmax. Under zero coverage (``F == r_const == 0`` and
    ``bytes_lb_value / inf == 0.0``) the floor is exactly ``0.0``, so the
    uncalibrated values are unchanged bit-for-bit. Module-level so the
    certify monkeypatch tests can pin it directly. ``fault_model`` rides
    the signature for the monkeypatch seam; the tables carry the Weibull
    parameters the factor reads.
    """

    from megatron.core.recovery_decision.bounds import credit_factor_ub, recovery_floor_lb

    q_ub = q_post_ub(shape, total_microbatches, tables)
    r_floor = recovery_floor_lb(tables, bytes_lb_value)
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
    _replay_obligation: tuple[int, str, float | None] | None = field(default=None, repr=False)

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
            obligation = self._replay_obligation
            if obligation is not None:
                # Restored session: the kernel's emitted prefix must replay
                # deterministically to the checkpointed length — a prefix
                # SHA mismatch is a non-determinism defect (P3 hard error).
                # The replay re-arms the checkpointed prune floor first: a
                # pruned prefix only reproduces under its own regime.
                from megatron.core.recovery_decision.persist import stream_prefix_sha

                emitted_len, expected, prune_floor = obligation
                self._stream._inner.arm_prune_floor(prune_floor)
                rows = []
                while self._stream._inner.emitted_len < emitted_len:
                    if not self._stream._inner.next_step(None):
                        break
                    rows.append(self._stream._inner.emitted_at(len(rows)))
                if self._stream._inner.emitted_len != emitted_len:
                    raise RuntimeError(
                        "recovery session stream replay ended short: checkpointed "
                        f"{emitted_len} emitted rows, replay reached "
                        f"{self._stream._inner.emitted_len}"
                    )
                if stream_prefix_sha(rows) != expected:
                    raise RuntimeError(
                        "recovery session stream replay does not match its checkpointed "
                        "prefix SHA — the kernel's deterministic generation broke"
                    )
                self._replay_obligation = None
        return self._stream

    def positions_from(self, start: int, *, stop_below: float | None = None):
        """Yield ``(position, shape, bound)`` at/after ``start``.

        ``start`` must not exceed the emitted prefix length; ``stop_below``
        (the walk's current best utility) arms the stream's bulk tail
        certificate. See ``QuotientStream.positions``.
        """

        yield from self.stream().positions(start, stop_below=stop_below)


def _counts_key(counts) -> tuple:
    """The hashable face of one ownership-count multiset (sorted item tuples)."""

    return tuple(sorted(counts.items()))


class Certifier:
    """Materialize each record until its argmax is certified (SC2, strict).

    Certification is DERIVED over the record's open proof tasks
    (``tasks.py``): ``L_r > max_{t in O_r} U_t``, strictly. The registry
    holds one :class:`tasks.AnalyticTailTask` per space, the suspension
    certificates the walk registers (candidate tasks for tier-B skips,
    region tasks for the terminal stop), the derived pending-score tasks,
    and — from phase 2 — the record's measurement queries. The old
    ``stream_terminal``/``rejected`` dead sets are gone: skipping is
    registration, dropping is a versioned ``handled`` stamp, and a round
    with a lower incumbent re-opens exactly the tasks whose bound no
    longer certifies.
    """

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
            "suspended": 0,
            "open_tasks": 0,
        }
        # ④ layered cache keys: the byte floor is keyed by the CLASS face
        # (surviving-source ownership counts, target ownership counts, byte
        # model) — two records whose surviving sets own identical class
        # multisets share every entry, instead of the old per-(source,
        # delta, shape) dict that never hit across records. The other
        # layers already live where they belong: placement contexts keyed
        # by (physical resources, topology) in ``CoverageBuild._contexts``,
        # statics keyed by (structural identity, placement fingerprint) in
        # ``_StaticsMemo`` (descriptor DERIVED from the placement, never
        # keyed), the recovery-time floor keyed by (bandwidth, constants,
        # fault-model version) inside the profile tables, and the progress
        # credit keyed by the source-target relation through
        # ``static_eval``.
        self._bytes_lb_memo: dict = {}
        self._coverage_index = TemplateCoverageIndex()
        self._warm_start_cache: dict = {}  # space -> RateTables for the U* family

    @property
    def table_version(self) -> int:
        """The frozen-table generation this certifier's verdicts stamp under."""

        return self.build.table_version

    def stream_checkpoints(self) -> dict:
        """Per-space emitted-prefix checkpoints ``(emitted_len, sha256)`` for the session."""

        from megatron.core.recovery_decision.persist import stream_prefix_sha

        checkpoints = {}
        for space_key, space in self.spaces.items():
            inner = space.stream()._inner
            rows = [inner.emitted_at(position) for position in range(inner.emitted_len)]
            checkpoints[space_key] = {
                "emitted_len": inner.emitted_len,
                "sha256": stream_prefix_sha(rows),
                # The prune regime the prefix was generated under: the
                # replay re-arms it so a pruned prefix reproduces itself
                # (an unarmed replay would regenerate the pruned members
                # and fail its own SHA check).
                "prune_floor": inner.prune_floor,
            }
        return checkpoints

    def attach_stream_checkpoints(self, checkpoints: dict) -> None:
        """Arm the P3 replay verification for every restored space checkpoint.

        The obligation fires on the space's first stream use: the kernel
        replays deterministically to the checkpointed emitted length and the
        prefix SHA must match, or the compile refuses.
        """

        for space_key, checkpoint in checkpoints.items():
            space = self.space_of_with_key(space_key)
            space._replay_obligation = (
                checkpoint["emitted_len"],
                checkpoint["sha256"],
                checkpoint.get("prune_floor"),
            )

    def clear_stream_obligations(self) -> None:
        """Drop every pending stream replay obligation (a table round invalidates them).

        The emitted prefix is a function of the bound tables; a round whose
        tables shift the stream's bounds regenerates the prefixes, so the
        checkpointed ones verify against nothing. Crash recovery within one
        frozen table keeps the obligations armed (the P3 check).
        """

        for space in self.spaces.values():
            space._replay_obligation = None

    def space_of_with_key(self, space_key: tuple[int, int, int]) -> SpaceSearch:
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

    def space_of(self, record: RecordBuild) -> SpaceSearch:
        return self.space_of_with_key(record.space)

    # -- the task registry --------------------------------------------------------

    def _tasks(self, record: RecordBuild):
        """Every proof task of ``record``'s open registry (derived, in fixed order).

        The suspended certificates and the query registry are stored state;
        the tail task and the pending-score tasks are derived on demand from
        the stream state and the (entries minus scored) diff.
        """

        for certificate in record.suspended:
            if certificate.kind == "candidate":
                yield SuspendedCandidateTask(record, certificate)
            else:
                yield SuspendedRegionTask(record, certificate)
        yield AnalyticTailTask(record, self.space_of(record))
        yield from record.queries
        for key in record.entries:
            if key not in record.scored:
                yield PendingScoreTask(record, key)

    def open_tasks(self, record: RecordBuild) -> list:
        """The OPEN obligations: tasks whose bound the incumbent does not dominate."""

        incumbent = record.best.utility if record.best is not None else None
        return [task for task in self._tasks(record) if task.is_open(incumbent)]

    def open_task_bound(self, record: RecordBuild) -> float:
        """``max U_t`` over the open registry — the certification gap's ceiling.

        ``-inf`` when every obligation is discharged (the record is
        certified over whatever remains), ``+inf`` while any entry waits
        for its score or any query waits for its measurement.
        """

        incumbent = record.best.utility if record.best is not None else None
        bound = -float("inf")
        for task in self._tasks(record):
            if task.is_open(incumbent):
                bound = max(bound, task.bound())
        return bound

    def _ensure_prune_regime(self, record: RecordBuild, space: SpaceSearch) -> None:
        """Keep the capacity prune's floor valid under threshold regression.

        The prune certifies its members strictly below the FLOOR — the
        loosest threshold the stream has ever armed with — so any walk at
        or above the floor sees a faithful space. A threshold that drops
        BELOW the floor (a demoted incumbent, a later record with a weaker
        best) voids that certification for the band in between, and the
        frontier cannot regenerate pruned states: rebuild the stream from
        scratch and rewind every record of the space so the walks re-judge
        from the top under the new regime (rare — round boundaries).
        """

        threshold = record.best.utility if record.best is not None else None
        floor = None
        if space._stream is not None:
            floor = space._stream._inner.prune_floor
        # A walk is faithful on this stream iff every pruned member sits
        # strictly below its threshold: an armed walk needs threshold >=
        # floor; an unarmed walk (no incumbent yet) needs the FULL space,
        # so any prune history at all forces the rebuild (disarming does
        # not regrow the frontier).
        if floor is None or (threshold is not None and threshold >= floor):
            return
        space._stream = None
        space._replay_obligation = None
        for other in self.build.by_space.get(record.space, []):
            other.walk_pos = 0
            other.walk_seen = 0
            other.suspended.clear()

    def is_walk_terminal(self, record: RecordBuild) -> bool:
        """Whether the record's WALK is finished: a region certificate still valid.

        The walk-level stop face (the old terminal latch): a tier-A or
        bulk-tail region certificate whose bound sits strictly below the
        incumbent certifies every absent from its position on — including
        the ungenerated tail — so the walk has nothing left to examine.
        Unscored entries do not reopen the walk (they cannot flip the
        incumbent by strict dominance); they do block PUBLICATION, which
        :meth:`is_certified` derives.
        """

        if record.best is None:
            return False
        return any(
            certificate.kind == "region" and certificate.bound < record.best.utility
            for certificate in record.suspended
        )

    def is_certified(self, record: RecordBuild) -> bool:
        """The derived publish-level certification: ``L_r > max U_t``, strict.

        Every open obligation must be discharged — scored entries, resolved
        queries, and suspension certificates (including the analytic tail)
        strictly below the incumbent. This is the condition a round's
        publication gate reads; the walk itself runs on
        :meth:`is_walk_terminal`.
        """

        if record.best is None:
            return False
        return record.best.utility > self.open_task_bound(record)

    def _reopen_obligations(self, record: RecordBuild) -> None:
        """Re-open every task whose bound the (possibly lowered) incumbent admits.

        A round that re-scores entries can move ``best`` DOWN; a task whose
        ``U_t >= L_r`` (equality included — SC2) no longer certifies and its
        position must be re-judged: the certificate is released and the walk
        cursor rewinds to the deepest such position so the replay re-walks
        it. Within one round the incumbent only rises, so this is a no-op
        until a round update lands.
        """

        incumbent = record.best.utility if record.best is not None else None
        if incumbent is None:
            return
        resume = None
        for task in list(self._tasks(record)):
            if not task.is_open(incumbent):
                continue
            if not isinstance(
                task, (SuspendedCandidateTask, SuspendedRegionTask, AnalyticTailTask)
            ):
                continue  # pending-score/query tasks discharge by scoring/measuring
            position = task.expand()
            task.release()
            if position is not None:
                resume = position if resume is None else min(resume, position)
        if resume is not None:
            record.walk_pos = min(record.walk_pos, resume)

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
        unblocks them all. Records with no open resolution task are
        skipped: their certified argmax strictly dominates every absent
        bound (derived certification makes every later insert unable to
        flip it), so materializing into them is pure waste — the terminal
        bulk tail makes this the common case at scale.
        """

        skeleton = reconfigure_skeleton(shape, space_key[2])
        key = self._shape_key(shape, space_key[2])
        for record in self.build.by_space[space_key]:
            if self.is_walk_terminal(record):
                continue
            if key not in record.entries:
                self.build.materialize(
                    record,
                    skeleton,
                    topology=self.topology,
                    profile=self.profile,
                    budget=self.budget,
                )

    # -- certification ------------------------------------------------------------

    def _bytes_lb(self, record: RecordBuild, shape) -> float:
        """The record's own transportation byte floor for ``shape`` (class-level memo).

        Exact per record by construction — the record's surviving set fixes
        the source ownership classes — so the tier-B bound built on it is
        admissible even for records that join a space late. The shard bytes
        are priced per target class, exactly what ``estimate_migration_bytes``
        charges per mismatched slot. The memo key is the CLASS face —
        (surviving-source ownership counts, target ownership counts, byte
        model) — so records whose surviving ownership multisets agree share
        one computed floor (④'s layered keys); the counts are hashed as
        sorted item tuples, and the value is the same float the old
        identity-keyed memo produced bit-for-bit.
        """

        context = self.build.context_of(record.source, record.surviving, self.topology)
        source_counts = _counts_key(source_class_counts(context.source_owner, record.surviving))
        target_counts = _counts_key(target_class_counts(shape))
        byte_model = (self.budget.total_bytes, self.budget.num_layers)
        key = (source_counts, target_counts, byte_model)
        value = self._bytes_lb_memo.get(key)
        if value is None:
            budget_bytes, num_layers = byte_model

            def shard_bytes(owner_class):
                start, end, tp = owner_class
                return budget_bytes * (end - start) / num_layers / tp

            value = bytes_lb_bound(
                dict(source_counts),
                dict(target_counts),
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
        erl evaluation stays pops-scale, never walk-scale. A skip REGISTERS
        its suspension certificate (``tasks.SkipCertificate``) instead of
        forgetting the position: monotone-safe within the round (best only
        improves, bounds never change), and the certificate's bound is what
        a later round compares the lowered incumbent against. Positions
        before the cursor are present or certified-below-at-the-time, each
        examined once per record. A record whose entries shrank (tests
        weakening a record) rewinds to 0, drops its certificates and
        replays from the top, re-judging every skip against the demoted
        best. ``None`` means certification: every remaining absent is
        certified below best (a region certificate carries the stopping
        bound — the terminal position's tier-A bound or the frontier top)
        or the space is exhausted (nothing ungenerated exists).
        """

        space = self.space_of(record)
        if len(record.entries) < record.walk_seen:
            # Entries were removed after the cursor advanced over them:
            # replay from the top (production never removes entries).
            record.walk_pos = 0
            record.suspended.clear()
        self._ensure_prune_regime(record, space)
        if self.is_walk_terminal(record):
            return None  # a region certificate still covers every absent
        # The stop threshold: strict SC2 (equality materializes), so the
        # record's declared best itself is the bound.
        stop_below = record.best.utility if record.best is not None else None
        for position, shape, bound in space.positions_from(record.walk_pos, stop_below=stop_below):
            self.stats["replay_steps"] += 1
            record.walk_seen = len(record.entries)
            key = self._shape_key(shape, space.total_microbatches)
            if key in record.entries:
                # Present — including resource-infeasible identities (they
                # are entries priced q=0 by the frozen table): the position
                # is handled; advance past it.
                record.walk_pos = position + 1
                continue
            if record.best is not None and bound < stop_below:
                # Tier A certifies this absent candidate below best — and
                # the stream descends by bound, so every deeper absent is
                # certified with it. Terminal: register the region
                # certificate (it covers [position, inf) plus the
                # ungenerated tail) and stop.
                self._register(record, SkipCertificate.region(position, bound, self.table_version))
                record.walk_pos = position + 1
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
                self._register(
                    record,
                    SkipCertificate.candidate(key, position, tier_b, self.table_version),
                )
                record.walk_pos = position + 1
                continue
            record.walk_pos = position
            return shape, bound
        # The stream ended: either exhausted, or the bulk tail certificate
        # (the generation frontier's top, below the walk's best) stopped it —
        # both close the walk with a region certificate (exhausted: the
        # tail task's bound collapses to -inf; the certificate is vacuous).
        if space.stream().stopped_below is not None:
            self._register(
                record,
                SkipCertificate.region(
                    record.walk_pos, space.stream().stopped_below, self.table_version
                ),
            )
        return None

    def _register(self, record: RecordBuild, certificate: SkipCertificate) -> None:
        """Register one suspension certificate in the record's open registry."""

        record.suspended.append(certificate)
        self.stats["suspended"] += 1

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
        materializes — a tied absent candidate could win by name). Open
        measurement queries whose U^E the incumbent does not dominate are
        expanded (directed materialization + exact pricing, or branch
        closure) before certification derives. The walk runs to completion:
        an incomplete search never publishes a decision.
        """

        self._inject_warm_start(record)
        self._score_pending(record)
        self._open_measurement_queries(record)
        while True:
            # A lowered incumbent (a round update) re-opens the obligations
            # it no longer dominates before the walk decides anything; the
            # predicate is a no-op while the incumbent only rises.
            self._reopen_obligations(record)
            if self._expand_one_query(record):
                # The query resolved: a measured hit landed (raising the
                # incumbent) or its branch closed. Re-derive.
                self._score_pending(record)
                continue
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
        self.stats["open_tasks"] = self._total_open_tasks()
        return record.best

    def _total_open_tasks(self) -> int:
        """Open obligations across every record of the build (the registry's size)."""

        return sum(len(self.open_tasks(record)) for record in self.build.records)

    # -- directed measurement queries (phase 2) ---------------------------------

    def _query_bound(self, record: RecordBuild, template_id, q_k: float) -> float:
        """The U^E admissibility bound of one measured template on one record.

        ``U^E = q_k * erl(max(0, R_under - G_under / q_k))`` with the 1.1
        recovery-floor combination as ``R_under`` (``recovery_floor_lb`` on
        the record's own ``bytes_lb`` for the inverted shape) and ``G_under``
        the space's per-iteration samples — every realization's pause
        progress is 0 or exactly that many samples, so the credit never
        under-subtracts. With the true frozen ``q_k`` priced directly there
        is no monotonicity seam: the bound dominates the measured
        candidate's utility exactly (the U^E premise). The looser initial
        face ``q_k * MTTF`` is the same expression at ``R_under =
        G_under = 0``.
        """

        from megatron.core.recovery_decision.bounds import recovery_floor_lb
        from megatron.core.recovery_decision.fault_cycle import expected_residual_life
        from megatron.core.recovery_decision.shape_rank import shape_of_template

        shape, _microbatches = shape_of_template(template_id)
        r_under = recovery_floor_lb(self.tables, self._bytes_lb(record, shape))
        g_under = float(record.space[2] * self.tables.micro_batch_size)
        erl = expected_residual_life(max(0.0, r_under - g_under / q_k), self.tables.fault_model())
        return q_k * erl

    def _open_measurement_queries(self, record: RecordBuild) -> None:
        """Open one query task per measured template the record could realize.

        A template with measured identities, compatible with the record's
        space (the conservative-superset index), and not yet materialized in
        the record opens a :class:`tasks.MeasurementQueryTask` bound at the
        tightened U^E (the table's best measured throughput for the
        template). Uncalibrated tables open nothing — the loop never runs.
        """

        if not self.measurement.measured_index:
            return
        best_by_template: dict = {}
        for (template_id, _descriptor), value in self.measurement.measured_index.items():
            best = best_by_template.get(template_id)
            if best is None or value > best:
                best_by_template[template_id] = value
        for template_id, q_k in best_by_template.items():
            if not self._coverage_index.covers(record.space, template_id):
                continue
            if any(key[0] == template_id for key in record.entries):
                continue
            target = (record.space, template_id)
            if any(existing.target == target for existing in record.queries):
                continue
            from megatron.core.recovery_decision.tasks import MeasurementQueryTask

            record.queries.append(
                MeasurementQueryTask(record, target, self._query_bound(record, template_id, q_k))
            )
            self.stats["queries_opened"] = self.stats.get("queries_opened", 0) + 1

    def _expand_one_query(self, record: RecordBuild) -> bool:
        """Expand one open measurement query; ``True`` when the loop must re-derive.

        Only a query the incumbent does NOT dominate expands: its candidate
        may carry a measured throughput above the analytical model, so the
        possibility is discharged by directed materialization (a hit prices
        exactly and may raise the incumbent; a miss closes the support
        branch — the candidate's analytical utility could not have beaten
        the incumbent or the walk would have materialized it).
        """

        from megatron.core.recovery_decision.query import materialize_template

        incumbent = record.best.utility if record.best is not None else None
        for task in record.queries:
            if task.is_open(incumbent):
                materialize_template(self, record, task.target[1], measurement=self.measurement)
                record.queries.remove(task)
                return True
        return False

    def _inject_warm_start(self, record: RecordBuild) -> None:
        """Materialize the record's U* family (the warm-start incumbent).

        Every family member is a real dims-ok candidate of the record's
        space, so this only converts would-be pops into skips: the served
        decision and the walk's stop face are provably unmoved (the
        warm-start invariance test pins this).
        """

        if self.is_walk_terminal(record):
            return
        for shape in family_shapes(record, self.allowed, self.tables, self._warm_start_cache):
            skeleton = reconfigure_skeleton(shape, record.space[2])
            key = structural_key(skeleton)
            if key not in record.entries:
                self.build.materialize(
                    record,
                    skeleton,
                    topology=self.topology,
                    profile=self.profile,
                    budget=self.budget,
                )


__all__ = ["Certifier", "SpaceSearch", "absent_bound_ub"]
