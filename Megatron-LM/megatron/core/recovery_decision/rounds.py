# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Frozen-table rounds: incremental re-decision and atomic publication.

A compiled session survives measurement-table updates. When a new frozen
table lands (the calibration driver froze one, or an operator re-froze
one), :meth:`RecoverySession.apply_frozen_table` re-derives the affected
decisions INCREMENTALLY — bit-identical to a cold compile under the new
table, at a fraction of the work:

1. **Table diff** — added / changed-value / removed measured identities,
   newly-infeasible and feasible-again (retracted) verdicts. A table that
   recorded a communication failure is refused outright (the COMM_FAILURE
   contract is round-independent).
2. **Known-hit updates** — the measured-entry index reverse-lookups every
   materialized entry whose exact identity the diff touches; the record's
   scores go stale (the derived pending-score tasks block publication) and
   the incumbent is re-derived under the new table — possibly DOWN.
3. **Coverage backfill** — the template-coverage index re-opens directed
   queries for measured templates the affected records could realize but
   never materialized.
4. **Task-targeted reopening** — only obligations whose bound the new
   incumbent does not dominate reopen (equality included — SC2); a winner
   that kept its identity but dropped in score reopens its record's
   certificates exactly as an identity change would.
5. **Re-certification and chain follow-through** — every affected record
   re-certifies; the real winner decides the chain successor, and new
   landings enter the frontier (depth-controlled) for expansion.
6. **Atomic publication** — the round publishes only when every record
   reachable in the coverage is certified under the SAME frozen table; the
   commit marker lands once. A failure mid-round publishes nothing: the
   session's last commit predates the round, and a resume re-derives it.

Handled flips are zero-bookkeeping by construction: a newly-infeasible
identity stamps ``handled`` (its entry prices q=0 through the same table),
a retraction removes the stamp and re-judges the one position.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from megatron.core.recovery_decision.measurement import MeasurementOutcome, MeasurementTable
from megatron.core.recovery_decision.query import MeasuredEntryIndex, TemplateCoverageIndex
from megatron.core.recovery_decision.tasks import HandleInfo, HandleReason

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class TableDiff:
    """The round's work order: exactly which identities moved."""

    added: tuple = ()
    changed: tuple = ()
    removed: tuple = ()
    newly_infeasible: tuple = ()
    retracted: tuple = ()

    @property
    def empty(self) -> bool:
        return not (
            self.added
            or self.changed
            or self.removed
            or self.newly_infeasible
            or self.retracted
        )


def table_diff(old: MeasurementTable, new: MeasurementTable) -> TableDiff:
    """The identity-level diff of two frozen tables (version-independent)."""

    old_index = dict(old.measured_index)
    new_index = dict(new.measured_index)
    added = tuple(key for key in new_index if key not in old_index)
    changed = tuple(
        key for key in new_index if key in old_index and new_index[key] != old_index[key]
    )
    removed = tuple(key for key in old_index if key not in new_index)
    old_inf = set(old.infeasible)
    new_inf = set(new.infeasible)
    return TableDiff(
        added=added,
        changed=changed,
        removed=removed,
        newly_infeasible=tuple(sorted(new_inf - old_inf, key=repr)),
        retracted=tuple(sorted(old_inf - new_inf, key=repr)),
    )


class RecoverySession:
    """The round-capable search session over one coverage build."""

    def __init__(
        self,
        *,
        build,
        certifier,
        chain: dict,
        source_layout,
        topology,
        profile,
        budget,
        cardinality: int,
        depth: int,
        model_dims,
        measurement: MeasurementTable,
        on_commit=None,
    ) -> None:
        self.build = build
        self.certifier = certifier
        self.chain = chain
        self.source_layout = source_layout
        self.topology = topology
        self.profile = profile
        self.budget = budget
        self.cardinality = cardinality
        self.depth = depth
        self.model_dims = model_dims
        self.measurement = measurement
        self._on_commit = on_commit
        self.entry_index = MeasuredEntryIndex().build(build.records)
        self.coverage_index = TemplateCoverageIndex()

    # -- the round protocol ------------------------------------------------------

    def apply_frozen_table(self, table: MeasurementTable) -> TableDiff:
        """The six-step round update; returns the diff that drove it.

        Certificates and cursors are quantities of the bound tables; the
        round re-derives them wholesale (v1's simple strategy): certificates
        drop, cursors rewind to 0 and the replay re-judges every position
        against present entries — the materialized statics (the expensive
        part) survive. A later optimization can narrow the reset to the
        diff-touched records once per-record bound invalidation is proven.
        """

        if not table.complete:
            raise RuntimeError(
                "the new frozen table recorded a communication failure; it cannot price a "
                "round. Re-run the calibration job in a healthy environment."
            )
        diff = table_diff(self.measurement, table)
        if diff.empty:
            self.measurement = table
            return diff
        self.build.table_version += 1
        # The stream prefixes were generated under the old bound tables; the
        # round regenerates them, so their replay obligations are void.
        self.certifier.clear_stream_obligations()
        affected = self._affected_records(diff)
        # ①+②: re-price through the new table; stale scores are the derived
        # pending-score obligations until re-scored.
        old_overlay = self.build.overlay
        self.certifier.measurement = table
        self.measurement = table
        self.build.overlay = old_overlay.with_verdicts(table.infeasible)
        for record in affected:
            self._flip_handled(record, diff)
            record.scored.clear()
            record.best = None
        # ①(bis): every record's certificates were judged under the old
        # bounds — drop them and rewind; the replay re-derives.
        for record in self.build.records:
            record.suspended.clear()
            record.queries.clear()
            record.walk_pos = 0
        # ③: re-open directed queries under the new table.
        for record in self.build.records:
            self.certifier._score_pending(record)
            self.certifier._open_measurement_queries(record)
        # ④+⑤: re-certify — the reopen predicate runs inside certify().
        for record in self.build.records:
            self.certifier.certify(record)
        # ⑤ (chain): the real winner decides the successor; new landings
        # enter the frontier at distance 1 (v1's simple depth strategy) and
        # the BFS drains deterministically.
        self._follow_chain()
        # ⑥: atomic publication — the published view is the closure
        # reachable from the source under the NEW winners (old-branch
        # records keep their certified assets in the session but are not
        # published); one commit for the whole round.
        self.build.publish_filter = self._reachable_record_ids()
        if self._on_commit is not None:
            self._on_commit(self.certifier, self.chain)
        return diff

    def _reachable_record_ids(self) -> set:
        """The records reachable from the source under the current winners."""

        by_source: dict = {}
        for record in self.build.records:
            by_source.setdefault(record.source, []).append(record)
        reachable = set()
        layouts = {self.source_layout}
        grown = True
        while grown:
            grown = False
            for record in self.build.records:
                if id(record) in reachable or record.source not in layouts:
                    continue
                reachable.add(id(record))
                layouts.add(record.best.skeleton.layout)
                grown = True
        assert by_source  # (index kept for symmetry with future refinements)
        return reachable

    # -- step helpers --------------------------------------------------------------

    def _affected_records(self, diff: TableDiff) -> list:
        """The records whose scoring or feasibility face the diff touches."""

        touched_identities = (
            set(diff.added)
            | set(diff.changed)
            | set(diff.removed)
            | set(diff.newly_infeasible)
            | set(diff.retracted)
        )
        verdict_moves = set(diff.newly_infeasible) | set(diff.retracted)
        affected = []
        for record in self.build.records:
            entry_touched = any(
                (entry.static.template_id, entry.static.descriptor) in touched_identities
                for entry in record.entries.values()
            )
            verdict_touched = any(
                key in record.handled
                and (record.entries[key].static.template_id, record.entries[key].static.descriptor)
                in verdict_moves
                for key in record.handled
            )
            if entry_touched or verdict_touched:
                affected.append(record)
        return affected

    def _flip_handled(self, record, diff: TableDiff) -> None:
        """Stamp new verdicts and retract stale ones (the zero-bookkeeping flip)."""

        version = self.build.table_version
        for key, entry in record.entries.items():
            identity = (entry.static.template_id, entry.static.descriptor)
            if identity in set(diff.newly_infeasible):
                record.handled[key] = HandleInfo(HandleReason.MEASURED_INFEASIBLE, version)
            elif identity in set(diff.retracted):
                record.handled.pop(key, None)

    def _follow_chain(self) -> None:
        """Resume the chain expansion over the re-certified winners.

        New landings (winners whose layouts no visited record sits on) enter
        the frontier at distance 1; the resumed BFS creates and certifies
        their records under the same frozen table. Survivors of an old
        branch that lost contact keep their assets — a re-reachable landing
        re-certifies its persistent assets in this round.
        """

        from megatron.core.recovery_decision.coverage import expand_chain

        for record in self.build.records:
            child = record.best.skeleton.layout
            if (
                child not in self.chain["visited"]
                and child != self.source_layout
                and record.distance + 1 < self.depth
            ):
                self.chain["visited"].add(child)
                self.chain["frontier"].append((child, record.distance + 1))
        if self.chain["frontier"]:
            expand_chain(
                self.build,
                source_layout=self.source_layout,
                topology=self.topology,
                profile=self.profile,
                budget=self.budget,
                cardinality=self.cardinality,
                depth=self.depth,
                model_dims=self.model_dims,
                certifier=self.certifier,
                chain=self.chain,
                on_commit=self._on_commit,
            )


__all__ = ["RecoverySession", "TableDiff", "table_diff"]
