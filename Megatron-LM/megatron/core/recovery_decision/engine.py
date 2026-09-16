# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Online recovery decision engine and active-engine singleton.

A compiled engine's online work is a pure table read: canonicalize the
fault, run the abort checks (COVERAGE_GAP before UNSEEN), then serve the
exact-identity hit from the pre-built decision store (Rule R: the entry is
the record's certified argmax, scored exactly once at compile time). The
offline compile enumerates every runtime-reachable ``(source, delta)``
identity, so a miss means the compile failed to cover a reachable
realization — a coverage bug, surfaced as :class:`AbortRecovery`
(``DECISION_TABLE_MISS``), never silently recomputed off the compiled chain.
``covered_keys`` is the store's derived key-coverage set (one canonicalize
pass, accumulated as records are created) and powers the UNSEEN tier, so
both diagnostics read the same single store. No skeleton search happens
online.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Collection, Mapping

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout, migration_is_feasible
from megatron.core.nonuniform_parallel_recovery_policy import (
    NonuniformParallelPrototypeFaultEvent,
    RecoveryAction,
    RecoveryDecision,
)
from megatron.core.recovery_decision.context import RecoveryContext, RecoveryKey, canonicalize
from megatron.core.recovery_decision.physical_topology import PhysicalTopology
from megatron.core.recovery_decision.portfolio import CandidateEvaluation

_LOGGER = logging.getLogger(__name__)
UNSEEN_RECOVERY_CONTEXT = "UNSEEN_RECOVERY_CONTEXT"
COVERAGE_GAP = "PORTFOLIO_COVERAGE_GAP"
DECISION_TABLE_MISS = "DECISION_TABLE_MISS"

DecisionIdentity = tuple[NonuniformParallelLayout, frozenset[int]]


class AbortRecovery(RuntimeError):
    """Clean recovery abort with a stable reason and canonical context."""

    UNSEEN_RECOVERY_CONTEXT = UNSEEN_RECOVERY_CONTEXT
    COVERAGE_GAP = COVERAGE_GAP
    DECISION_TABLE_MISS = DECISION_TABLE_MISS

    def __init__(self, reason: str, context: RecoveryContext) -> None:
        self.reason = reason
        self.context = context
        super().__init__(f"{reason}: {context!r}")


@dataclass(frozen=True)
class DecisionStore:
    """The single authoritative frozen compile product.

    ``decisions`` keys every runtime-reachable exact ``(source, failed)``
    identity to its certified-argmax evaluation (Rule R: the argmax the
    chain expanded — the only content; the runtime reads nothing else).
    ``covered_keys`` is the derived key-coverage set powering the UNSEEN
    tier. The distributed broadcast carries the two fields unpacked
    (``(decisions, covered_keys)``); non-src ranks rebuild the engine from
    them directly.
    """

    decisions: Mapping[DecisionIdentity, CandidateEvaluation]
    covered_keys: frozenset[RecoveryKey]


class OnlineRecoveryEngine:
    """Serve the compiled certified argmax at one fault epoch."""

    def __init__(
        self,
        *,
        topology: PhysicalTopology,
        decisions: Mapping[DecisionIdentity, CandidateEvaluation],
        covered_keys: Collection[RecoveryKey],
    ) -> None:
        self.topology = topology
        self.decisions = decisions
        self.covered_keys = frozenset(covered_keys)

    def evaluate(
        self, source_layout: NonuniformParallelLayout, failed_ranks: Collection[int]
    ) -> CandidateEvaluation:
        """Return the certified argmax for one exact recovery identity."""

        # The single failure validation on the engine boundary lives inside
        # ``canonicalize``; everything below reads its verdict.
        kappa = canonicalize(source_layout, failed_ranks, self.topology)
        failed = frozenset(failed_ranks)
        if not migration_is_feasible(source_layout, failed):
            _LOGGER.error(
                "%s context=%r (a parameter shard has no surviving owner)", COVERAGE_GAP, kappa
            )
            raise AbortRecovery(COVERAGE_GAP, kappa)
        if kappa.recovery_key not in self.covered_keys:
            _LOGGER.error("%s context=%r", UNSEEN_RECOVERY_CONTEXT, kappa)
            raise AbortRecovery(UNSEEN_RECOVERY_CONTEXT, kappa)
        # Exact-identity replay for realizations the offline compile
        # certified (Rule R): the entry is the argmax over the record's full
        # candidate pool — exactly the hop the compiled chain expanded, so
        # the next fault lands on a compiled context. The compile enumerates
        # every reachable identity, so a miss is a compile-coverage bug:
        # abort rather than recompute off the compiled chain.
        cached = self.decisions.get((source_layout, failed))
        if cached is not None:
            return cached
        # The UNSEEN tier is key-granular (delta-independent), so a fault
        # beyond the configured coverage bounds can land here too: name both
        # possibilities — a genuine compile bug, or bounds that never
        # enumerated this chain — instead of pointing only at the compile.
        _LOGGER.error(
            "%s context=%r (compile-coverage bug, or a chain beyond "
            "--recovery-coverage-depth/--recovery-coverage-cardinality)",
            DECISION_TABLE_MISS,
            kappa,
        )
        raise AbortRecovery(DECISION_TABLE_MISS, kappa)

    def decide(
        self, source_layout: NonuniformParallelLayout, failed_ranks: Collection[int]
    ) -> RecoveryDecision:
        """Return the legal candidate maximizing fault-cycle utility."""

        winner = self.evaluate(source_layout, failed_ranks)
        skeleton = winner.skeleton
        action = RecoveryAction.RETIRE_REPLICA if skeleton.is_retire else RecoveryAction.RECONFIGURE
        return RecoveryDecision(
            action=action,
            source_layout=source_layout,
            target_layout=skeleton.layout,
            failed_ranks=frozenset(failed_ranks),
            retired_replica_ids=skeleton.retired_replica_ids,
            reason=(
                f"fault-cycle argmax J={winner.utility:.8g}, "
                f"Q_post={winner.q_post:.8g}, R={winner.recovery_seconds:.8g}s"
            ),
        )

    def validate_recovery_schedule(
        self,
        source_layout: NonuniformParallelLayout,
        scheduled_faults: Collection[NonuniformParallelPrototypeFaultEvent],
    ) -> NonuniformParallelLayout:
        """Fail fast at startup if the scheduled fault chain is not recoverable.

        Replays ``decide`` for each scheduled fault in order, advancing to the
        recovered layout. Each ``kill_ranks`` must be present in the layout
        recovered after the previous fault, and every recovery context must be
        in the compiled decision store; otherwise the misconfiguration surfaces
        here with a clear message instead of an opaque
        ``UNSEEN_RECOVERY_CONTEXT`` abort at runtime. Returns the final
        recovered layout.
        """

        layout = source_layout
        for index, event in enumerate(scheduled_faults):
            failed = frozenset(event.kill_ranks)
            unknown = failed - set(layout.active_ranks)
            if unknown:
                raise ValueError(
                    f"faults[{index}].kill_ranks are not present in the layout recovered after "
                    f"the previous fault: {sorted(unknown)}"
                )
            try:
                layout = self.decide(layout, event.kill_ranks).target_layout
            except AbortRecovery as exc:
                raise ValueError(
                    f"faults[{index}] recovery context is not covered by the compiled decision "
                    "store; increase --recovery-coverage-depth/--recovery-coverage-cardinality: "
                    f"{exc.reason}"
                ) from exc
        return layout


_ACTIVE_RECOVERY_ENGINE: OnlineRecoveryEngine | None = None


def set_active_recovery_engine(engine: OnlineRecoveryEngine | None) -> None:
    """Set or clear the process-local online recovery engine."""

    global _ACTIVE_RECOVERY_ENGINE
    _ACTIVE_RECOVERY_ENGINE = engine


def get_active_recovery_engine() -> OnlineRecoveryEngine:
    """Return the active engine or fail clearly before a recovery event."""

    if _ACTIVE_RECOVERY_ENGINE is None:
        raise RuntimeError(
            "online recovery engine is unset; compile and install the startup portfolio first"
        )
    return _ACTIVE_RECOVERY_ENGINE


def decide_recovery(
    source_layout: NonuniformParallelLayout, failed_ranks: Collection[int]
) -> RecoveryDecision:
    """Delegate recovery choice to the active online engine."""

    return get_active_recovery_engine().decide(source_layout, failed_ranks)


__all__ = [
    "AbortRecovery",
    "COVERAGE_GAP",
    "DECISION_TABLE_MISS",
    "DecisionStore",
    "OnlineRecoveryEngine",
    "UNSEEN_RECOVERY_CONTEXT",
    "decide_recovery",
    "get_active_recovery_engine",
    "set_active_recovery_engine",
]
