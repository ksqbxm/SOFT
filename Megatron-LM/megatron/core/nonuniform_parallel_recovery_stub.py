# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""YAML-driven deterministic recovery decision engine (stub).

The upstream soft_v0.2 online planner (``recovery_decision/``: campaign
compiler, portfolio scoring, physical-topology certification) is not ported to
DCU. This module is its replacement: it implements the exact
``RecoveryDecision`` contract the executor consumes
(``nonuniform_parallel_recovery_policy.RecoveryDecision``) and the engine
interface the training loop expects (``decide`` /
``validate_recovery_schedule`` / process-local activation).

The stub is driven by the same fault-table YAML as the elastic scheduler
(``--nonuniform-parallel-prototype-elastic-config``): each ``faults[]`` entry
may carry ``recovery_action: retire|reconfigure`` (default ``reconfigure``).
Its real job is not a lookup table but the construction of a *legal* target
layout for the directive:

- ``retire``: drop every replica that contains a failed rank and redistribute
  its microbatches over survivors, preserving the global training batch;
- ``reconfigure``: shrink the stages of damaged replicas down to their
  surviving ranks (``tp_size = len(survivors)``), drop replicas in which any
  stage lost all ranks, and redistribute the dropped replicas' microbatches
  across the survivors so the global microbatch total is preserved.

Every decision is gated by ``migration_is_feasible`` exactly like the online
engine: a fault that leaves a parameter slice without a surviving owner raises
``AbortRecovery`` instead of producing a phantom layout.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from megatron.core.nonuniform_parallel_layout import (
    NonuniformParallelLayout,
    ReplicaPlan,
    ReplicaStage,
    migration_is_feasible,
)
from megatron.core.nonuniform_parallel_recovery_policy import (
    NonuniformParallelPrototypeFaultEvent,
    RecoveryAction,
    RecoveryDecision,
    load_nonuniform_parallel_prototype_elastic_config,
)

__all__ = [
    "AbortRecovery",
    "COVERAGE_GAP",
    "StubRecoveryEngine",
    "decide_recovery",
    "get_active_recovery_engine",
    "set_active_recovery_engine",
    "validate_stub_fault_table",
]

COVERAGE_GAP = "COVERAGE_GAP"
_NO_SURVIVING_REPLICA = "NO_SURVIVING_REPLICA"
_UNKNOWN_DIRECTIVE = "UNKNOWN_DIRECTIVE"


class AbortRecovery(RuntimeError):
    """Raised when the stub cannot produce a legal decision for a fault."""

    def __init__(self, reason: str, context: Any = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.context = context


@dataclass(frozen=True)
class _StubDirective:
    """One fault-table recovery directive."""

    action: RecoveryAction = RecoveryAction.RECONFIGURE


class StubRecoveryEngine:
    """Deterministic decision engine serving directives as legal decisions."""

    def __init__(self, directives: Mapping[frozenset[int], _StubDirective] | None = None) -> None:
        self.directives = dict(directives or {})

    def decide(
        self, source_layout: NonuniformParallelLayout, failed_ranks: Collection[int]
    ) -> RecoveryDecision:
        """Return the deterministic decision for one observed failure set."""

        if len(failed_ranks) != len(set(failed_ranks)):
            raise ValueError(
                f"stub recovery decision failed_ranks cannot contain duplicates: {sorted(failed_ranks)}"
            )
        failed = frozenset(failed_ranks)
        if not failed:
            raise ValueError("stub recovery decision failed_ranks must not be empty")
        unknown = failed - set(source_layout.active_ranks)
        if unknown:
            raise ValueError(
                f"stub recovery decision got ranks absent from the source layout: {sorted(unknown)}"
            )
        if not migration_is_feasible(source_layout, failed):
            raise AbortRecovery(
                COVERAGE_GAP,
                {"source": source_layout, "failed_ranks": sorted(failed)},
            )
        directive = self.directives.get(failed, _StubDirective())
        if directive.action is RecoveryAction.RETIRE_REPLICA:
            target, retired, reason = self._build_retire_target(source_layout, failed)
        else:
            target, retired, reason = self._build_reconfigure_target(source_layout, failed)
        return RecoveryDecision(
            action=directive.action,
            source_layout=source_layout,
            target_layout=target,
            failed_ranks=failed,
            retired_replica_ids=retired,
            reason=reason,
        )

    def validate_recovery_schedule(
        self,
        source_layout: NonuniformParallelLayout,
        scheduled_faults: Collection[NonuniformParallelPrototypeFaultEvent],
    ) -> NonuniformParallelLayout:
        """Fail fast at startup if the scheduled fault chain is not recoverable."""

        layout = source_layout
        for index, event in enumerate(scheduled_faults):
            failed = frozenset(event.kill_ranks)
            unknown = failed - set(layout.active_ranks)
            if unknown:
                raise ValueError(
                    f"faults[{index}].kill_ranks are not present in the layout recovered "
                    f"after the previous fault: {sorted(unknown)}"
                )
            try:
                layout = self.decide(layout, event.kill_ranks).target_layout
            except AbortRecovery as exc:
                raise ValueError(
                    f"faults[{index}] has no legal stub recovery decision: {exc.reason}"
                ) from exc
        return layout

    @staticmethod
    def _surviving_replica_plan(
        replica: ReplicaPlan, failed: frozenset[int]
    ) -> ReplicaPlan | None:
        """Shrink one replica onto its surviving ranks, or None if it cannot live."""

        stages: list[ReplicaStage] = []
        for stage_idx, stage in enumerate(replica.stages):
            survivors = tuple(rank for rank in stage.tp_ranks if rank not in failed)
            if not survivors:
                return None
            stages.append(
                ReplicaStage(
                    local_stage_id=stage_idx,
                    layer_start=stage.layer_start,
                    layer_end=stage.layer_end,
                    tp_size=len(survivors),
                    tp_ranks=survivors,
                    leader_rank=survivors[0],
                )
            )
        return ReplicaPlan(
            replica_id=replica.replica_id,
            stages=tuple(stages),
            num_microbatches=replica.num_microbatches,
            ranks=tuple(rank for stage in stages for rank in stage.tp_ranks),
            pipeline_leaders=tuple(stage.leader_rank for stage in stages),
        )

    @classmethod
    def _build_retire_target(
        cls, source_layout: NonuniformParallelLayout, failed: frozenset[int]
    ) -> tuple[NonuniformParallelLayout, tuple[int, ...], str]:
        damaged_ids = sorted(
            replica.replica_id for replica in source_layout.replicas if failed & set(replica.ranks)
        )
        survivors = tuple(
            replica for replica in source_layout.replicas if not (failed & set(replica.ranks))
        )
        if not survivors:
            raise AbortRecovery(
                _NO_SURVIVING_REPLICA,
                {"source": source_layout, "failed_ranks": sorted(failed)},
            )
        target = NonuniformParallelLayout(
            replicas=_redistribute_microbatches(survivors, source_layout.total_num_microbatches)
        )
        reason = (
            f"stub retire directive: dropped damaged replicas {damaged_ids} "
            f"({len(failed)} failed rank(s))"
        )
        return target, tuple(damaged_ids), reason

    @classmethod
    def _build_reconfigure_target(
        cls, source_layout: NonuniformParallelLayout, failed: frozenset[int]
    ) -> tuple[NonuniformParallelLayout, tuple[int, ...], str]:
        surviving_plans: list[ReplicaPlan] = []
        dropped_ids: list[int] = []
        for replica in source_layout.replicas:
            shrunk = cls._surviving_replica_plan(replica, failed)
            if shrunk is None:
                dropped_ids.append(replica.replica_id)
            else:
                surviving_plans.append(shrunk)
        if not surviving_plans:
            raise AbortRecovery(
                _NO_SURVIVING_REPLICA,
                {"source": source_layout, "failed_ranks": sorted(failed)},
            )

        total_microbatches = source_layout.total_num_microbatches
        surviving_total = sum(plan.num_microbatches for plan in surviving_plans)
        if surviving_total != total_microbatches:
            surviving_plans = _redistribute_microbatches(surviving_plans, total_microbatches)

        target = NonuniformParallelLayout(replicas=tuple(surviving_plans))
        reason = (
            f"stub reconfigure directive: {len(failed)} failed rank(s), "
            f"dropped fully-damaged replicas {dropped_ids or 'none'}, "
            f"global microbatch total {target.total_num_microbatches} preserved"
        )
        return target, tuple(sorted(dropped_ids)), reason


def _redistribute_microbatches(
    plans: list[ReplicaPlan], total_microbatches: int
) -> list[ReplicaPlan]:
    """Scale survivor microbatch counts so the global total is preserved exactly."""

    original_total = sum(plan.num_microbatches for plan in plans)
    if len(plans) > total_microbatches:
        raise AbortRecovery(
            _NO_SURVIVING_REPLICA,
            {"surviving_replicas": len(plans), "total_microbatches": total_microbatches},
        )
    # Largest-remainder allocation proportional to each survivor's original
    # share; deterministic in replica order.
    shares = [
        plan.num_microbatches * total_microbatches / original_total for plan in plans
    ]
    floors = [int(share) for share in shares]
    remainder = total_microbatches - sum(floors)
    order = sorted(range(len(plans)), key=lambda i: (-(shares[i] - floors[i]), i))
    for i in range(remainder):
        floors[order[i]] += 1
    if min(floors) < 1:
        raise AbortRecovery(
            _NO_SURVIVING_REPLICA,
            {"allocated_microbatches": floors, "total_microbatches": total_microbatches},
        )
    return [
        ReplicaPlan(
            replica_id=plan.replica_id,
            stages=plan.stages,
            num_microbatches=count,
            ranks=plan.ranks,
            pipeline_leaders=plan.pipeline_leaders,
        )
        for plan, count in zip(plans, floors)
    ]


_ACTIVE_STUB_RECOVERY_ENGINE: StubRecoveryEngine | None = None


def set_active_recovery_engine(engine: StubRecoveryEngine | None) -> None:
    """Set or clear the process-local stub recovery engine."""

    global _ACTIVE_STUB_RECOVERY_ENGINE
    _ACTIVE_STUB_RECOVERY_ENGINE = engine


def get_active_recovery_engine() -> StubRecoveryEngine:
    """Return the active engine or fail clearly before a recovery event."""

    if _ACTIVE_STUB_RECOVERY_ENGINE is None:
        raise RuntimeError(
            "stub recovery engine is unset; load the fault table and install it at startup first"
        )
    return _ACTIVE_STUB_RECOVERY_ENGINE


def decide_recovery(
    source_layout: NonuniformParallelLayout, failed_ranks: Collection[int]
) -> RecoveryDecision:
    """Delegate recovery choice to the active stub engine."""

    return get_active_recovery_engine().decide(source_layout, failed_ranks)


def validate_stub_fault_table(
    path: str | Path, *, source_layout: NonuniformParallelLayout
) -> StubRecoveryEngine:
    """Load a fault table, parse per-fault directives, and validate its chain.

    This is the startup entry: the returned engine carries one directive per
    scheduled fault (keyed by the fault's kill set), and
    ``validate_recovery_schedule`` has already replayed the chain against
    ``source_layout`` so misconfiguration surfaces here.
    """

    config = load_nonuniform_parallel_prototype_elastic_config(path, source_layout=source_layout)
    directives = {
        frozenset(event.kill_ranks): _StubDirective(
            action=RecoveryAction(event.recovery_action)
        )
        for event in config.faults
    }
    engine = StubRecoveryEngine(directives)
    engine.validate_recovery_schedule(source_layout, config.faults)
    return engine
