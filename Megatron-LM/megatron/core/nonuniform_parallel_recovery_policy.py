# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Recovery execution contracts and fault-schedule parsing.

Online action selection lives in :mod:`megatron.core.recovery_decision.engine`.
This module retains the executor contract and recovery-step microbatch allocation.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Collection, Mapping

import yaml

from megatron.core.nonuniform_parallel_layout import (
    NonuniformParallelLayout,
    ReplicaMicrobatchPlan,
    rebuild_target_replica_ids,
)

__all__ = [
    "NonuniformParallelPrototypeElasticConfig",
    "NonuniformParallelPrototypeFaultEvent",
    "RecoveryAction",
    "RecoveryDecision",
    "build_recovery_microbatch_plans",
    "load_nonuniform_parallel_prototype_elastic_config",
    "required_coverage_bounds",
]


class RecoveryAction(str, Enum):
    """Execution path selected for one observed rank failure set."""

    RETIRE_REPLICA = "retire_replica"
    RECONFIGURE = "reconfigure"


@dataclass(frozen=True)
class RecoveryDecision:
    """Deterministic recovery action and target topology for one fault event."""

    action: RecoveryAction
    source_layout: NonuniformParallelLayout
    target_layout: NonuniformParallelLayout
    failed_ranks: frozenset[int]
    retired_replica_ids: tuple[int, ...]
    reason: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "failed_ranks", frozenset(self.failed_ranks))
        if not self.failed_ranks:
            raise ValueError("recovery decision failed_ranks must not be empty")
        if self.failed_ranks & set(self.target_layout.active_ranks):
            raise ValueError("failed ranks must not appear in the recovery target layout")


@dataclass(frozen=True)
class NonuniformParallelPrototypeFaultEvent:
    """One scheduled rank failure observation.

    ``recovery_action`` is the stub engine's per-fault directive
    (``reconfigure`` default, ``retire_replica`` to drop damaged replicas); the
    online planner consumed richer tables, the stub reads only this.
    """

    iteration: int
    kill_ranks: tuple[int, ...]
    inject_fault: bool = False
    fault_type: str = "crash"
    fault_delay_seconds: float = 0.0
    post_fault_delay_seconds: float = 0.0
    recovery_action: str = "reconfigure"

    def __post_init__(self) -> None:
        if self.iteration < 0:
            raise ValueError("fault event iteration must be non-negative")
        if not self.kill_ranks:
            raise ValueError("fault event kill_ranks must not be empty")
        if len(set(self.kill_ranks)) != len(self.kill_ranks):
            raise ValueError("kill_ranks cannot contain duplicates")
        if any(rank < 0 for rank in self.kill_ranks):
            raise ValueError("kill_ranks must contain only non-negative integers")
        if self.fault_delay_seconds < 0:
            raise ValueError("fault_delay_seconds must be non-negative")
        if self.post_fault_delay_seconds < 0:
            raise ValueError("post_fault_delay_seconds must be non-negative")
        if self.recovery_action not in ("reconfigure", "retire_replica"):
            raise ValueError(
                f"fault event recovery_action must be reconfigure or retire_replica, "
                f"got {self.recovery_action!r}"
            )


@dataclass(frozen=True)
class NonuniformParallelPrototypeElasticConfig:
    """Parsed rank-failure schedule for the nonuniform parallel elastic prototype."""

    faults: tuple[NonuniformParallelPrototypeFaultEvent, ...]

    def __post_init__(self) -> None:
        if not self.faults:
            raise ValueError(
                "nonuniform parallel prototype elastic config must contain at least one fault"
            )
        iterations = tuple(event.iteration for event in self.faults)
        if tuple(sorted(iterations)) != iterations or len(set(iterations)) != len(iterations):
            raise ValueError("fault events must have unique iterations in increasing order")


def load_nonuniform_parallel_prototype_elastic_config(
    path: str | Path, *, source_layout: NonuniformParallelLayout
) -> NonuniformParallelPrototypeElasticConfig:
    """Load and validate ``--nonuniform-parallel-prototype-elastic-config``."""

    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError("nonuniform parallel prototype elastic config must be a mapping")

    faults = _load_nonuniform_parallel_fault_events(raw, source_layout=source_layout)
    return NonuniformParallelPrototypeElasticConfig(faults=faults)


def _load_nonuniform_parallel_fault_events(
    raw: Mapping[str, Any], *, source_layout: NonuniformParallelLayout
) -> tuple[NonuniformParallelPrototypeFaultEvent, ...]:
    legacy_keys = {
        "fault_schedule",
        "fault_iteration",
        "damaged_replica_id",
        "damaged_replica_ids",
        "healthy_replica_ids",
        "healthy_shrink_policy",
        "microbatch_rebalance_policy",
        "pg_timeout_seconds",
        "pending_step_timeout_seconds",
    }
    present_legacy = sorted(legacy_keys & set(raw))
    if present_legacy:
        raise ValueError(
            "nonuniform parallel elastic config no longer accepts legacy topology fields: "
            f"{present_legacy}; use faults[].iteration and faults[].kill_ranks"
        )
    allowed_root_keys = {"faults", "inject_faults"}
    unexpected_root_keys = sorted(set(raw) - allowed_root_keys)
    if unexpected_root_keys:
        raise ValueError(
            "nonuniform parallel elastic config contains unsupported root fields: "
            f"{unexpected_root_keys}; target topology is produced by the recovery decision engine"
        )
    raw_faults = raw.get("faults")
    if not isinstance(raw_faults, list) or not raw_faults:
        raise ValueError(
            "nonuniform parallel prototype elastic config faults must be a non-empty list"
        )

    del source_layout
    events: list[NonuniformParallelPrototypeFaultEvent] = []
    for idx, raw_event in enumerate(raw_faults):
        if not isinstance(raw_event, dict):
            raise ValueError(f"faults[{idx}] must be a mapping")
        event = _load_one_nonuniform_parallel_fault_event(
            raw_event, event_idx=idx, global_defaults=raw
        )
        events.append(event)
    return tuple(events)


def _load_one_nonuniform_parallel_fault_event(
    raw_event: Mapping[str, Any], *, event_idx: int, global_defaults: Mapping[str, Any]
) -> NonuniformParallelPrototypeFaultEvent:
    allowed_keys = {
        "iteration",
        "kill_ranks",
        "inject_fault",
        "fault_type",
        "fault_delay_seconds",
        "post_fault_delay_seconds",
        "recovery_action",
    }
    unexpected = sorted(set(raw_event) - allowed_keys)
    if unexpected:
        raise ValueError(f"faults[{event_idx}] contains unsupported fields: {unexpected}")

    iteration = raw_event.get("iteration")
    if not isinstance(iteration, int):
        raise ValueError(f"faults[{event_idx}].iteration must be an integer")

    kill_ranks = _as_int_tuple(raw_event.get("kill_ranks"), f"faults[{event_idx}].kill_ranks")
    if not kill_ranks:
        raise ValueError(f"faults[{event_idx}].kill_ranks must be specified")
    inject_fault = bool(raw_event.get("inject_fault", global_defaults.get("inject_faults", False)))
    return NonuniformParallelPrototypeFaultEvent(
        iteration=iteration,
        kill_ranks=kill_ranks,
        inject_fault=inject_fault,
        fault_type=str(raw_event.get("fault_type", "crash")),
        fault_delay_seconds=float(raw_event.get("fault_delay_seconds", 0.0)),
        post_fault_delay_seconds=float(raw_event.get("post_fault_delay_seconds", 0.0)),
        recovery_action=str(raw_event.get("recovery_action", "reconfigure")),
    )


def _as_int_tuple(value: Any, name: str) -> tuple[int, ...]:
    if value is None:
        raise ValueError(f"{name} must be specified")
    if isinstance(value, int):
        return (value,)
    if not isinstance(value, list) or not all(isinstance(item, int) for item in value):
        raise ValueError(f"{name} must be an integer or a list of integers")
    return tuple(value)


def build_recovery_microbatch_plans(
    decision: RecoveryDecision, micro_batch_size: int
) -> dict[int, ReplicaMicrobatchPlan]:
    """Assign the recovery-step sample window to donor (ownership-unchanged) target replicas.

    Returns an empty dict when every target replica rebuilds (no donor): after
    synchronous migration all target replicas train the unconsumed window normally.
    """

    if decision.action is not RecoveryAction.RECONFIGURE:
        raise ValueError("recovery microbatch plans are only valid for RECONFIGURE")
    if micro_batch_size <= 0:
        raise ValueError("micro_batch_size must be positive")
    source_total = decision.source_layout.total_num_microbatches
    target_total = decision.target_layout.total_num_microbatches
    if source_total != target_total:
        raise ValueError("RECONFIGURE must preserve the total number of microbatches")

    rebuild_ids = rebuild_target_replica_ids(decision.source_layout, decision.target_layout)
    donor_replicas = tuple(
        replica
        for replica in decision.target_layout.replicas
        if replica.replica_id not in rebuild_ids
    )
    if not donor_replicas:
        return {}

    base, remainder = divmod(target_total, len(donor_replicas))
    if base <= 0:
        raise ValueError("every donor replica must receive at least one recovery microbatch")
    plans: dict[int, ReplicaMicrobatchPlan] = {}
    sample_offset = 0
    for index, replica in enumerate(donor_replicas):
        local_num_microbatches = base + (1 if index < remainder else 0)
        local_num_samples = local_num_microbatches * micro_batch_size
        plans[replica.replica_id] = ReplicaMicrobatchPlan(
            local_num_microbatches=local_num_microbatches,
            local_num_samples=local_num_samples,
            global_num_samples=target_total * micro_batch_size,
            global_sample_offset=sample_offset,
        )
        sample_offset += local_num_samples

    if sum(plan.local_num_microbatches for plan in plans.values()) != target_total:
        raise RuntimeError("recovery microbatch plans do not cover the global microbatch count")
    expected_offset = 0
    for plan in plans.values():
        if plan.global_sample_offset != expected_offset:
            raise RuntimeError("recovery microbatch sample windows overlap or contain a gap")
        expected_offset += plan.local_num_samples
    if expected_offset != target_total * micro_batch_size:
        raise RuntimeError(
            "recovery microbatch sample windows do not cover the global sample window"
        )
    return plans


def required_coverage_bounds(
    faults: Collection[NonuniformParallelPrototypeFaultEvent],
) -> tuple[int, int]:
    """Return the minimum ``(depth, cardinality)`` covering a scheduled fault chain.

    The offline reachable-state BFS (``coverage.process_source_layer`` plus
    ``coverage.expand_chain``) only enumerates states within the configured
    ``depth`` (sequential fault events) and ``cardinality`` (ranks per event).
    ``depth`` must reach the layout recovered after every prior fault, so it
    equals the number of scheduled faults; ``cardinality`` must cover the
    largest single ``kill_ranks`` set. A schedule that exceeds these bounds is
    absent from the compiled domain and would abort at runtime with
    ``UNSEEN_RECOVERY_CONTEXT``, so the caller should fail fast when the
    configured bounds fall short. The fault table is read ONLY for this
    coverage validation and for fault injection — never to choose a strategy.
    """

    if not faults:
        return (1, 1)
    return (len(faults), max(len(event.kill_ranks) for event in faults))
