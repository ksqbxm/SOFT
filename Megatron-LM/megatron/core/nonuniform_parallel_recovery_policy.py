# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Recovery execution contracts and fault-schedule parsing.

Online action selection lives in :mod:`megatron.core.recovery_decision.engine`.
This module retains the executor contract and recovery-step microbatch allocation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Mapping

import yaml
from megatron.core.nonuniform_parallel_layout import (
    NonuniformParallelLayout, ReplicaMicrobatchPlan, migration_is_feasible,
    rebuild_target_replica_ids)

__all__ = [
    "NonuniformParallelPrototypeElasticConfig",
    "NonuniformParallelPrototypeFaultEvent",
    "RecoveryAction",
    "RecoveryDecision",
    "build_recovery_microbatch_plans",
    "load_nonuniform_parallel_prototype_elastic_config",
    "required_coverage_bounds",
    "unavailable_source_ranks",
    "validate_fault_schedule",
    "validate_first_fault_fits_hbm",
    "validate_launch_backend",
    "validate_vocab_padding",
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
    planner_microbatch_plans: dict[int, ReplicaMicrobatchPlan] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "failed_ranks", frozenset(self.failed_ranks))
        if not self.failed_ranks:
            raise ValueError("recovery decision failed_ranks must not be empty")
        if self.failed_ranks & set(self.target_layout.active_ranks):
            raise ValueError("failed ranks must not appear in the recovery target layout")


def unavailable_source_ranks(decision: RecoveryDecision) -> frozenset[int]:
    """Victims and voluntarily retired ranks cannot supply state."""
    return decision.failed_ranks | (set(decision.source_layout.active_ranks) - set(decision.target_layout.active_ranks))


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
    """Reconstruct a historical donor-only recovery window for offline comparisons.

    Production uses the permanent microbatch plan on every recovered replica.
    The historical strategy returned an empty dict if no donors remained.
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

    plans = decision.planner_microbatch_plans
    if plans is not None:
        if tuple(plans) != tuple(replica.replica_id for replica in donor_replicas):
            raise RuntimeError("planner recovery microbatches do not match the executor's donors")
    else:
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
        if (plan.local_num_microbatches <= 0 or plan.global_num_samples != target_total * micro_batch_size
                or plan.local_num_samples != plan.local_num_microbatches * micro_batch_size):
            raise RuntimeError("invalid recovery microbatch plan")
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


def validate_launch_backend() -> None:
    """Refuse a torchrun launch that did not export ``LAUNCH_BACKEND=torchrun``.

    Without it the hcu argument parser takes the mpirun branch and writes
    ``RANK=-1`` back into the environment, which hangs process-group init.
    Check only: the environment is never modified here.
    """

    if os.environ.get("TORCHELASTIC_RUN_ID") and os.environ.get("LAUNCH_BACKEND") != "torchrun":
        raise RuntimeError(
            "launched by torchrun (TORCHELASTIC_RUN_ID is set) but LAUNCH_BACKEND is "
            f"{os.environ.get('LAUNCH_BACKEND')!r}; export LAUNCH_BACKEND=torchrun"
        )


def validate_fault_schedule(
    faults: Iterable[NonuniformParallelPrototypeFaultEvent],
    *,
    iterations_to_skip: Iterable[int] | None,
    eval_iters: int | None,
    eval_interval: int | None,
    verified_agent_store: bool = False,
) -> None:
    """Refuse fault schedules the recovery experiment cannot run.

    - Rank 0 must survive. Other workers on the store node may only exit
      after checking that the agent owns the rendezvous independently.
    - A fault fires after ``iteration`` completed steps, so ``iteration >= 1``;
      the last completed step ``iteration`` and the recovery step
      ``iteration + 1`` must not be skipped iterations.
    - Evaluation must be off when faults are scheduled.
    """

    faults = tuple(faults)
    if not faults:
        return
    skipped = frozenset(iterations_to_skip or ())
    torchrun = bool(os.environ.get("TORCHELASTIC_RUN_ID"))
    local_world_size = int(os.environ["LOCAL_WORLD_SIZE"]) if torchrun else None
    for index, event in enumerate(faults):
        if 0 in event.kill_ranks:
            raise ValueError(f"faults[{index}].kill_ranks must not contain rank 0")
        if torchrun and not verified_agent_store:
            node0 = sorted(rank for rank in event.kill_ranks if rank // local_world_size == 0)
            if node0:
                raise ValueError(
                    f"faults[{index}].kill_ranks {node0} are on node0, which hosts the "
                    "torchrun c10d store; kill ranks on other nodes only"
                )
        if event.iteration < 1:
            raise ValueError(f"faults[{index}].iteration must be >= 1, got {event.iteration}")
        clash = sorted(skipped & {event.iteration, event.iteration + 1})
        if clash:
            raise ValueError(
                f"faults[{index}] at iteration {event.iteration}: steps {clash} are in "
                "iterations_to_skip (the last step before the fault and the recovery "
                "step must both run)"
            )
    if eval_iters and eval_interval is not None:
        raise ValueError(
            f"scheduled faults require evaluation off (eval_iters=0 or no eval_interval), "
            f"got eval_iters={eval_iters} eval_interval={eval_interval}"
        )


def validate_vocab_padding(
    layout: NonuniformParallelLayout, padded_vocab_for_tp: Callable[[int], int]
) -> None:
    """Refuse layouts whose embedding/output stages pad the vocabulary differently.

    ``padded_vocab_for_tp`` is the run's padding function at a given TP. When
    it depends on the rank's local TP, ranks of first/last stages with
    different TP widths would build different vocab sizes.
    """

    tps = sorted(
        {
            stage.tp_size
            for replica in layout.replicas
            for stage in (replica.stages[0], replica.stages[-1])
        }
    )
    padded = {tp: padded_vocab_for_tp(tp) for tp in tps}
    if len(set(padded.values())) > 1:
        raise ValueError(
            f"first/last stage TP widths pad the vocab differently: padded vocab by TP "
            f"{padded}; every rank must build the same vocab size"
        )


def validate_first_fault_fits_hbm(
    layout: NonuniformParallelLayout,
    faults: Iterable[NonuniformParallelPrototypeFaultEvent],
    *,
    stage_memory_bytes: Callable[[Any], float],
    hbm_bytes_per_gpu: float,
    ranks_per_node: int = 8,
) -> None:
    """Check the irreducible state of damaged replicas that cannot retire."""
    faults = tuple(faults)
    if not faults:
        return
    failed = frozenset(faults[0].kill_ranks)
    for replica in layout.replicas:
        survivors = [rank for rank in replica.ranks if rank not in failed]
        if not survivors or len(survivors) == len(replica.ranks):
            continue
        if (all(rank >= ranks_per_node for rank in survivors)
                and migration_is_feasible(layout, failed | set(survivors))):
            continue
        state = sum(stage_memory_bytes(stage) * stage.tp_size for stage in replica.stages)
        per_rank = state / len(survivors)
        if per_rank > hbm_bytes_per_gpu:
            raise ValueError(
                f"faults[0] leaves replica {replica.replica_id} with {len(survivors)} "
                f"survivors holding {state / 1e9:.1f} GB of parameter state, at least "
                f"{per_rank / 1e9:.1f} GB each > the {hbm_bytes_per_gpu / 1e9:.1f} GB "
                "recovery HBM budget; no recovery candidate can fit"
            )
