"""Recovery execution harness (design doc §9-5, experiment-carried path).

Drives, from the survivor perspective, the mechanical half of a recovery that
the decision layer's ``RecoveryDecision`` describes:

- world rebuild: ``reinitialize_nonuniform_distributed_world`` (destroy +
  rebuild over a PrefixStore rendezvous; the E3 abort ordering and the
  ``global_ranks_in_group`` seeding live inside that function);
- **Part 2 parameter transfer**: the ``MigrationPlan``'s exact per-pair
  segments executed as pure D2D ``batch_isend_irecv`` exchanges on the
  rebuilt survivor default world (phases: self copies, then INTRA_REPLICA,
  barrier, then DONOR — summed only because the phases barrier, matching the
  T_tr lower bound's phase model);
- recovery-step assembly: ``RecoveryStepState`` with roles from the decision
  (HEALTHY_CONTRIBUTOR runs the same-global-window plan; ZERO_GRADIENT
  participants contribute nothing), plus ``timings_ns`` backfill — the first
  writer of that reserved field.

Process groups come from the caller (the rebuilt default world carries the
point-to-point ops); no ``parallel_state`` globals are read.
"""

import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from megatron.core.nonuniform_parallel import (RecoveryStepRole,
                                               RecoveryStepState)
from megatron.core.nonuniform_parallel_layout import (NonuniformParallelLayout,
                                                      ReplicaMicrobatchPlan)
from megatron.core.nonuniform_parallel_migration import (MigrationPlan,
                                                         build_ownership_index)

SELF_PHASE = "self"
INTRA_PHASE = "intra_replica"
DONOR_PHASE = "donor"


@dataclass(frozen=True)
class SegmentTransferSpec:
    """One pure-CPU transfer instruction (testable without dist)."""

    semantic_key: tuple  # ParameterSemanticId as a hashable tuple
    phase: str
    source_rank: int
    target_rank: int
    source_offset: int
    length: int
    target_offset: int

    @property
    def is_local(self) -> bool:
        return self.source_rank == self.target_rank


@dataclass(frozen=True)
class TransferPhaseStats:
    phase: str
    segments: int
    bytes_moved: int
    duration_s: float


@dataclass(frozen=True)
class RecoveryExecReport:
    transfer_phases: tuple[TransferPhaseStats, ...]
    recovery_step_s: float
    timings_ns: dict

    @property
    def transfer_seconds_total(self) -> float:
        return sum(phase.duration_s for phase in self.transfer_phases)

    @property
    def bytes_moved_total(self) -> int:
        return sum(phase.bytes_moved for phase in self.transfer_phases)


def semantic_key(semantic_id) -> tuple:
    return (semantic_id.component, semantic_id.layer_id, semantic_id.parameter_path)


def build_transfer_specs(
    plan: MigrationPlan,
    *,
    old_layout: NonuniformParallelLayout,
    new_layout: NonuniformParallelLayout,
    param_schema,
) -> tuple[SegmentTransferSpec, ...]:
    """Pure-CPU: the MigrationPlan as per-segment flat-range instructions."""
    old_index = build_ownership_index(old_layout, param_schema)
    new_index = build_ownership_index(new_layout, param_schema)
    specs = []
    for segment in plan.segments:
        phase = {
            "self": SELF_PHASE,
            "intra_replica": INTRA_PHASE,
            "donor": DONOR_PHASE,
        }[segment.source_class]
        specs.append(
            SegmentTransferSpec(
                semantic_key=semantic_key(segment.semantic_id),
                phase=phase,
                source_rank=int(segment.source_rank),
                target_rank=int(segment.target_rank),
                source_offset=segment.source_local_offset(
                    old_index[(segment.semantic_id, segment.source_rank)]
                ),
                length=segment.reduced_axis_length,
                target_offset=segment.target_local_offset(
                    new_index[(segment.semantic_id, segment.target_rank)]
                ),
            )
        )
    return tuple(specs)


def _element_size(shards: dict) -> int:
    for tensor in shards.values():
        return tensor.element_size()
    return 1


def execute_parameter_transfer(
    specs: tuple[SegmentTransferSpec, ...],
    *,
    logical_rank: int,
    mapping,
    local_shards: dict,
    new_shard_shapes: dict,
    group: Any = None,
) -> tuple[dict, tuple[TransferPhaseStats, ...]]:
    """Run one rank's side of the migration; returns the new local shards.

    ``local_shards`` maps semantic keys to this rank's OLD flat shard tensors
    (only for semantics it owns under the old layout); ``new_shard_shapes``
    maps the semantics it owns under the NEW layout to their local numel.
    Exchanges ride the rebuilt survivor default world via one
    ``batch_isend_irecv`` per phase (multi-pair concurrent — the same shape
    the per-resource cut lower bound models).
    """
    outgoing = [s for s in specs if s.source_rank == logical_rank and not s.is_local]
    incoming = [s for s in specs if s.target_rank == logical_rank and not s.is_local]
    local_copies = [s for s in specs if s.is_local and s.target_rank == logical_rank]

    new_shards = {
        key: torch.zeros(numel, dtype=next(iter(local_shards.values())).dtype)
        if local_shards
        else torch.zeros(numel)
        for key, numel in new_shard_shapes.items()
    }

    stats: list[TransferPhaseStats] = []

    def run_phase(phase: str, sends: list, recvs: list) -> None:
        if not sends and not recvs and phase != SELF_PHASE:
            stats.append(TransferPhaseStats(phase, 0, 0, 0.0))
            return
        started = time.perf_counter()
        ops = []
        for spec in sends:
            buffer = local_shards[spec.semantic_key].view(-1)
            ops.append(
                dist.P2POp(
                    dist.isend,
                    buffer.narrow(0, spec.source_offset, spec.length),
                    mapping.distributed_rank(spec.target_rank),
                    group,
                )
            )
        for spec in recvs:
            buffer = new_shards[spec.semantic_key].view(-1)
            ops.append(
                dist.P2POp(
                    dist.irecv,
                    buffer.narrow(0, spec.target_offset, spec.length),
                    mapping.distributed_rank(spec.source_rank),
                    group,
                )
            )
        moved = sum(spec.length for spec in sends) * _element_size(local_shards)
        if ops:
            for work in dist.batch_isend_irecv(ops):
                work.wait()
        stats.append(
            TransferPhaseStats(
                phase=phase,
                segments=len(sends) + len(recvs),
                bytes_moved=moved,
                duration_s=time.perf_counter() - started,
            )
        )

    # SELF phase: no wire, direct local copies into the new shards.
    started = time.perf_counter()
    for spec in local_copies:
        src = local_shards[spec.semantic_key].view(-1)
        dst = new_shards[spec.semantic_key].view(-1)
        dst.narrow(0, spec.target_offset, spec.length).copy_(
            src.narrow(0, spec.source_offset, spec.length)
        )
    stats.append(
        TransferPhaseStats(
            phase=SELF_PHASE,
            segments=len(local_copies),
            bytes_moved=sum(s.length for s in local_copies) * _element_size(local_shards),
            duration_s=time.perf_counter() - started,
        )
    )

    run_phase(INTRA_PHASE, [s for s in outgoing if s.phase == INTRA_PHASE],
              [s for s in incoming if s.phase == INTRA_PHASE])
    if group is not None:
        dist.barrier(group)
    else:
        dist.barrier()
    run_phase(DONOR_PHASE, [s for s in outgoing if s.phase == DONOR_PHASE],
              [s for s in incoming if s.phase == DONOR_PHASE])
    dist.barrier(group) if group is not None else dist.barrier()
    return new_shards, tuple(stats)


def build_recovery_step_state(
    *,
    iteration: int,
    epoch_id: int,
    active_ranks,
    role: RecoveryStepRole,
    rebuild_ids: frozenset,
    normal_plan: ReplicaMicrobatchPlan,
    recovery_plan: ReplicaMicrobatchPlan | None,
    timings_ns: dict | None = None,
) -> RecoveryStepState:
    """Assemble the recovery-step state per the decision's role assignment.

    The epoch's ``step`` equals the iteration (the state's own invariant).
    """
    from megatron.core.nonuniform_parallel import MembershipEpoch

    return RecoveryStepState(
        iteration=iteration,
        membership_epoch=MembershipEpoch(
            epoch_id=epoch_id, step=iteration, active_ranks=tuple(active_ranks)
        ),
        role=role,
        rebuild_target_replica_ids=frozenset(rebuild_ids),
        normal_microbatch_plan=normal_plan,
        recovery_microbatch_plan=recovery_plan,
        timings_ns=timings_ns,
    )
