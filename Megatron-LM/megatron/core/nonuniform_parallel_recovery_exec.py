"""Recovery execution harness (design doc §9-5, experiment-carried path).

Drives, from the survivor perspective, the mechanical half of a recovery that
the decision layer's ``RecoveryDecision`` describes:

- world rebuild: ``reinitialize_nonuniform_distributed_world`` (destroy +
  rebuild over a PrefixStore rendezvous; the E3 abort ordering and the
  ``global_ranks_in_group`` seeding live inside that function);
- **Part 2 parameter transfer** lives in
  ``nonuniform_parallel_recovery_transfer`` (``build_recovery_transfer_handle``
  + chunked ``launch_async_segments``); this module only compiles the plan
  into pure-CPU per-segment instructions (``build_transfer_specs``);
- recovery-step assembly: ``RecoveryStepState`` with roles from the decision
  (HEALTHY_CONTRIBUTOR runs the same-global-window plan; ZERO_GRADIENT
  participants contribute nothing), plus ``timings_ns`` backfill — the first
  writer of that reserved field.

Process groups come from the caller (the rebuilt default world carries the
point-to-point ops); no ``parallel_state`` globals are read.
"""

from dataclasses import dataclass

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
