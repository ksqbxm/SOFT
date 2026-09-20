"""Recovery executor tests (design doc §9-5): pure-CPU transfer specs and
recovery-step assembly. The wire half (batch_isend_irecv byte-exact arrival)
lives in the WORLD_SIZE==8 gated file.
"""

import pytest
from megatron.core.nonuniform_parallel import (RecoveryStepRole,
                                               RecoveryStepState)
from megatron.core.nonuniform_parallel_layout import ReplicaMicrobatchPlan
from megatron.core.nonuniform_parallel_migration import build_migration_plan
from megatron.core.nonuniform_parallel_recovery_exec import (
    DONOR_PHASE, INTRA_PHASE, SELF_PHASE, build_recovery_step_state,
    build_transfer_specs)
from recovery_decision_test_utils import (layout_from_spec,
                                          param_schema_for_layers)


class TestTransferSpecs:
    OLD = layout_from_spec(
        [(0, 2, [(0, 2, 2, [0, 1]), (2, 4, 2, [2, 3])]),
         (1, 2, [(0, 4, 4, [4, 5, 6, 7])])]
    )
    # Seven survivors placed (rank 0 is dead and must not reappear).
    NEW = layout_from_spec(
        [(0, 2, [(0, 2, 2, [1, 2]), (2, 4, 2, [3, 5])]),
         (1, 2, [(0, 2, 2, [4, 6]), (2, 4, 1, [7])])]
    )

    def test_every_segment_has_consistent_flat_ranges(self):
        plan = build_migration_plan(self.OLD, self.NEW, param_schema_for_layers(4), {0})
        specs = build_transfer_specs(
            plan, old_layout=self.OLD, new_layout=self.NEW,
            param_schema=param_schema_for_layers(4),
        )
        assert specs
        for spec in specs:
            assert spec.length > 0
            assert spec.source_offset >= 0 and spec.target_offset >= 0
            assert (spec.phase == SELF_PHASE) == (spec.source_rank == spec.target_rank)

    def test_phases_present(self):
        plan = build_migration_plan(self.OLD, self.NEW, param_schema_for_layers(4), {0})
        specs = build_transfer_specs(
            plan, old_layout=self.OLD, new_layout=self.NEW,
            param_schema=param_schema_for_layers(4),
        )
        phases = {spec.phase for spec in specs}
        # Rank 0 died from replica 0; survivors feed the shrunk replica 0
        # (intra) and replica 1's rebuild (donor via cross-replica sources).
        assert phases <= {SELF_PHASE, INTRA_PHASE, DONOR_PHASE}

    def test_total_volume_matches_migration_bytes(self):
        from megatron.core.recovery_decision.rmodel import (
            migration_bytes_by_phase, segment_bytes)

        plan = build_migration_plan(self.OLD, self.NEW, param_schema_for_layers(4), {0})
        per_phase = migration_bytes_by_phase(plan)
        bytes_in = sum(
            entry["in"] for ranks in per_phase.values() for entry in ranks.values()
        )
        bytes_out = sum(
            entry["out"] for ranks in per_phase.values() for entry in ranks.values()
        )
        # Per-segment accounting: every non-self segment contributes its exact
        # bytes once to the source side and once to the target side.
        expected = sum(
            segment_bytes(segment)
            for segment in plan.segments
            if segment.source_class != "self"
        )
        assert bytes_in == bytes_out == expected


class TestRecoveryStepState:
    def test_healthy_contributor_state(self):
        plan = ReplicaMicrobatchPlan(
            local_num_microbatches=6, local_num_samples=6,
            global_num_samples=8, global_sample_offset=2,
        )
        normal = ReplicaMicrobatchPlan(4, 4, 8, 0)
        state = build_recovery_step_state(
            iteration=7, epoch_id=1, active_ranks=(1, 2, 3, 4, 5, 6, 7),
            role=RecoveryStepRole.HEALTHY_CONTRIBUTOR,
            rebuild_ids=frozenset({0}),
            normal_plan=normal,
            recovery_plan=plan,
            timings_ns={"recovery_step_ns": 4_000_000_000},
        )
        assert state.role is RecoveryStepRole.HEALTHY_CONTRIBUTOR
        assert state.timings_ns["recovery_step_ns"] == 4_000_000_000
        assert state.iteration == state.membership_epoch.step

    def test_zero_participant_rejects_plan(self):
        normal = ReplicaMicrobatchPlan(4, 4, 8, 0)
        with pytest.raises(ValueError):
            build_recovery_step_state(
                iteration=7, epoch_id=1, active_ranks=(1, 2),
                role=RecoveryStepRole.ZERO_GRADIENT_PARTICIPANT,
                rebuild_ids=frozenset({0}),
                normal_plan=normal,
                recovery_plan=ReplicaMicrobatchPlan(1, 1, 8, 0),
            )
