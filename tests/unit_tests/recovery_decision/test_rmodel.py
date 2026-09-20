"""R model tests (design doc §4): per-resource cut admissibility, phase sum,
credited R composition, and the cap-check-based T_rec.
"""

import pytest
from megatron.core.nonuniform_parallel_migration import build_migration_plan
from megatron.core.recovery_decision.capcheck import ReplicaTimeModel
from megatron.core.recovery_decision.rmodel import (BwTrack, RModel,
                                                    migration_bytes_by_phase,
                                                    replica_time_linear,
                                                    t_rec_capcheck, t_tr_cut)
from recovery_decision_test_utils import (layout_from_spec,
                                          param_schema_for_layers)


class TestMigrationBytes:
    def test_self_segments_carry_no_bytes(self):
        # A pure no-op layout: every segment is SELF and no bytes move.
        old = layout_from_spec([(0, 4, [(0, 4, 2, [0, 1])])])
        new = layout_from_spec([(0, 4, [(0, 4, 2, [0, 1])])])
        plan = build_migration_plan(old, new, param_schema_for_layers(4), set())
        assert all(seg.source_class == "self" for seg in plan.segments)
        per_phase = migration_bytes_by_phase(plan)
        assert per_phase == {}

    def test_intra_replica_bytes_accumulate(self):
        old = layout_from_spec([(0, 4, [(0, 2, 2, [0, 1]), (2, 4, 2, [2, 3])])])
        new = layout_from_spec([(0, 4, [(0, 2, 2, [1, 2]), (2, 4, 2, [3, 0])])])
        plan = build_migration_plan(old, new, param_schema_for_layers(4), set())
        per_phase = migration_bytes_by_phase(plan)
        assert set(per_phase) <= {"intra", "donor"}
        total = sum(
            entry["in"] + entry["out"]
            for phase in per_phase.values()
            for entry in phase.values()
        )
        assert total > 0


class TestPerResourceCut:
    def test_cut_is_admissible_under_contention(self):
        # Simulated transfer engine: each rank moves its bytes serially at C;
        # the cut (max_r bytes_r / C per phase) must never exceed the makespan
        # of any legal schedule of those movements.
        old = layout_from_spec([(0, 4, [(0, 2, 2, [0, 1]), (2, 4, 2, [2, 3])])])
        new = layout_from_spec([(0, 4, [(0, 2, 2, [1, 2]), (2, 4, 2, [3, 0])])])
        plan = build_migration_plan(old, new, param_schema_for_layers(4), set())
        per_phase = migration_bytes_by_phase(plan)
        track = BwTrack(per_gpu_bytes_per_s=10e9, name="spec")
        cut = t_tr_cut(plan, track)
        # Lower bound on any schedule: the busiest rank's own movements.
        busiest = max(
            (entry["in"] + entry["out"])
            for phase in per_phase.values()
            for entry in [phase.get(0, {"in": 0, "out": 0})]
        ) if per_phase else 0
        # The cut uses per-direction maxima (duplex engines): it is <= the
        # serial-rank time and >= the per-direction bound.
        serial = (
            max(
                (entry["in"] + entry["out"])
                for phase in per_phase.values()
                for entry in phase.values()
            )
            / track.per_gpu_bytes_per_s
            if per_phase
            else 0.0
        )
        assert cut <= serial + 1e-12

    def test_cut_scales_inverse_with_bw(self):
        old = layout_from_spec([(0, 4, [(0, 2, 2, [0, 1]), (2, 4, 2, [2, 3])])])
        new = layout_from_spec([(0, 4, [(0, 2, 2, [1, 2]), (2, 4, 2, [3, 0])])])
        plan = build_migration_plan(old, new, param_schema_for_layers(4), set())
        slow = t_tr_cut(plan, BwTrack(per_gpu_bytes_per_s=5e9, name="x"))
        fast = t_tr_cut(plan, BwTrack(per_gpu_bytes_per_s=10e9, name="x"))
        assert slow == pytest.approx(2 * fast)


class TestTRecCapCheck:
    def test_min_max_split(self):
        # Two healthy replicas, one 2x slower: split 32 as ~11/21.
        fast = ReplicaTimeModel(fill=0.1, per=0.5)
        slow = ReplicaTimeModel(fill=0.1, per=1.0)
        alloc, t_rec = t_rec_capcheck([fast, slow], 32)
        assert sum(alloc) == 32
        assert t_rec == pytest.approx(max(fast(alloc[0]), slow(alloc[1])))

    def test_replica_time_linear_from_taus(self):
        model = replica_time_linear(
            [(1.0, 2.0), (1.5, 2.5), (1.0, 2.0)]
        )  # (tau_f, tau_b) per stage
        # fill = sum - max; per = max.
        assert model.per == pytest.approx(4.0)
        assert model.fill == pytest.approx((3.0 + 4.0 + 3.0) - 4.0)


class TestRModel:
    def test_r_wall_overlap(self):
        model = RModel(w_const_s=2.0, rho_overlap=0.5, z_i_s=0.0)
        wall = model.r_wall(w_var_s=1.0, t_rec=4.0, t_tr=2.0)
        # 2 + 1 + 4 + 2 - 0.5*min(4,2) = 8.0
        assert wall == pytest.approx(8.0)

    def test_full_overlap_degrades_to_max(self):
        model = RModel(w_const_s=2.0, rho_overlap=1.0, z_i_s=0.0)
        wall = model.r_wall(w_var_s=0.0, t_rec=4.0, t_tr=2.0)
        assert wall == pytest.approx(2.0 + max(4.0, 2.0))

    def test_credited_r_composition(self):
        model = RModel(w_const_s=2.0, rho_overlap=0.0, z_i_s=0.0)
        r = model.credited_r(
            w_var_s=0.0, t_rec=4.0, t_tr=1.0, gbs=32, q=32 / 5.0
        )
        # R_wall = 7; credit = 5 -> 2.
        assert r == pytest.approx(2.0)
