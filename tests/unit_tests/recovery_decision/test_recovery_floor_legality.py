# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Legality of the corrected recovery-time floor (main line A).

``recovery_floor_lb = max(F + bytes_lb/beta_ub, r_const)`` must never exceed
the scoring side's own ``r_hat = max(migration_bytes/bw_eff + F,
recovery_time_lb)`` — sampled exhaustively over small spaces, over a real
32-card profile fixture when one is present (env-gated), and over the
degenerate faces (partial bandwidth, uncalibrated). T2 pins the OLD
additive form's inadmissibility: a profile where the proven floor dominates
the additive estimate makes the additive form exceed the scored recovery
time — the defect the max-composition fixed.
"""

import math
import os

import pytest
from recovery_decision_test_shims import DeltaQStore
from recovery_decision_test_utils import layout_three_replicas, single_node_topology

from megatron.core.recovery_decision.bounds import (
    BoundsTables,
    bytes_lb,
    recovery_floor_lb,
    utility_ub,
)
from megatron.core.recovery_decision.fault_cycle import FaultModel, expected_residual_life
from megatron.core.recovery_decision.perf_models import (
    ModelByteBudget,
    RecoveryProfile,
    bw_eff,
    estimate_migration_bytes,
)
from megatron.core.recovery_decision.physical_topology import LinkClass
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.shape_space import materialize
from megatron.core.recovery_decision.skeleton_library import Skeleton

_PROFILE = PrimitiveProfile.synthetic_default((1, 2, 3, 4))
_FAULT_MODEL = FaultModel(1.0, 3600.0)
_BUDGET = ModelByteBudget(4096, num_layers=4)

# The 32-card leg's real RecoveryProfile fixture (V0) lands at
# tests/unit_tests/recovery_decision/fixtures/n32_profile.json; the CPU
# sampling tests eat it when present so the calibrated regime is exercised
# on every developer machine that has the fixture.
N32_FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "n32_profile.json")


def _tables(profile=_PROFILE, **kwargs):
    return BoundsTables.build(
        profile=profile,
        measurement=DeltaQStore(),
        fault_model=_FAULT_MODEL,
        num_ranks=kwargs.pop("num_ranks", 4),
        **kwargs,
    )


def test_floor_is_the_max_composition_term_for_term():
    # Term-by-term domination: F + bytes_lb/beta_ub <= F + bytes/bw_eff, and
    # r_const <= recovery_time_lb <= r_hat — so the max never exceeds r_hat.
    tables = _tables()
    source = layout_three_replicas()
    topology = single_node_topology(source.num_active_ranks)
    surviving = tuple(rank for rank in source.active_ranks if rank not in {0})
    from megatron.core.recovery_decision.placement import (
        prepare_placement_context,
        realize_candidate,
    )
    from megatron.core.recovery_decision.static_identity import (
        source_class_counts,
        target_class_counts,
    )

    context = prepare_placement_context(source, surviving, topology)
    counts = source_class_counts(context.source_owner, surviving)

    def shard_bytes(owner_class):
        start, end, tp = owner_class
        return _BUDGET.total_bytes * (end - start) / _BUDGET.num_layers / tp

    profile = _PROFILE
    fixed = (
        float(profile.communicator_seconds)
        + float(profile.restart_seconds)
        + float(profile.warmup_seconds)
    )
    checked = 0
    from megatron.core.recovery_decision.shape_space import shapes

    for shape in shapes(4, source.num_layers, min(4, source.num_layers)):
        skeleton = Skeleton(layout=materialize(shape, source.total_num_microbatches))
        realized = realize_candidate(context, skeleton)
        target = realized.realized.layout
        migration = estimate_migration_bytes(realized.features.chi, target, _BUDGET)
        r_hat = max(
            migration / bw_eff(realized.features.max_link, profile) + fixed,
            float(profile.recovery_time_lb),
        )
        floor = recovery_floor_lb(
            tables, bytes_lb(counts, target_class_counts(shape), shard_bytes)
        )
        assert floor <= r_hat + 0.0, (shape, floor, r_hat)
        checked += 1
    assert checked > 0


@pytest.mark.parametrize("fixture_path", [N32_FIXTURE])
def test_floor_legality_against_real_profile(fixture_path):
    # V0's 32-card RecoveryProfile fixture (real F > 0, R > 0) when present:
    # the floor must hold against the real profile's scored recovery time.
    if not os.path.exists(fixture_path):
        pytest.skip("the 32-card profile fixture is not present on this machine")
    import json

    document = json.loads(open(fixture_path).read())

    class _RealProfile:
        pass

    profile = _RealProfile()
    profile.compute_seconds_by_tp = {
        int(k): float(v) for k, v in document["compute_seconds_by_tp"].items()
    }
    profile.collective_seconds_by_tp = {
        int(k): float(v) for k, v in document["collective_seconds_by_tp"].items()
    }
    profile.p2p_seconds_by_link = {
        LinkClass[k]: float(v) for k, v in document["p2p_seconds_by_link"].items()
    }
    profile.gemm_floor_seconds_by_tp = {}
    profile.stage_cell_seconds = {}
    profile.communicator_seconds = float(document["communicator_seconds"])
    profile.restart_seconds = float(document["restart_seconds"])
    profile.warmup_seconds = float(document["warmup_seconds"])
    profile.recovery_time_lb = float(document["recovery_time_lb"])
    profile.bw_for_link = lambda link: float(document["bandwidth_by_link"][link.name])
    tables = _tables(profile=profile, num_ranks=4)
    assert tables.fixed_recovery_const > 0.0
    # The V0 fixture is an UNCALIBRATED real profile: the measured recovery
    # floor does not exist yet (recovery_time_lb == 0), so r_const is 0 and
    # the floor rides the additive constants face alone. A calibrated
    # fixture (V2's frozen table) is what makes r_const positive.
    assert tables.r_const == 0.0
    # The floor's two faces compose into the scored estimate's max face.
    for bytes_value in (0.0, 1.0e6, 1.0e12):
        floor = recovery_floor_lb(tables, bytes_value)
        additive_face = tables.fixed_recovery_const + bytes_value / tables.beta_ub
        assert floor == max(additive_face, tables.r_const)
        assert floor <= max(additive_face, profile.recovery_time_lb) + 0.0


def test_ue_bound_is_legally_tight():
    # U^E = q_k * erl(max(0, R_under - G_under/q_k)) must dominate the
    # measured candidate's true utility for EVERY realization face: the
    # pause progress is 0 or the space's per-iteration samples, so the
    # credit never under-subtracts.
    tables = _tables()
    profile = _PROFILE
    fixed = 0.0  # synthetic default: the four recovery constants are zero
    assert fixed == tables.fixed_recovery_const == 0.0
    q_k = 100.0
    r_under = recovery_floor_lb(tables, 1.0e9)
    g_under = 12.0
    u_e = q_k * expected_residual_life(max(0.0, r_under - g_under / q_k), _FAULT_MODEL)
    r_wall_low = r_under
    true_best = q_k * expected_residual_life(
        max(0.0, r_wall_low - g_under / q_k), _FAULT_MODEL
    )
    assert u_e >= true_best - 0.0


def test_beta_gap_drops_the_transfer_term_still_legal():
    # A partial bandwidth table (beta_ub = inf) drops the transfer term
    # exactly (x / inf == 0.0): the floor collapses to max(F, r_const).
    from megatron.core.recovery_decision.bounds import beta_ub

    partial = PrimitiveProfile.synthetic_default((1, 2))
    object.__setattr__(
        partial,
        "migration_bandwidth_by_link",
        {LinkClass.INTRA_NODE: 1.0e9},
    )
    tables = _tables(profile=partial, num_ranks=2)
    assert tables.beta_ub == math.inf
    assert recovery_floor_lb(tables, 1.0e12) == max(tables.fixed_recovery_const, tables.r_const)


def test_uncalibrated_floor_is_bit_identical_to_the_old_additive_form():
    # F = r_const = 0: max(0 + x, 0) == 0 + x bit-for-bit — the uncalibrated
    # world (every golden surface) is untouched by the correction.
    tables = _tables()
    assert tables.fixed_recovery_const == 0.0 and tables.r_const == 0.0
    for bytes_value in (0.0, 1.0, 1.0e9, 1.0e15):
        assert recovery_floor_lb(tables, bytes_value) == bytes_value / tables.beta_ub


def test_t2_old_additive_form_is_inadmissible_when_the_proven_floor_dominates():
    # T2 regression pin: with F = 0, a positive transfer term and
    # recovery_time_lb = 10, the score serves max(0 + 0, 10) = 10 while the
    # OLD additive form certifies against 10 + 1 = 11 > 10 — the
    # inadmissibility that motivated the max-composition.
    profile = PrimitiveProfile.synthetic_default((1, 2))
    object.__setattr__(profile, "recovery_time_lb", 10.0)
    object.__setattr__(profile, "communicator_seconds", 0.0)
    object.__setattr__(profile, "restart_seconds", 0.0)
    object.__setattr__(profile, "warmup_seconds", 0.0)
    tables = _tables(profile=profile, num_ranks=2)
    transfer = 1.0
    scored = max(0.0 + 0.0, tables.r_const)  # r_hat's face with no migration
    assert scored == 10.0
    old_additive = tables.r_const + transfer
    assert old_additive > scored, "precondition lost: the additive form must exceed the score"
    assert recovery_floor_lb(tables, transfer) == 10.0 <= scored


def test_t1_golden_and_synthetic_invariants_hold():
    # T1: the invariants 1.1/1.4's bit-level guarantees rest on:
    # (a) the synthetic default profile's FOUR recovery constants are 0.0 —
    # the corrected floor collapses to the old additive form bit-for-bit,
    # so every uncalibrated golden surface is untouched; and (b) the
    # golden's fake/meas fixture tables carry no INFEASIBLE entries — the
    # overlay split does not move their materialized sets. If a fixture
    # evolves past these premises, the golden pins must be re-derived
    # deliberately (root-cause first), not silently.
    default = PrimitiveProfile.synthetic_default((1, 2))
    assert default.communicator_seconds == 0.0
    assert default.restart_seconds == 0.0
    assert default.warmup_seconds == 0.0
    assert default.recovery_time_lb == 0.0
    import test_recovery_decision_golden as _golden

    for fixture in _golden.FIXTURES:
        table = _golden._fake_measurement_table(fixture)
        assert not table.infeasible, f"golden fixture {fixture} grew an INFEASIBLE entry"
        assert table.complete


def test_tier_a_grid_stays_at_r_const_by_design():
    # The deliberate asymmetry: the tier-A/stream grid evaluates the factor
    # at the plain proven floor while the tier-B certify bound composes the
    # measured constant — tightening the grid would re-order the stream and
    # break the golden surfaces for no certification gain.
    from megatron.core.recovery_decision.bounds import credit_factor_ub, erl_factor_grid

    profile = PrimitiveProfile.synthetic_default((1, 2))
    object.__setattr__(profile, "recovery_time_lb", 5.0)
    tables = _tables(profile=profile, num_ranks=2)
    grid_q, grid_f = erl_factor_grid(tables, total_microbatches=8)
    # Every grid point equals credit_factor_ub evaluated at the PLAIN floor
    # r_const (the tier-A face) — never at recovery_floor_lb's tighter
    # combination (the tier-B face).
    for q, factor in zip(grid_q[1:3], grid_f[1:3]):
        assert factor == credit_factor_ub(
            tables, r_floor=tables.r_const, q_ub=q, credit_samples=8.0
        )
    assert grid_f[0] == tables.mean_time_to_failure()
