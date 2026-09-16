# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from types import SimpleNamespace

import pytest

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout, rank_ownership_index
from megatron.core.recovery_decision.fault_cycle import FaultModel, fault_cycle_gain
from recovery_decision_test_shims import DeltaQStore, FullLayoutSample
from megatron.core.recovery_decision.perf_models import (
    ModelByteBudget,
    bw_eff,
    estimate_migration_bytes,
    placement_descriptor,
    q_low_fidelity,
    r_hat,
    resolve_stage_compute,
    stage_link_overheads,
    timing_for_tp,
)
from megatron.core.recovery_decision.physical_topology import LinkClass, PhysicalTopology
from megatron.core.recovery_decision.placement import prepare_placement_context, realize_candidate
from megatron.core.recovery_decision.portfolio import static_eval, utility
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.skeleton_library import (
    Skeleton,
    enumerate_skeletons,
    retire_skeleton,
)
from megatron.core.recovery_decision.static_identity import mismatch_chi, physical_features
from recovery_decision_test_utils import (
    layout_three_replicas,
    single_node_topology,
)


def _chi(source, target):
    return mismatch_chi(rank_ownership_index(source), target)


def test_estimate_migration_bytes_zero_when_layout_unchanged():
    layout = layout_three_replicas()
    assert (
        estimate_migration_bytes(_chi(layout, layout), layout, ModelByteBudget(1000, num_layers=2))
        == 0
    )


def test_estimate_migration_bytes_accounts_for_layer_delta():
    source = layout_three_replicas()
    target = enumerate_skeletons(source, [0])[0].layout
    assert (
        estimate_migration_bytes(_chi(source, target), target, ModelByteBudget(1000, num_layers=2))
        > 0
    )


def test_q_low_fidelity_uses_primitive_terms():
    skeleton = enumerate_skeletons(layout_three_replicas(), [0])[0]
    profile = PrimitiveProfile(
        compute_seconds_by_tp={1: 2.0, 2: 1.0}, collective_seconds_by_tp={1: 0.5, 2: 0.5}
    )
    stage_count = sum(len(replica.stages) for replica in skeleton.layout.replicas)
    intra = (LinkClass.INTRA_NODE,) * stage_count
    low_penalty = q_low_fidelity(
        skeleton, (1.0,) * stage_count, (0.0,) * stage_count, intra, profile
    )
    high_penalty = q_low_fidelity(
        skeleton, (2.0,) * stage_count, (0.0,) * stage_count, intra, profile
    )
    assert low_penalty > high_penalty


def test_r_hat_formula_matches_spec():
    # An unchanged layout migrates zero bytes, so r_hat collapses to the
    # additive spec terms on the CROSS_NODE bandwidth exactly.
    profile = PrimitiveProfile(
        migration_bandwidth_by_link={link: 100.0 for link in LinkClass},
        communicator_seconds=1.0,
        restart_seconds=2.0,
        warmup_seconds=3.0,
    )
    layout = layout_three_replicas()
    budget = ModelByteBudget(1024, num_layers=2)
    assert r_hat(_chi(layout, layout), layout, budget, profile, link=LinkClass.CROSS_NODE) == 6.0


def test_bw_eff_selects_per_link_class():
    profile = PrimitiveProfile(
        migration_bandwidth_by_link={
            LinkClass.INTRA_NODE: 3.0,
            LinkClass.CROSS_NODE: 2.0,
            LinkClass.CROSS_RACK: 1.0,
        }
    )
    assert bw_eff(LinkClass.CROSS_RACK, profile) == 1.0


def test_model_byte_budget_from_args_is_positive():
    budget = ModelByteBudget.from_args(
        SimpleNamespace(
            num_layers=2,
            hidden_size=8,
            ffn_hidden_size=16,
            padded_vocab_size=16,
            untie_embeddings_and_output_weights=True,
        )
    )
    assert budget.total_bytes > budget.model_bytes > 0


def _static(budget_num_layers=2):
    source = layout_three_replicas()
    topology = single_node_topology(6)
    candidate = enumerate_skeletons(source, [0])[0]
    surviving = tuple(rank for rank in source.active_ranks if rank != 0)
    context = prepare_placement_context(source, surviving, topology)
    realized_placement = realize_candidate(context, candidate)
    return static_eval(
        realized_placement,
        profile=PrimitiveProfile.synthetic_default((1, 2)),
        budget=ModelByteBudget(1024, num_layers=budget_num_layers),
    )


def test_utility_with_empty_store_returns_q_low_untouched():
    static = _static()
    fault_model = FaultModel(1.0, 3600.0)
    gain, q_post, recovery = utility(static, measurement=DeltaQStore(), fault_model=fault_model)
    assert q_post == static.q_low
    # Zero pause progress credits nothing: the equivalent interruption is the
    # wall estimate, value-identical (the [x]+ clamp rebinds the float).
    assert recovery == static.recovery_seconds
    assert gain == fault_cycle_gain(q_post, recovery, fault_model)


def test_utility_injects_exact_match_measured_value():
    static = _static()
    fault_model = FaultModel(1.0, 3600.0)
    sample = FullLayoutSample(
        template_id=static.template_id,
        placement=static.descriptor,
        measured_throughput=8.0,
        low_fidelity_throughput=static.q_low,
    )
    gain, q_post, _ = utility(static, measurement=DeltaQStore((sample,)), fault_model=fault_model)
    # The hit serves the MEASURED value exactly — recomposing it from the
    # caller's analytical estimate and a stored difference would let the
    # served "measurement" drift with every run's re-profiled primitives.
    assert q_post == 8.0
    assert gain == fault_cycle_gain(q_post, static.recovery_seconds, fault_model)


def _two_node_topology():
    return PhysicalTopology(
        2,
        3,
        {rank: rank // 3 for rank in range(6)},
        {rank: rank % 3 for rank in range(6)},
        {0: 0, 1: 0},
    )


def _stage_count(layout):
    return sum(len(replica.stages) for replica in layout.replicas)


def test_stage_link_overheads_neutral_on_single_node():
    layout = layout_three_replicas()
    profile = PrimitiveProfile.synthetic_default((1, 2))
    psi, pi = stage_link_overheads(
        layout, physical_features(layout, single_node_topology(6)), profile
    )
    assert psi == (1.0,) * _stage_count(layout)
    assert pi == (0.0,) * _stage_count(layout)


def test_stage_link_overheads_guards_non_positive_collective():
    # tp=1 stages resolve collective 0.0 with synthetic profiles; even a
    # nonzero INTRA p2p latency cannot inflate a zero-cost collective.
    layout = NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": replica_id,
                    "num_microbatches": 2,
                    "stages": [{"layers": [0, 2], "tp_size": 1, "ranks": [replica_id]}],
                }
                for replica_id in range(2)
            ],
        }
    )
    profile = PrimitiveProfile(
        collective_seconds_by_tp={1: 0.0}, p2p_seconds_by_link={LinkClass.INTRA_NODE: 0.5}
    )
    psi, pi = stage_link_overheads(
        layout, physical_features(layout, single_node_topology(2)), profile
    )
    assert psi == (1.0, 1.0)
    assert pi == (0.0, 0.0)


def test_stage_link_overheads_scales_with_p2p_ratio():
    # Replica of three stages: a CROSS_NODE-straddling TP2 head, then two TP1
    # stages whose leader hop crosses nodes once.
    layout = NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": 0,
                    "num_microbatches": 2,
                    "stages": [
                        {"layers": [0, 2], "tp_size": 2, "ranks": [0, 3]},
                        {"layers": [2, 4], "tp_size": 1, "ranks": [1]},
                        {"layers": [4, 6], "tp_size": 1, "ranks": [4]},
                    ],
                }
            ],
        }
    )
    profile = PrimitiveProfile(
        collective_seconds_by_tp={2: 0.25}, p2p_seconds_by_link={LinkClass.CROSS_NODE: 0.5}
    )
    psi, pi = stage_link_overheads(layout, physical_features(layout, _two_node_topology()), profile)
    # Straddling stage: 1 + 0.5/0.25 = 3.0; TP1 stages stay INTRA (psi 1.0).
    assert psi == (3.0, 1.0, 1.0)
    # Only the (1 -> 4) leader hop crosses a node; each endpoint pays it once.
    assert pi == (0.0, 0.5, 0.5)


def test_stage_link_overheads_stage_order_is_replica_major():
    layout = NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": 0,
                    "num_microbatches": 2,
                    "stages": [{"layers": [0, 2], "tp_size": 2, "ranks": [0, 3]}],
                },
                {
                    "replica_id": 1,
                    "num_microbatches": 2,
                    "stages": [{"layers": [0, 2], "tp_size": 2, "ranks": [1, 2]}],
                },
            ],
        }
    )
    profile = PrimitiveProfile(
        collective_seconds_by_tp={2: 0.25}, p2p_seconds_by_link={LinkClass.CROSS_NODE: 0.5}
    )
    psi, pi = stage_link_overheads(layout, physical_features(layout, _two_node_topology()), profile)
    # Replica 0 straddles (ranks 0 and 3), replica 1 is node-0 intra: the
    # vector must list replica 0's stage first.
    assert psi == (3.0, 1.0)
    assert pi == (0.0, 0.0)


def test_default_p2p_latencies_rank_cross_node_above_intra():
    # Link classes a profile never measured keep ordered nominal latencies
    # (cross-rack > cross-node > intra) instead of a link-blind 0.0, so an
    # unmeasured deployment still scores a node-pure placement above a
    # straddling one in q_low. INTRA_NODE stays exactly 0.0.
    layout = NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": 0,
                    "num_microbatches": 2,
                    "stages": [
                        {"layers": [0, 2], "tp_size": 2, "ranks": [0, 3]},
                        {"layers": [2, 4], "tp_size": 1, "ranks": [1]},
                        {"layers": [4, 6], "tp_size": 1, "ranks": [4]},
                    ],
                }
            ],
        }
    )
    profile = PrimitiveProfile(collective_seconds_by_tp={2: 0.25})
    psi, pi = stage_link_overheads(layout, physical_features(layout, _two_node_topology()), profile)
    assert psi[0] == pytest.approx(1.0 + 25.0e-6 / 0.25)
    assert psi[1:] == (1.0, 1.0)
    # Only the (1 -> 4) leader hop crosses a node; each endpoint pays it once.
    assert pi == (0.0, pytest.approx(25.0e-6), pytest.approx(25.0e-6))


def test_q_low_fidelity_charges_hop_latency_once_per_microbatch():
    # pi is a per-hop, per-microbatch latency and must not scale with the
    # stage's layer count: per-layer compute and collectives repeat num_layers
    # times, the pipeline hop fires once per microbatch. The earlier
    # (compute + psi*collective + pi) * num_layers form inflated a 32-layer
    # cross-node hop 8.4x (17.6 s vs the physical 2.1 s).
    layout = NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": 0,
                    "num_microbatches": 1,
                    "stages": [{"layers": [0, 32], "tp_size": 1, "ranks": [0]}],
                }
            ],
        }
    )
    profile = SimpleNamespace(
        compute_seconds_by_tp={1: 0.04}, collective_seconds_by_tp={1: 0.01}, stage_cell_seconds={}
    )
    skeleton = Skeleton(layout=layout)
    assert q_low_fidelity(skeleton, (1.0,), (0.5,), (LinkClass.INTRA_NODE,), profile) == 1.0 / (
        32 * (0.04 + 1.0 * 0.01) + 0.5
    )


def test_q_low_fidelity_bit_stable_at_neutral_overheads():
    skeleton = enumerate_skeletons(layout_three_replicas(), [0])[0]
    profile = PrimitiveProfile(
        compute_seconds_by_tp={1: 2.0, 2: 1.0}, collective_seconds_by_tp={1: 0.5, 2: 0.5}
    )
    stage_count = _stage_count(skeleton.layout)
    actual = q_low_fidelity(
        skeleton,
        (1.0,) * stage_count,
        (0.0,) * stage_count,
        (LinkClass.INTRA_NODE,) * stage_count,
        profile,
    )
    # Legacy scalar-psi arithmetic replicated by hand: psi*1.0 and +0.0 must
    # not perturb a single float bit (golden bit-exactness relies on this).
    replica_times = []
    for replica in skeleton.layout.replicas:
        stage_times = []
        for stage in replica.stages:
            compute = timing_for_tp(profile.compute_seconds_by_tp, stage.tp_size, 1.0, scale=True)
            collective = timing_for_tp(
                profile.collective_seconds_by_tp, stage.tp_size, 0.0, scale=False
            )
            stage_times.append((compute + 1.0 * collective) * stage.num_layers)
        replica_times.append(max(stage_times) * replica.num_microbatches)
    expected = skeleton.layout.total_num_microbatches / max(replica_times)
    assert actual == expected


def test_q_low_fidelity_rejects_invalid_vectors():
    skeleton = enumerate_skeletons(layout_three_replicas(), [0])[0]
    profile = PrimitiveProfile.synthetic_default((1, 2))
    stage_count = _stage_count(skeleton.layout)
    intra = (LinkClass.INTRA_NODE,) * stage_count
    with pytest.raises(ValueError, match="one entry per stage"):
        q_low_fidelity(skeleton, (1.0,) * (stage_count - 1), (0.0,) * stage_count, intra, profile)
    with pytest.raises(ValueError, match="one entry per stage"):
        q_low_fidelity(skeleton, (1.0,) * stage_count, (0.0,) * stage_count, intra[:-1], profile)
    for bad_psi in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="psi"):
            q_low_fidelity(skeleton, (bad_psi,) * stage_count, (0.0,) * stage_count, intra, profile)
    with pytest.raises(ValueError, match="pi"):
        q_low_fidelity(skeleton, (1.0,) * stage_count, (-0.1,) * stage_count, intra, profile)


def test_placement_descriptor_and_r_hat_unchanged():
    source = layout_three_replicas()
    topology = single_node_topology(6)
    skeleton = enumerate_skeletons(source, [0])[0]
    surviving = tuple(rank for rank in source.active_ranks if rank != 0)
    context = prepare_placement_context(source, surviving, topology)
    realized_placement = realize_candidate(context, skeleton)
    realized = realized_placement.realized
    descriptor = placement_descriptor(realized.template_id, realized_placement.features)
    assert all(link is LinkClass.INTRA_NODE for link in descriptor.tp_links)
    assert all(link is LinkClass.INTRA_NODE for link in descriptor.pp_links)
    assert descriptor.node_occupancy == (5,)
    budget = ModelByteBudget(1024, num_layers=2)
    profile = PrimitiveProfile.synthetic_default((1, 2))
    expected = (
        estimate_migration_bytes(realized_placement.features.chi, realized.layout, budget)
        / bw_eff(LinkClass.INTRA_NODE, profile)
        + profile.communicator_seconds
        + profile.restart_seconds
        + profile.warmup_seconds
    )
    assert (
        r_hat(
            realized_placement.features.chi,
            realized.layout,
            budget,
            profile,
            link=LinkClass.INTRA_NODE,
        )
        == expected
    )


def test_resolve_stage_compute_cell_hit_beats_table():
    # The single scoring-side seam for the Tier-1 cell table: a measured
    # (tp, link) cell wins (flagged ``measured`` — the caller must then not
    # add the psi*collective term); otherwise the compute table's
    # nearest-size value; an empty cell table reproduces the pre-Tier-1
    # arithmetic bit-for-bit.
    profile = PrimitiveProfile(
        compute_seconds_by_tp={1: 1.0, 2: 0.5, 4: 0.25},
        stage_cell_seconds={(2, LinkClass.CROSS_NODE): 0.9},
    )
    assert resolve_stage_compute(profile, 2, LinkClass.CROSS_NODE, default=7.0) == (0.9, True)
    assert resolve_stage_compute(profile, 2, LinkClass.INTRA_NODE, default=7.0) == (0.5, False)
    assert resolve_stage_compute(profile, 3, LinkClass.INTRA_NODE, default=7.0) == (
        0.5 * 2 / 3,
        False,
    )
    assert resolve_stage_compute(profile, 3, LinkClass.CROSS_RACK, default=7.0) == (
        0.5 * 2 / 3,
        False,
    )


def test_cell_hit_does_not_double_charge_the_collective():
    # A measured (tp, link) cell was timed WITH its TP-group communication:
    # it replaces the stage's whole compute + psi*collective term. Keeping
    # the psi term charged the group's all-reduce twice (the pre-fix bug), so
    # the value must not depend on psi at all once every stage hits a cell.
    skeleton = retire_skeleton(layout_three_replicas(), frozenset({5}))
    stage_count = sum(len(replica.stages) for replica in skeleton.layout.replicas)
    profile = PrimitiveProfile(
        compute_seconds_by_tp={2: 1.0},
        collective_seconds_by_tp={2: 0.5},
        stage_cell_seconds={(2, LinkClass.INTRA_NODE): 3.0},
    )
    intra = (LinkClass.INTRA_NODE,) * stage_count
    thin = q_low_fidelity(skeleton, (1.0,) * stage_count, (0.0,) * stage_count, intra, profile)
    thick = q_low_fidelity(skeleton, (9.0,) * stage_count, (0.0,) * stage_count, intra, profile)
    assert thin == thick
    # Hand-computed cell formula: every stage is 2 layers * 3.0 cell seconds
    # (no psi*collective), so a replica runs 6.0 * its microbatch count.
    replica_seconds = 6.0 * skeleton.layout.replicas[0].num_microbatches
    assert thin == skeleton.layout.total_num_microbatches / replica_seconds


def test_resolve_stage_compute_empty_cells_reproduce_old_arithmetic():
    skeleton = enumerate_skeletons(layout_three_replicas(), [0])[0]
    profile = PrimitiveProfile(compute_seconds_by_tp={1: 2.0, 2: 1.0})
    stage_count = sum(len(replica.stages) for replica in skeleton.layout.replicas)
    intra = (LinkClass.INTRA_NODE,) * stage_count
    with_cells_empty = q_low_fidelity(
        skeleton, (1.0,) * stage_count, (0.0,) * stage_count, intra, profile
    )
    # The legacy expression, computed by hand: no cells -> every stage's
    # compute resolves through timing_for_tp exactly as before Tier-1.
    replica_times = []
    for replica in skeleton.layout.replicas:
        stage_times = [
            stage.num_layers
            * timing_for_tp(profile.compute_seconds_by_tp, stage.tp_size, 1.0, scale=True)
            for stage in replica.stages
        ]
        replica_times.append(max(stage_times) * replica.num_microbatches)
    assert with_cells_empty == skeleton.layout.total_num_microbatches / max(replica_times)
