# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch.distributed as dist
from typing_extensions import get_protocol_members

from megatron.core.recovery_decision.context import template_id_of_layout
from recovery_decision_test_shims import DeltaQStore, FullLayoutSample
from megatron.core.recovery_decision.perf_models import (
    RecoveryProfile,
    placement_descriptor,
    q_low_fidelity,
    stage_link_overheads,
)
from megatron.core.recovery_decision.physical_topology import LinkClass
from megatron.core.recovery_decision.primitive_profiler import (
    PrimitiveProfile,
    PrimitiveProfiler,
    apply_fault_injection_calibration,
    merge_cell_measurements,
)
from megatron.core.recovery_decision.skeleton_library import enumerate_skeletons
from megatron.core.recovery_decision.static_identity import physical_features
from recovery_decision_test_utils import (
    layout_three_replicas,
    single_node_topology,
)


def test_primitive_profiler_samples_every_distinct_tp_size():
    profiler = PrimitiveProfiler(
        single_node_topology(6),
        profile_groups={"tp-4-stage": object(), "tp-2-stage": object()},
        rank=0,
        device="cpu",
        enabled=False,
    )
    profile = profiler.run()
    assert set(profile.compute_seconds_by_tp) == {2, 4}


def test_primitive_profiler_collective_order_rank_independent():
    left = PrimitiveProfiler(
        single_node_topology(2),
        profile_groups={"tp-2-b": object(), "tp-2-a": object()},
        rank=0,
        device="cpu",
    )
    right = PrimitiveProfiler(
        single_node_topology(2),
        profile_groups={"tp-2-a": object(), "tp-2-b": object()},
        rank=1,
        device="cpu",
    )
    assert tuple(name for name, _ in left._collective_schedule()) == tuple(
        name for name, _ in right._collective_schedule()
    )


def test_primitive_profiler_disabled_returns_synthetic():
    profile = PrimitiveProfiler(
        single_node_topology(2), profile_groups={"tp-2": None}, rank=0, device="cpu", enabled=False
    ).run()
    assert profile.synthetic


def test_primitive_profiler_consumed_by_perf_models():
    layout = layout_three_replicas()
    skeleton = enumerate_skeletons(layout, [0])[0]
    profile = PrimitiveProfiler(
        single_node_topology(6),
        profile_groups={"tp-1": None, "tp-2": None},
        rank=0,
        device="cpu",
        enabled=False,
    ).run()
    features = physical_features(skeleton.layout, single_node_topology(6))
    psi, pi = stage_link_overheads(skeleton.layout, features, profile)
    assert q_low_fidelity(skeleton, psi, pi, features.tp_links, profile) > 0.0


def test_primitive_profiler_no_direct_parallel_state_reads():
    package = Path(__file__).parents[2] / "megatron/core/recovery_decision"
    for path in package.glob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "parallel_state.get_" not in source


def test_no_cross_module_private_imports_inside_recovery_decision():
    # Reaching into a sibling module's private name silently breaks on the
    # next internal rename; promoted seams (timing_for_tp, partitions_desc)
    # are module-public instead. AST-based so a multi-line parenthesized
    # import cannot slip past a single-line grep.
    import ast

    package = Path(__file__).parents[2] / "megatron/core/recovery_decision"
    prefix = "megatron.core.recovery_decision."
    offenders = []
    for path in sorted(package.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            if not (node.module or "").startswith(prefix):
                continue
            offenders += [
                f"{path.name}:{node.lineno}:{alias.name}"
                for alias in node.names
                if alias.name.startswith("_")
            ]
    assert offenders == []


def test_primitive_profile_satisfies_recovery_profile_protocol():
    # The profile seam is a structural Protocol with no runtime checks (the
    # repo has no mypy), so pin the contract here: the member set is exactly
    # the canonical names, and the only production implementation
    # structurally satisfies every one of them.
    profile = PrimitiveProfile.synthetic_default((1, 2))
    members = frozenset(get_protocol_members(RecoveryProfile))
    assert members == frozenset(
        {
            "compute_seconds_by_tp",
            "collective_seconds_by_tp",
            "p2p_seconds_by_link",
            "gemm_floor_seconds_by_tp",
            "stage_cell_seconds",
            "communicator_seconds",
            "restart_seconds",
            "warmup_seconds",
            "recovery_time_lb",
            "bw_for_link",
        }
    )
    assert all(hasattr(profile, name) for name in members)


def test_synthetic_profile_leaves_tier1_tables_empty():
    # The synthetic path measures nothing: both Tier-1 tables stay empty so
    # the bound's roofline rung falls back to the compute table and scoring
    # falls back through resolve_stage_compute — the totality posture.
    profile = PrimitiveProfile.synthetic_default((1, 2))
    assert dict(profile.gemm_floor_seconds_by_tp) == {}
    assert dict(profile.stage_cell_seconds) == {}


def test_merge_cell_measurements_merges_per_key_across_ranks():
    # Tier-1 cells are probed per TP group, so each rank's local table holds
    # a DIFFERENT key subset on a heterogeneous box. The sync must merge per
    # key: the pre-fix positional tensor reduction misaligned the keys across
    # ranks (and crashed outright on a length mismatch when some rank's stage
    # shape did not shard over its group's TP size).
    local = {(2, LinkClass.INTRA_NODE): 1.0}
    gathered = [
        {(4, LinkClass.INTRA_NODE): 3.0},
        {(2, LinkClass.INTRA_NODE): 2.0, (4, LinkClass.INTRA_NODE): 1.0},
    ]
    assert merge_cell_measurements(local, gathered) == {
        (2, LinkClass.INTRA_NODE): 2.0,
        (4, LinkClass.INTRA_NODE): 3.0,
    }
    assert merge_cell_measurements({}, []) == {}


def test_delta_q_store_empty_returns_q_low():
    layout = layout_three_replicas()
    topology = single_node_topology(6)
    descriptor = placement_descriptor(
        template_id_of_layout(layout), physical_features(layout, topology)
    )
    assert DeltaQStore().q_hat_post(3.0, template_id_of_layout(layout), descriptor) == 3.0


def test_delta_q_store_indexed_by_template_and_placement():
    layout = layout_three_replicas()
    topology = single_node_topology(6)
    descriptor = placement_descriptor(
        template_id_of_layout(layout), physical_features(layout, topology)
    )
    sample = FullLayoutSample(template_id_of_layout(layout), descriptor, 8.0, 5.0)
    assert DeltaQStore((sample,)).q_hat_post(5.0, template_id_of_layout(layout), descriptor) == 8.0




def test_tp_sizes_exclude_link_groups_and_survive_sentinel_handles():
    # Link pairs are held by two ranks only; non-members receive a
    # NON_GROUP_MEMBER sentinel whose world size is -1, so TP sizes must derive
    # from names alone and never from the group handle.
    profiler = PrimitiveProfiler(
        single_node_topology(4),
        profile_groups={"tp-0004-0000": dist.GroupMember.NON_GROUP_MEMBER, "link-probe": object()},
        rank=0,
        device="cpu",
        enabled=False,
    )
    assert profiler._tp_sizes() == (4,)


def test_tp_size_from_name_requires_encoded_size():
    with pytest.raises(ValueError, match="must encode its TP size"):
        PrimitiveProfiler._tp_size_from_name("dp-world")


def test_fault_injection_calibration_overlays_constants_and_bandwidth():
    profile = PrimitiveProfile.synthetic_default((1, 2))
    calibrated = apply_fault_injection_calibration(
        profile,
        {
            "source": "test box",
            "communicator_seconds": 1.488,
            "warmup_seconds": 0.444,
            "migration_bandwidth_by_link": {"INTRA_NODE": 16.2e9},
        },
    )
    assert calibrated.communicator_seconds == 1.488
    assert calibrated.warmup_seconds == 0.444
    # Untouched fields carry over bit-for-bit, including the unlisted
    # bandwidth classes.
    assert calibrated.compute_seconds_by_tp == profile.compute_seconds_by_tp
    assert calibrated.migration_bandwidth_by_link[LinkClass.CROSS_NODE] == (
        profile.migration_bandwidth_by_link[LinkClass.CROSS_NODE]
    )
    assert calibrated.migration_bandwidth_by_link[LinkClass.INTRA_NODE] == 16.2e9
    # Pure: the source profile is unchanged.
    assert profile.communicator_seconds != 1.488


def test_fault_injection_calibration_rejects_unknown_keys_and_missing_source():
    profile = PrimitiveProfile.synthetic_default((2,))
    with pytest.raises(ValueError, match="unknown keys"):
        apply_fault_injection_calibration(profile, {"mystery": 1.0})
    with pytest.raises(ValueError, match="source"):
        apply_fault_injection_calibration(profile, {"communicator_seconds": 1.0})
    with pytest.raises(ValueError, match="non-negative"):
        apply_fault_injection_calibration(
            profile, {"source": "s", "restart_seconds": -1.0}
        )
    with pytest.raises(ValueError, match="unknown link class"):
        apply_fault_injection_calibration(
            profile, {"source": "s", "migration_bandwidth_by_link": {"INTRA_RACK": 1.0}}
        )
    with pytest.raises(ValueError, match="positive"):
        apply_fault_injection_calibration(
            profile, {"source": "s", "migration_bandwidth_by_link": {"INTRA_NODE": 0.0}}
        )
