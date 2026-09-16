# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for the unified rank-ownership primitive and rebuild predicate.

These are pure-Python (no torch.distributed, no GPU) and construct source/target
layouts directly via ``NonuniformParallelLayout.from_dict``.
"""

from __future__ import annotations

import pytest

from megatron.core.nonuniform_parallel_layout import (
    NonuniformParallelLayout,
    ParameterSemanticId,
    migration_is_feasible,
    rank_ownership,
    rank_ownership_index,
    rebuild_target_replica_ids,
)
from megatron.core.nonuniform_parallel_migration import ParameterSpec, build_migration_plan
from megatron.core.recovery_decision.perf_models import ModelByteBudget, estimate_migration_bytes
from megatron.core.recovery_decision.skeleton_library import enumerate_skeletons, realize_skeleton
from megatron.core.recovery_decision.static_identity import mismatch_chi


def _chi(source, target):
    return mismatch_chi(rank_ownership_index(source), target)


def _stage(layers: tuple[int, int], tp_size: int, ranks: tuple[int, ...]) -> dict:
    return {"layers": list(layers), "tp_size": tp_size, "ranks": list(ranks)}


def _replica(replica_id: int, num_microbatches: int, stages: list[dict]) -> dict:
    return {"replica_id": replica_id, "num_microbatches": num_microbatches, "stages": stages}


def _layout(replicas: list[dict]) -> NonuniformParallelLayout:
    return NonuniformParallelLayout.from_dict({"version": 2, "replicas": replicas})


# Two replicas, one PP stage each, four layers, TP2.
def _source_two_replicas() -> NonuniformParallelLayout:
    return _layout(
        [_replica(0, 4, [_stage((0, 4), 2, (0, 1))]), _replica(1, 4, [_stage((0, 4), 2, (2, 3))])]
    )


def test_rank_ownership_returns_layer_tp_tuple() -> None:
    layout = _source_two_replicas()

    assert rank_ownership(layout, 0) == (0, 4, 2)
    assert rank_ownership(layout, 1) == (0, 4, 2)
    assert rank_ownership(layout, 2) == (0, 4, 2)
    assert rank_ownership(layout, 3) == (0, 4, 2)


def test_rank_ownership_index_covers_every_active_rank() -> None:
    layout = _source_two_replicas()

    assert rank_ownership_index(layout) == {0: (0, 4, 2), 1: (0, 4, 2), 2: (0, 4, 2), 3: (0, 4, 2)}


def test_identity_layout_yields_empty_rebuild_set() -> None:
    layout = _source_two_replicas()

    assert rebuild_target_replica_ids(layout, layout) == frozenset()


def test_layer_recut_detected() -> None:
    # Replica 0 split into two stages with a moved boundary; replica 1 unchanged.
    source = _layout(
        [
            _replica(0, 4, [_stage((0, 2), 2, (0, 1)), _stage((2, 4), 2, (4, 5))]),
            _replica(1, 4, [_stage((0, 4), 2, (2, 3))]),
        ]
    )
    target = _layout(
        [
            _replica(0, 4, [_stage((0, 1), 2, (0, 1)), _stage((1, 4), 2, (4, 5))]),
            _replica(1, 4, [_stage((0, 4), 2, (2, 3))]),
        ]
    )

    assert rebuild_target_replica_ids(source, target) == frozenset({0})


def test_tp_size_change_detected() -> None:
    # Replica 0 stage shrinks TP 2 -> 1 (rank 1 retired); replica 1 unchanged.
    source = _source_two_replicas()
    target = _layout(
        [_replica(0, 4, [_stage((0, 4), 1, (0,))]), _replica(1, 4, [_stage((0, 4), 2, (2, 3))])]
    )

    assert rebuild_target_replica_ids(source, target) == frozenset({0})


def test_cross_replica_rank_move_needs_no_rebuild() -> None:
    # Ranks 1 and 2 swap replicas while keeping their layer range and TP size.
    # Data-parallel replicas hold identical shards, so a pure cross-replica move
    # must not trigger any rebuild or migration cost (id-agnostic ownership).
    source = _source_two_replicas()
    target = _layout(
        [_replica(0, 4, [_stage((0, 4), 2, (0, 2))]), _replica(1, 4, [_stage((0, 4), 2, (1, 3))])]
    )

    assert rank_ownership_index(source) == rank_ownership_index(target)
    assert rebuild_target_replica_ids(source, target) == frozenset()


def test_pp_resplit_detected() -> None:
    # Replica 0: PP1 TP4 -> PP2 TP2 (stage count and TP size change).
    source = _layout([_replica(0, 4, [_stage((0, 4), 4, (0, 1, 2, 3))])])
    target = _layout([_replica(0, 4, [_stage((0, 2), 2, (0, 1)), _stage((2, 4), 2, (2, 3))])])

    assert rebuild_target_replica_ids(source, target) == frozenset({0})


def test_mixed_ownership_replica_rebuilds_via_any_rule() -> None:
    # Replica 0 loses rank 1 from its first stage: stage 0 TP 2 -> 1 (rank 0's
    # ownership changes), stage 1 keeps ranks 4,5 unchanged. The whole replica
    # must still rebuild (ANY-changed rule).
    source = _layout(
        [
            _replica(0, 4, [_stage((0, 2), 2, (0, 1)), _stage((2, 4), 2, (4, 5))]),
            _replica(1, 4, [_stage((0, 4), 2, (2, 3))]),
        ]
    )
    target = _layout(
        [
            _replica(0, 4, [_stage((0, 2), 1, (0,)), _stage((2, 4), 2, (4, 5))]),
            _replica(1, 4, [_stage((0, 4), 2, (2, 3))]),
        ]
    )

    rebuild_set = rebuild_target_replica_ids(source, target)
    assert rebuild_set == frozenset({0})
    # Pin that ranks 4,5 are individually unchanged yet the replica is still rebuilt.
    source_index = rank_ownership_index(source)
    target_index = rank_ownership_index(target)
    assert source_index[4] == target_index[4]
    assert source_index[5] == target_index[5]
    assert source_index[0] != target_index[0]


def test_estimate_migration_bytes_matches_hand_computed_value() -> None:
    budget = ModelByteBudget(model_bytes=800, num_layers=4)

    # Identity -> no bytes move.
    layout = _source_two_replicas()
    assert estimate_migration_bytes(_chi(layout, layout), layout, budget) == 0

    # Pure cross-replica swap keeps every ownership key, so zero bytes move.
    swap = _layout(
        [_replica(0, 4, [_stage((0, 4), 2, (0, 2))]), _replica(1, 4, [_stage((0, 4), 2, (1, 3))])]
    )
    assert estimate_migration_bytes(_chi(layout, swap), swap, budget) == 0

    # TP 2 -> 1 re-shard: rank 0 now owns the whole 800-byte model over [0, 4).
    shrink = _layout(
        [_replica(0, 4, [_stage((0, 4), 1, (0,))]), _replica(1, 4, [_stage((0, 4), 2, (2, 3))])]
    )
    assert estimate_migration_bytes(_chi(layout, shrink), shrink, budget) == 800


def test_migration_feasible_when_every_shard_has_survivor() -> None:
    source = _source_two_replicas()  # tp2: shard tp_rank0 owners {0,2}, tp_rank1 owners {1,3}
    assert migration_is_feasible(source, [0])  # {0,2} -> {2} survives
    assert migration_is_feasible(source, [0, 1])  # both shard classes still have a survivor


def test_migration_infeasible_when_a_shard_is_fully_lost() -> None:
    source = _source_two_replicas()
    # Killing both tp_rank-0 owners (rank 0 and rank 2) loses that shard permanently.
    assert not migration_is_feasible(source, [0, 2])


def test_migration_feasible_with_nonuniform_pp_range_containment() -> None:
    # Replica 0 owns [0, 4] (covers layers 0-3); replica 1 owns [0, 2] + [2, 4]. Killing replica 1's
    # [0, 2] rank does NOT lose layer 0 -- replica 0's wider range still covers it (range containment).
    source = _layout(
        [
            _replica(0, 4, [_stage((0, 4), 1, (0,))]),
            _replica(1, 4, [_stage((0, 2), 1, (1,)), _stage((2, 4), 1, (2,))]),
        ]
    )
    assert migration_is_feasible(source, [1])


# Property fixtures: (layout spec, num_layers) covering uniform TP, nonuniform PP cuts with mixed
# TP sizes, and mixed-TP DP replicas.
_PROPERTY_SOURCES = (
    (((4, [(0, 4, 2, (0, 1))]), (4, [(0, 4, 2, (2, 3))])), 4),
    (((4, [(0, 4, 2, (0, 1)), (4, 8, 1, (2,))]), (4, [(0, 6, 1, (3,)), (6, 8, 2, (4, 5))])), 8),
    (((2, [(0, 6, 2, (0, 1))]), (2, [(0, 6, 1, (2,))]), (2, [(0, 6, 3, (3, 4, 5))])), 6),
)


def _property_schema(num_layers: int, stride: int, *, replicated: bool) -> dict:
    schema = {}
    for kind in ("embedding", "output"):
        schema[ParameterSemanticId(kind, None, "weight")] = (
            ParameterSpec(None, 1, (8,))
            if replicated
            else ParameterSpec(0, stride, (12 * stride, 8))
        )
    if replicated:
        schema[ParameterSemanticId("final_norm", None, "weight")] = ParameterSpec(None, 1, (8,))
    for layer in range(num_layers):
        schema[ParameterSemanticId("decoder", layer, "self_attention.linear_qkv.weight")] = (
            ParameterSpec(None, 1, (8,))
            if replicated
            else ParameterSpec(0, stride, (12 * stride, 8))
        )
    return schema


def _realized_targets(source, fault):
    surviving = tuple(rank for rank in source.active_ranks if rank not in fault)
    for skeleton in enumerate_skeletons(source, list(fault)):
        if skeleton.is_retire:
            yield skeleton.layout  # a retire layout already holds real ranks
        else:
            yield realize_skeleton(skeleton, surviving)


def _planner_succeeds(source, target, schema, fault) -> bool:
    try:
        build_migration_plan(source, target, schema, failed_ranks=frozenset(fault))
        return True
    except ValueError as exc:
        if "no surviving source" not in str(exc):
            raise
        return False


@pytest.mark.parametrize("stride", [1, 2, 3])
def test_migration_gate_equals_planner_for_partitioned_params(stride) -> None:
    # Equivalence property (not approximation): for tp-partitioned parameters at ANY stride, the
    # fractional-coverage gate is true iff build_migration_plan succeeds for every realizable
    # target. Stride cancels in fractional form; embedding/output stage placement coincides with
    # the stages covering layers 0 and num_layers-1.
    for spec, num_layers in _PROPERTY_SOURCES:
        source = _layout_from_spec(spec)
        schema = _property_schema(num_layers, stride, replicated=False)
        for size in (1, 2):
            for fault in _fault_combinations(source.active_ranks, size):
                gate = migration_is_feasible(source, fault)
                for target in _realized_targets(source, fault):
                    assert gate == _planner_succeeds(
                        source, target, schema, fault
                    ), f"gate={gate} disagrees with planner: stride={stride} fault={tuple(fault)}"


def test_migration_gate_never_unsafe_for_replicated_params() -> None:
    # Safety property for replicated parameters: the gate only requires what partitioned parameters
    # need, so gate=True must still imply planner success even when everything is replicated.
    for spec, num_layers in _PROPERTY_SOURCES:
        source = _layout_from_spec(spec)
        schema = _property_schema(num_layers, 1, replicated=True)
        for size in (1, 2):
            for fault in _fault_combinations(source.active_ranks, size):
                if not migration_is_feasible(source, fault):
                    continue
                for target in _realized_targets(source, fault):
                    assert _planner_succeeds(source, target, schema, fault)


def _layout_from_spec(spec) -> NonuniformParallelLayout:
    return _layout(
        [
            _replica(rid, mb, [_stage((start, end), tp, ranks) for start, end, tp, ranks in stages])
            for rid, (mb, stages) in enumerate(spec)
        ]
    )


def _fault_combinations(ranks, size):
    from itertools import combinations

    return combinations(tuple(ranks), size)


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
