"""The ownership key must include the rank's position inside its TP group.

A rank that keeps its layer range and TP size but changes TP position holds
the wrong reduced shard; treating it as unchanged would train on wrong
weights (or fail migration validation). A rank that keeps its TP position
while moving between replicas holds the right shard (replicas are
homogeneous) and must not trigger a rebuild.
"""

from megatron.core.nonuniform_parallel_layout import (rank_ownership,
                                                      rebuild_target_replica_ids)
from recovery_decision_test_utils import layout_from_spec

SOURCE = [
    (0, 2, [(0, 2, 2, [0, 1])]),
    (1, 2, [(0, 2, 2, [2, 3])]),
]


def test_key_carries_tp_index():
    source = layout_from_spec(SOURCE)
    assert rank_ownership(source, 0) == (0, 2, 2, 0)
    assert rank_ownership(source, 3) == (0, 2, 2, 1)


def test_tp_position_swap_rebuilds_the_replica():
    target = layout_from_spec([
        (0, 2, [(0, 2, 2, [1, 0])]),
        (1, 2, [(0, 2, 2, [2, 3])]),
    ])
    assert rebuild_target_replica_ids(layout_from_spec(SOURCE), target) == frozenset({0})


def test_cross_replica_move_at_same_tp_position_does_not_rebuild():
    target = layout_from_spec([
        (0, 2, [(0, 2, 2, [2, 1])]),
        (1, 2, [(0, 2, 2, [0, 3])]),
    ])
    assert rebuild_target_replica_ids(layout_from_spec(SOURCE), target) == frozenset()
