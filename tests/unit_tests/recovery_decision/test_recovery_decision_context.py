# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from dataclasses import replace

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout
from megatron.core.recovery_decision.context import (
    ResourceClass,
    canonicalize,
    template_id_of_layout,
)
from megatron.core.recovery_decision.physical_topology import PhysicalTopology
from recovery_decision_test_utils import layout_three_replicas


def _two_node_topology() -> PhysicalTopology:
    return PhysicalTopology(
        2,
        3,
        {rank: rank // 3 for rank in range(6)},
        {rank: rank % 3 for rank in range(6)},
        {0: 0, 1: 0},
    )


def _relabel(layout, mapping):
    replicas = []
    for replica in layout.replicas:
        stages = []
        for stage in replica.stages:
            ranks = tuple(mapping[rank] for rank in stage.tp_ranks)
            stages.append(replace(stage, tp_ranks=ranks, leader_rank=ranks[0]))
        ranks = tuple(rank for stage in stages for rank in stage.tp_ranks)
        replicas.append(
            replace(
                replica,
                stages=tuple(stages),
                ranks=ranks,
                pipeline_leaders=tuple(stage.leader_rank for stage in stages),
            )
        )
    return NonuniformParallelLayout(tuple(replicas))


def test_canonicalize_is_permutation_invariant():
    layout = layout_three_replicas()
    topology = _two_node_topology()
    mapping = {rank: 5 - rank for rank in range(6)}
    relabeled = _relabel(layout, mapping)
    relabeled_topology = PhysicalTopology(
        2,
        3,
        {mapping[rank]: topology.node_of(rank) for rank in range(6)},
        {mapping[rank]: topology.local_gpu_of(rank) for rank in range(6)},
        {0: 0, 1: 0},
    )
    assert canonicalize(layout, [0, 2], topology) == canonicalize(
        relabeled, [mapping[0], mapping[2]], relabeled_topology
    )


def test_canonicalize_distinguishes_link_topology():
    layout = layout_three_replicas()
    topology = _two_node_topology()
    assert canonicalize(layout, [0, 1], topology) != canonicalize(layout, [0, 3], topology)


def test_canonicalize_distinguishes_damage_pattern():
    layout = layout_three_replicas()
    topology = _two_node_topology()
    assert canonicalize(layout, [0, 1], topology) != canonicalize(layout, [0, 2], topology)


def test_template_id_stable_across_rank_relabeling():
    layout = layout_three_replicas()
    relabeled = _relabel(layout, {rank: 5 - rank for rank in range(6)})
    assert template_id_of_layout(layout) == template_id_of_layout(relabeled)


def test_template_id_is_replica_order_invariant():
    # Multiset semantics: swapping two structurally different replicas must not
    # change the template ID (only their contents, not their order, matter).
    layout = NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": 0,
                    "num_microbatches": 3,
                    "stages": [{"layers": [0, 4], "tp_size": 2, "ranks": [0, 1]}],
                },
                {
                    "replica_id": 1,
                    "num_microbatches": 5,
                    "stages": [
                        {"layers": [0, 2], "tp_size": 1, "ranks": [2]},
                        {"layers": [2, 4], "tp_size": 1, "ranks": [3]},
                    ],
                },
            ],
        }
    )
    swapped = NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": 0,
                    "num_microbatches": 5,
                    "stages": [
                        {"layers": [0, 2], "tp_size": 1, "ranks": [2]},
                        {"layers": [2, 4], "tp_size": 1, "ranks": [3]},
                    ],
                },
                {
                    "replica_id": 1,
                    "num_microbatches": 3,
                    "stages": [{"layers": [0, 4], "tp_size": 2, "ranks": [0, 1]}],
                },
            ],
        }
    )
    assert template_id_of_layout(layout) == template_id_of_layout(swapped)


def test_resource_class_node_occupancy_is_sorted_histogram():
    resource = ResourceClass.from_ranks((0, 1, 2, 3), _two_node_topology())
    assert resource.node_occupancy == (3, 1)
