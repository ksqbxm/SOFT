# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Small deterministic fixtures shared by recovery-decision unit tests."""

from types import SimpleNamespace

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout
from megatron.core.recovery_decision.physical_topology import PhysicalTopology


def layout_three_replicas() -> NonuniformParallelLayout:
    """Return three TP2 single-stage replicas."""

    return NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": replica_id,
                    "num_microbatches": 4,
                    "stages": [
                        {
                            "layers": [0, 2],
                            "tp_size": 2,
                            "ranks": [2 * replica_id, 2 * replica_id + 1],
                        }
                    ],
                }
                for replica_id in range(3)
            ],
        }
    )


def layout_two_replicas_pp2_tp2() -> NonuniformParallelLayout:
    """Return two replicas with two TP2 stages each."""

    return NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": 0,
                    "num_microbatches": 4,
                    "stages": [
                        {"layers": [0, 1], "tp_size": 2, "ranks": [0, 1]},
                        {"layers": [1, 2], "tp_size": 2, "ranks": [4, 5]},
                    ],
                },
                {
                    "replica_id": 1,
                    "num_microbatches": 4,
                    "stages": [
                        {"layers": [0, 1], "tp_size": 2, "ranks": [2, 3]},
                        {"layers": [1, 2], "tp_size": 2, "ranks": [6, 7]},
                    ],
                },
            ],
        }
    )


def layout_imbalanced_pp2() -> NonuniformParallelLayout:
    """Replica 0: PP2 TP2 over 8 layers, deliberately imbalanced (6+2); replica 1: TP2 donor."""

    return NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": 0,
                    "num_microbatches": 4,
                    "stages": [
                        {"layers": [0, 6], "tp_size": 2, "ranks": [0, 1]},
                        {"layers": [6, 8], "tp_size": 2, "ranks": [2, 3]},
                    ],
                },
                {
                    "replica_id": 1,
                    "num_microbatches": 4,
                    "stages": [{"layers": [0, 8], "tp_size": 2, "ranks": [4, 5]}],
                },
            ],
        }
    )


def layout_two_imbalanced_pp2() -> NonuniformParallelLayout:
    """Both replicas PP2 TP2 over 8 layers and imbalanced (6+2 and 2+6)."""

    return NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": 0,
                    "num_microbatches": 4,
                    "stages": [
                        {"layers": [0, 6], "tp_size": 2, "ranks": [0, 1]},
                        {"layers": [6, 8], "tp_size": 2, "ranks": [2, 3]},
                    ],
                },
                {
                    "replica_id": 1,
                    "num_microbatches": 4,
                    "stages": [
                        {"layers": [0, 2], "tp_size": 2, "ranks": [4, 5]},
                        {"layers": [2, 8], "tp_size": 2, "ranks": [6, 7]},
                    ],
                },
            ],
        }
    )


def layout_two_replicas_tp2_small() -> NonuniformParallelLayout:
    """Two TP2 single-stage replicas on four ranks (cardinality-2 data-lost fixture).

    Fault ``{0, 2}`` kills the tp-rank-0 owner of every layer in BOTH replicas,
    so it is physically unrecoverable at cardinality 2 — the smallest fixture
    with data-lost deltas whose children the depth-2 BFS must still explore.
    """

    return NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": replica_id,
                    "num_microbatches": 2,
                    "stages": [
                        {
                            "layers": [0, 2],
                            "tp_size": 2,
                            "ranks": [2 * replica_id, 2 * replica_id + 1],
                        }
                    ],
                }
                for replica_id in range(2)
            ],
        }
    )


def single_node_topology(world_size: int) -> PhysicalTopology:
    """Return a rank-aligned single-node topology."""

    return PhysicalTopology(
        num_nodes=1,
        gpus_per_node=world_size,
        rank_to_node={rank: 0 for rank in range(world_size)},
        rank_to_local_gpu={rank: rank for rank in range(world_size)},
        node_to_rack={0: 0},
    )


def capacity_pruned(shape, tables, total_microbatches: int, threshold: float) -> bool:
    """The capacity prune's member-level reference face (the armed-threshold
    semantics): True when the integer-capacity necessary condition fails
    under the threshold's time budget — the kernel never generates such
    members under an armed stop, and their true utilities sit strictly
    below the threshold (the prune is their true-value certificate).
    Reference faces (naive walks, completeness predicates) must exempt
    exactly these members."""

    import math

    from megatron.core.recovery_decision.generation import capacity_time_budget, folded_time

    t_budget = capacity_time_budget(threshold, tables, total_microbatches)
    floors = [
        math.floor(
            t_budget
            / folded_time((p.num_ranks, tuple(sorted(zip(p.sizes, p.cut)))), tables)
        )
        for p in shape.profiles
    ]
    return not (all(count >= 1 for count in floors) and sum(floors) >= total_microbatches)


def compiler_args(world_size: int) -> SimpleNamespace:
    """Return the minimal startup-compiler argument surface."""

    return SimpleNamespace(
        world_size=world_size,
        rank=0,
        local_rank=0,
        recovery_physical_topology=None,
        recovery_primitive_profile="none",
        recovery_measurement_table=None,
        recovery_fault_calibration=None,
        recovery_precompile_store=None,
        micro_batch_size=1,
        seq_length=8,
        recovery_weibull_k=1.0,
        recovery_weibull_eta=3600.0,
        recovery_representative_count=3,
        num_layers=2,
        hidden_size=8,
        num_attention_heads=4,
        group_query_attention=False,
        ffn_hidden_size=16,
        padded_vocab_size=16,
        untie_embeddings_and_output_weights=False,
    )


def layout_n32l16() -> NonuniformParallelLayout:
    """4 PP2-TP4 replicas over 16 layers (the n8l8 mirror at world 32)."""

    return NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": replica_id,
                    "num_microbatches": 2,
                    "stages": [
                        {
                            "layers": [0, 8],
                            "tp_size": 4,
                            "ranks": [8 * replica_id + i for i in range(4)],
                        },
                        {
                            "layers": [8, 16],
                            "tp_size": 4,
                            "ranks": [8 * replica_id + 4 + i for i in range(4)],
                        },
                    ],
                }
                for replica_id in range(4)
            ],
        }
    )


def layout_n32l32() -> NonuniformParallelLayout:
    """4 PP2-TP4 replicas over 32 layers (the n8l16 mirror)."""

    return NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": replica_id,
                    "num_microbatches": 2,
                    "stages": [
                        {
                            "layers": [0, 16],
                            "tp_size": 4,
                            "ranks": [8 * replica_id + i for i in range(4)],
                        },
                        {
                            "layers": [16, 32],
                            "tp_size": 4,
                            "ranks": [8 * replica_id + 4 + i for i in range(4)],
                        },
                    ],
                }
                for replica_id in range(4)
            ],
        }
    )


def layout_n31l32() -> NonuniformParallelLayout:
    """3 PP2-TP4 replicas plus one asymmetric 7-rank replica (the n7l16 mirror)."""

    return NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                *[
                    {
                        "replica_id": replica_id,
                        "num_microbatches": 2,
                        "stages": [
                            {
                                "layers": [0, 16],
                                "tp_size": 4,
                                "ranks": [8 * replica_id + i for i in range(4)],
                            },
                            {
                                "layers": [16, 32],
                                "tp_size": 4,
                                "ranks": [8 * replica_id + 4 + i for i in range(4)],
                            },
                        ],
                    }
                    for replica_id in range(3)
                ],
                {
                    "replica_id": 3,
                    "num_microbatches": 2,
                    "stages": [
                        {"layers": [0, 16], "tp_size": 4, "ranks": [24, 25, 26, 27]},
                        {"layers": [16, 24], "tp_size": 2, "ranks": [28, 29]},
                        {"layers": [24, 32], "tp_size": 1, "ranks": [30]},
                    ],
                },
            ],
        }
    )


