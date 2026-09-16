# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Pure layout mutation operators used by recovery skeletons."""

from __future__ import annotations

from dataclasses import replace
from typing import Collection, Sequence

from megatron.core.nonuniform_parallel_layout import (
    NonuniformParallelLayout,
    ReplicaPlan,
    ReplicaStage,
)


def replace_replica_stages(replica: ReplicaPlan, stages: tuple[ReplicaStage, ...]) -> ReplicaPlan:
    """Return ``replica`` with internally consistent stage-derived rank fields."""

    return replace(
        replica,
        stages=stages,
        ranks=tuple(rank for stage in stages for rank in stage.tp_ranks),
        pipeline_leaders=tuple(stage.leader_rank for stage in stages),
    )


def rebalance_microbatches(
    replicas: Sequence[ReplicaPlan], *, total_microbatches: int
) -> tuple[ReplicaPlan, ...]:
    """Distribute a fixed global microbatch count over active replicas."""

    if not replicas:
        raise ValueError("at least one replica must survive")
    base, remainder = divmod(total_microbatches, len(replicas))
    if base <= 0:
        raise ValueError("global microbatch count is too small for surviving replicas")
    return tuple(
        replace(replica, num_microbatches=base + (1 if index < remainder else 0))
        for index, replica in enumerate(replicas)
    )


def retire_replica(
    layout: NonuniformParallelLayout, retired_ids: Collection[int]
) -> NonuniformParallelLayout:
    """Remove replicas and rebalance their microbatches over survivors."""

    retired = frozenset(retired_ids)
    if not retired:
        raise ValueError("retired_ids must not be empty")
    unknown = retired - set(layout.replica_ids)
    if unknown:
        raise ValueError(f"retired replica IDs are absent from layout: {sorted(unknown)}")
    survivors = tuple(replica for replica in layout.replicas if replica.replica_id not in retired)
    return NonuniformParallelLayout(
        rebalance_microbatches(survivors, total_microbatches=layout.total_num_microbatches)
    )


__all__ = ["replace_replica_stages", "retire_replica"]
