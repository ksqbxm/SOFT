# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Canonical recovery contexts under logical GPU-rank permutation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Collection

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout
from megatron.core.recovery_decision.physical_topology import PhysicalTopology


@dataclass(frozen=True, order=True)
class ResourceClass:
    """Canonical surviving-resource summary."""

    num_surviving_ranks: int
    node_occupancy: tuple[int, ...]
    rack_occupancy: tuple[int, ...]

    @classmethod
    def from_ranks(cls, ranks: Collection[int], topology: PhysicalTopology) -> "ResourceClass":
        """Build a sorted occupancy histogram for a rank collection."""

        rank_tuple = tuple(ranks)
        node_counts = Counter(topology.node_of(rank) for rank in rank_tuple)
        rack_counts = Counter(topology.rack_of(rank) for rank in rank_tuple)
        return cls(
            num_surviving_ranks=len(rank_tuple),
            node_occupancy=tuple(sorted(node_counts.values(), reverse=True)),
            rack_occupancy=tuple(sorted(rack_counts.values(), reverse=True)),
        )


@dataclass(frozen=True, order=True)
class TemplateID:
    """Rank-label-independent layout template identifier."""

    replicas: tuple[tuple[int, tuple[tuple[int, int, int], ...]], ...]


@dataclass(frozen=True, order=True)
class DamageSignature:
    """Canonical structural and physical shape of a failed-rank set."""

    replica_stage_failures: tuple[tuple[tuple[int, int, int, int], ...], ...]
    failed_node_occupancy: tuple[int, ...]
    failed_rack_occupancy: tuple[int, ...]


@dataclass(frozen=True, order=True)
class RecoveryKey:
    """Coverage lookup key ``(rho', s)``: post-failure resources + source template.

    The damage signature ``delta`` is deliberately excluded: it is a runtime
    feasibility/recovery-cost input, not part of what the offline coverage
    is keyed by. Two failure observations with the same surviving-resource
    shape and the same source template share one coverage entry.
    """

    resource_class: ResourceClass
    template_id: TemplateID


@dataclass(frozen=True, order=True)
class RecoveryContext:
    """Canonical observation ``kappa=(rho, s, delta)`` of one failure.

    The key-coverage set is keyed by :attr:`recovery_key` ``(rho', s)``;
    ``delta`` is retained only for online feasibility filtering,
    recovery-time estimation, and abort diagnostics.
    """

    resource_class: ResourceClass
    template_id: TemplateID
    damage_signature: DamageSignature

    @property
    def recovery_key(self) -> RecoveryKey:
        """Return the ``(rho', s)`` coverage-lookup key (delta-independent)."""

        return RecoveryKey(resource_class=self.resource_class, template_id=self.template_id)


def template_id_of_layout(layout: NonuniformParallelLayout) -> TemplateID:
    """Return a template ID independent of GPU rank labels and replica order."""

    replicas = tuple(
        sorted(
            (
                replica.num_microbatches,
                tuple(
                    (stage.layer_start, stage.layer_end, stage.tp_size) for stage in replica.stages
                ),
            )
            for replica in layout.replicas
        )
    )
    return TemplateID(replicas=replicas)


def canonicalize(
    layout: NonuniformParallelLayout, failed_ranks: Collection[int], topology: PhysicalTopology
) -> RecoveryContext:
    """Canonicalize one failure observation under GPU-ID permutation symmetry."""

    topology.validate_against_layout(layout)
    failed_tuple = tuple(failed_ranks)
    failed = frozenset(failed_tuple)
    if not failed:
        raise ValueError("failed_ranks must not be empty")
    if len(failed) != len(failed_tuple):
        raise ValueError("failed_ranks cannot contain duplicates")
    unknown = failed - set(layout.active_ranks)
    if unknown:
        raise ValueError(f"failed ranks are absent from the source layout: {sorted(unknown)}")

    surviving = set(layout.active_ranks) - failed
    replica_signatures = []
    for replica in layout.replicas:
        stage_failures = []
        for stage in replica.stages:
            failed_in_stage = tuple(rank for rank in stage.tp_ranks if rank in failed)
            if failed_in_stage:
                stage_failures.append(
                    (stage.layer_start, stage.layer_end, stage.tp_size, len(failed_in_stage))
                )
        replica_signatures.append(tuple(stage_failures))

    failed_nodes = Counter(topology.node_of(rank) for rank in failed)
    failed_racks = Counter(topology.rack_of(rank) for rank in failed)
    damage = DamageSignature(
        replica_stage_failures=tuple(replica_signatures),
        failed_node_occupancy=tuple(sorted(failed_nodes.values(), reverse=True)),
        failed_rack_occupancy=tuple(sorted(failed_racks.values(), reverse=True)),
    )
    return RecoveryContext(
        resource_class=ResourceClass.from_ranks(surviving, topology),
        template_id=template_id_of_layout(layout),
        damage_signature=damage,
    )


__all__ = [
    "DamageSignature",
    "RecoveryContext",
    "RecoveryKey",
    "ResourceClass",
    "TemplateID",
    "canonicalize",
]
