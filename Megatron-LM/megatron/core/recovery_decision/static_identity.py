# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Physical features of one realized placement, computed once.

``static_eval``'s outputs are a pure function of the candidate's structure
(``structural_key`` pins the stage tree and microbatch split), the realized
placement's physical features, and the compile-level profile and budget —
nothing else. :class:`PhysicalPlacementFeatures` captures exactly the
placement-dependent inputs in one generation, so every consumer
(``placement_fingerprint``, ``placement_descriptor``, ``stage_link_overheads``,
``static_eval``, and the migration-bytes path through ``mismatch_chi``)
derives from it instead of re-walking the realized layout:

* ``tp_links`` / ``pp_links`` are the ordered per-stage link classes the perf
  models walk (replica-major stage order).
* ``node_occupancy`` is the descending node-occupancy histogram.
* ``chi`` counts, per stage in the same order, the ranks whose source
  ownership class differs from the stage's target class — exactly the slots
  ``estimate_migration_bytes`` charges. The recovery-bandwidth link class is
  the ``max_link`` over the link-class sequences.

The source layout enters only through the ownership index and therefore only
through ``chi``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Mapping

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout
from megatron.core.recovery_decision.physical_topology import LinkClass, PhysicalTopology
from megatron.core.recovery_decision.shape_space import Shape
from megatron.core.recovery_decision.skeleton_library import OwnerClass


def mismatch_chi(
    source_owner: Mapping[int, OwnerClass], layout: NonuniformParallelLayout
) -> tuple[int, ...]:
    """Per-stage count of ranks whose source ownership differs from the target class.

    The single derivation of the migration-mismatch vector: stage ``i``'s entry
    is the number of the stage's ranks whose source ownership class differs from
    ``(layer_start, layer_end, tp_size)`` — exactly the slots
    ``estimate_migration_bytes`` charges, in replica-major stage order.
    """

    chi: list[int] = []
    for replica in layout.replicas:
        for stage in replica.stages:
            target_class = (stage.layer_start, stage.layer_end, stage.tp_size)
            chi.append(sum(1 for rank in stage.tp_ranks if source_owner.get(rank) != target_class))
    return tuple(chi)


def source_class_counts(
    source_owner: Mapping[int, OwnerClass], surviving: Iterable[int]
) -> Counter:
    """Multiset of the surviving ranks' source ownership classes.

    Only the SURVIVING ranks enter the migration floor: the failed ranks
    carry no shards and charge nothing, so a count over the full source
    layout would understate the transportation floor (pointlessly — the
    bound would still be admissible, just looser than designed). The
    surviving set is passed explicitly so the semantics cannot silently
    drift back to the full-layout count.
    """

    return Counter(source_owner[rank] for rank in surviving)


def target_class_counts(shape: Shape) -> Counter:
    """Multiset of a shape's per-stage target ownership classes.

    A stage of class ``(layer_start, layer_end, tp_size)`` contributes
    ``tp_size`` rank slots; ``layer_start`` is the cumulative layer offset
    within the replica, so the target classes live in the same absolute
    layer coordinates as the source's (every replica covers all layers).
    """

    counts: Counter = Counter()
    for profile in shape.profiles:
        start = 0
        for size, layers in zip(profile.sizes, profile.cut):
            counts[(start, start + layers, size)] += size
            start += layers
    return counts


@dataclass(frozen=True)
class PhysicalPlacementFeatures:
    """Immutable physical features of one realized placement."""

    tp_links: tuple[LinkClass, ...]
    pp_links: tuple[LinkClass, ...]
    node_occupancy: tuple[int, ...]
    chi: tuple[int, ...]

    @property
    def max_link(self) -> LinkClass:
        """Slowest link class used by the placement (the recovery-bandwidth class)."""

        return max((*self.tp_links, *self.pp_links), default=LinkClass.INTRA_NODE)


def physical_features(
    realized_layout: NonuniformParallelLayout,
    topology: PhysicalTopology,
    source_owner: Mapping[int, OwnerClass] | None = None,
) -> PhysicalPlacementFeatures:
    """The single physical generation over one realized placement.

    ``source_owner`` names the source ownership index used to derive ``chi``;
    it is ``None`` only for callers that need the source-independent features
    (the sparse profiler's placement descriptor), which leave ``chi`` empty.
    """

    tp_links: list[LinkClass] = []
    pp_links: list[LinkClass] = []
    for replica in realized_layout.replicas:
        for stage in replica.stages:
            tp_links.append(topology.link_class_for_group(stage.tp_ranks))
        for left, right in zip(replica.stages, replica.stages[1:]):
            pp_links.append(topology.link_class(left.leader_rank, right.leader_rank))
    occupancy = Counter(topology.node_of(rank) for rank in realized_layout.active_ranks)
    return PhysicalPlacementFeatures(
        tp_links=tuple(tp_links),
        pp_links=tuple(pp_links),
        node_occupancy=tuple(sorted(occupancy.values(), reverse=True)),
        chi=mismatch_chi(source_owner, realized_layout) if source_owner is not None else (),
    )


def placement_fingerprint(
    features: PhysicalPlacementFeatures,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Return the ordered ``(tp, pp, occupancy, chi)`` memo key of ``features``.

    The ordered link classes (as ints) plus the occupancy histogram and
    per-stage mismatch counts pin the static features bit-for-bit. This is the
    ``_StaticsMemo`` key and must stay the ordered form — the sorted descriptor
    is a different projection and never enters the memo identity.
    """

    return (
        tuple(int(link) for link in features.tp_links),
        tuple(int(link) for link in features.pp_links),
        features.node_occupancy,
        features.chi,
    )


__all__ = [
    "PhysicalPlacementFeatures",
    "mismatch_chi",
    "physical_features",
    "placement_fingerprint",
]
