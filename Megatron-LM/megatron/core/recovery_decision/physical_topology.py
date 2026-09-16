# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Minimal node/rack topology used by recovery placement."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout


class LinkClass(IntEnum):
    """Ordered physical link classes, from cheapest to most expensive."""

    INTRA_NODE = 0
    CROSS_NODE = 1
    CROSS_RACK = 2


def link_class_for_nodes(
    left_node: int, right_node: int, node_to_rack: Mapping[int, int] | Sequence[int]
) -> LinkClass:
    """Classify the link between two nodes from the node-to-rack partition.

    Single source of truth for node-level link classification: accepts either
    the ``node_to_rack`` mapping or its rack-tuple form (rack per node id), so
    callers holding a precomputed rack tuple need no conversion.
    """

    if left_node == right_node:
        return LinkClass.INTRA_NODE
    if node_to_rack[left_node] == node_to_rack[right_node]:
        return LinkClass.CROSS_NODE
    return LinkClass.CROSS_RACK


def _integer_mapping(raw: Any, name: str) -> dict[int, int]:
    if isinstance(raw, list):
        return {index: value for index, value in enumerate(raw) if isinstance(value, int)}
    if isinstance(raw, Mapping):
        try:
            return {int(key): int(value) for key, value in raw.items()}
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name} must map integers to integers") from error
    raise ValueError(f"{name} must be a list or mapping")


@dataclass(frozen=True)
class PhysicalTopology:
    """Rank-to-GPU, node, and rack mapping for one recovery domain."""

    num_nodes: int
    gpus_per_node: int
    rank_to_node: Mapping[int, int]
    rank_to_local_gpu: Mapping[int, int]
    node_to_rack: Mapping[int, int]

    def __post_init__(self) -> None:
        if self.num_nodes <= 0 or self.gpus_per_node <= 0:
            raise ValueError("num_nodes and gpus_per_node must be positive")
        rank_to_node = dict(self.rank_to_node)
        rank_to_local_gpu = dict(self.rank_to_local_gpu)
        node_to_rack = dict(self.node_to_rack)
        if not rank_to_node:
            raise ValueError("rank_to_node cannot be empty")
        if set(rank_to_node) != set(rank_to_local_gpu):
            raise ValueError("rank_to_node and rank_to_local_gpu must have identical ranks")
        expected_nodes = set(range(self.num_nodes))
        if set(node_to_rack) != expected_nodes:
            raise ValueError("node_to_rack must name every node exactly once")
        if any(node not in expected_nodes for node in rank_to_node.values()):
            raise ValueError("rank_to_node contains an out-of-range node")
        if any(not 0 <= gpu < self.gpus_per_node for gpu in rank_to_local_gpu.values()):
            raise ValueError("rank_to_local_gpu contains an out-of-range local GPU")
        placements = tuple(zip(rank_to_node.values(), rank_to_local_gpu.values()))
        if len(set(placements)) != len(placements):
            raise ValueError("two ranks cannot map to the same physical GPU")
        object.__setattr__(self, "rank_to_node", rank_to_node)
        object.__setattr__(self, "rank_to_local_gpu", rank_to_local_gpu)
        object.__setattr__(self, "node_to_rack", node_to_rack)

    @classmethod
    def from_args(cls, args: Any) -> "PhysicalTopology":
        """Build topology from YAML, then environment, then a single-node fallback."""

        path = getattr(args, "recovery_physical_topology", None)
        if path:
            return cls._from_yaml(path)
        from_environment = cls._from_env()
        if from_environment is not None:
            return from_environment
        world_size = int(getattr(args, "world_size", 1))
        return cls(
            num_nodes=1,
            gpus_per_node=world_size,
            rank_to_node={rank: 0 for rank in range(world_size)},
            rank_to_local_gpu={rank: rank for rank in range(world_size)},
            node_to_rack={0: 0},
        )

    @classmethod
    def _from_yaml(cls, path: str | Path) -> "PhysicalTopology":
        with Path(path).open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
        if not isinstance(raw, Mapping):
            raise ValueError("recovery physical topology YAML must be a mapping")
        rank_to_node = _integer_mapping(raw.get("rank_to_node"), "rank_to_node")
        rank_to_local_gpu_raw = raw.get("rank_to_local_gpu")
        if rank_to_local_gpu_raw is None:
            node_offsets: dict[int, int] = {}
            rank_to_local_gpu = {}
            for rank, node in sorted(rank_to_node.items()):
                rank_to_local_gpu[rank] = node_offsets.get(node, 0)
                node_offsets[node] = rank_to_local_gpu[rank] + 1
        else:
            rank_to_local_gpu = _integer_mapping(rank_to_local_gpu_raw, "rank_to_local_gpu")
        num_nodes = int(raw.get("num_nodes", max(rank_to_node.values(), default=-1) + 1))
        gpus_per_node = int(
            raw.get("gpus_per_node", max(rank_to_local_gpu.values(), default=-1) + 1)
        )
        node_to_rack_raw = raw.get("node_to_rack", {node: 0 for node in range(num_nodes)})
        return cls(
            num_nodes=num_nodes,
            gpus_per_node=gpus_per_node,
            rank_to_node=rank_to_node,
            rank_to_local_gpu=rank_to_local_gpu,
            node_to_rack=_integer_mapping(node_to_rack_raw, "node_to_rack"),
        )

    @classmethod
    def _from_env(cls) -> "PhysicalTopology | None":
        """Read an optional complete mapping from launcher environment variables."""

        encoded = os.environ.get("MEGATRON_RECOVERY_PHYSICAL_TOPOLOGY")
        if encoded:
            try:
                raw = json.loads(encoded)
            except json.JSONDecodeError as error:
                raise ValueError("MEGATRON_RECOVERY_PHYSICAL_TOPOLOGY must be JSON") from error
            if not isinstance(raw, Mapping):
                raise ValueError("MEGATRON_RECOVERY_PHYSICAL_TOPOLOGY must encode a mapping")
            rank_to_node = _integer_mapping(raw.get("rank_to_node"), "rank_to_node")
            rank_to_gpu = _integer_mapping(raw.get("rank_to_local_gpu"), "rank_to_local_gpu")
            num_nodes = int(raw.get("num_nodes", max(rank_to_node.values(), default=-1) + 1))
            return cls(
                num_nodes=num_nodes,
                gpus_per_node=int(raw.get("gpus_per_node", max(rank_to_gpu.values()) + 1)),
                rank_to_node=rank_to_node,
                rank_to_local_gpu=rank_to_gpu,
                node_to_rack=_integer_mapping(
                    raw.get("node_to_rack", {node: 0 for node in range(num_nodes)}), "node_to_rack"
                ),
            )
        world_size_text = os.environ.get("WORLD_SIZE")
        local_world_size_text = os.environ.get("LOCAL_WORLD_SIZE")
        if world_size_text is None or local_world_size_text is None:
            return None
        world_size = int(world_size_text)
        local_world_size = int(local_world_size_text)
        if world_size <= 0 or local_world_size <= 0 or world_size % local_world_size:
            return None
        num_nodes = world_size // local_world_size
        return cls(
            num_nodes=num_nodes,
            gpus_per_node=local_world_size,
            rank_to_node={rank: rank // local_world_size for rank in range(world_size)},
            rank_to_local_gpu={rank: rank % local_world_size for rank in range(world_size)},
            node_to_rack={node: 0 for node in range(num_nodes)},
        )

    @property
    def ranks(self) -> tuple[int, ...]:
        """Return all mapped logical ranks."""

        return tuple(sorted(self.rank_to_node))

    def node_of(self, rank: int) -> int:
        """Return the physical node for ``rank``."""

        try:
            return self.rank_to_node[rank]
        except KeyError as error:
            raise ValueError(f"rank {rank} is absent from physical topology") from error

    def local_gpu_of(self, rank: int) -> int:
        """Return the node-local GPU index for ``rank``."""

        try:
            return self.rank_to_local_gpu[rank]
        except KeyError as error:
            raise ValueError(f"rank {rank} is absent from physical topology") from error

    def rack_of(self, rank: int) -> int:
        """Return the rack for ``rank``."""

        return self.node_to_rack[self.node_of(rank)]

    def link_class(self, left_rank: int, right_rank: int) -> LinkClass:
        """Classify the physical link between two ranks."""

        return link_class_for_nodes(
            self.node_of(left_rank), self.node_of(right_rank), self.node_to_rack
        )

    def link_class_for_group(self, ranks: tuple[int, ...]) -> LinkClass:
        """Return the slowest pairwise link used by a rank group."""

        if not ranks:
            raise ValueError("rank group cannot be empty")
        return max(
            (
                self.link_class(left, right)
                for index, left in enumerate(ranks)
                for right in ranks[index + 1 :]
            ),
            default=LinkClass.INTRA_NODE,
        )

    def validate_against_layout(self, layout: NonuniformParallelLayout) -> None:
        """Assert that every active layout rank has a physical placement."""

        missing = set(layout.active_ranks) - set(self.rank_to_node)
        if missing:
            raise ValueError(f"layout ranks are absent from physical topology: {sorted(missing)}")


def reachable_link_classes(topology: "PhysicalTopology") -> frozenset[LinkClass]:
    """Every link class any rank group can span under ``topology``.

    A group's class is the slowest pairwise link of its members, so the set of
    achievable group classes is exactly {INTRA_NODE} (single-rank and
    same-node groups) unioned with the pairwise classes across distinct
    nodes. Single source of truth for bound-side consumers that must name
    every class the placement could assign (they floor the worst case over
    this set; a class outside it cannot occur and must not tighten them).
    """

    classes = {LinkClass.INTRA_NODE}
    nodes = sorted(topology.node_to_rack)
    for index, left in enumerate(nodes):
        for right in nodes[index + 1 :]:
            classes.add(link_class_for_nodes(left, right, topology.node_to_rack))
    return frozenset(classes)


__all__ = [
    "LinkClass",
    "PhysicalTopology",
    "link_class_for_nodes",
    "reachable_link_classes",
]
