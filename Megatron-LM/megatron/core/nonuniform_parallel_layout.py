# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Pure layout, topology, and semantic-identity models for nonuniform parallelism."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import lcm
from pathlib import Path
from typing import Any

import yaml

from megatron.core.parallel_state import default_embedding_ranks, default_position_embedding_ranks
from megatron.core.transformer.enums import LayerType


@dataclass(frozen=True)
class LogicalPipelineGroup:
    """A minimal rank/size-only PP group view."""

    pipeline_rank: int
    pipeline_size: int
    pipeline_ranks: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.pipeline_ranks:
            object.__setattr__(self, "pipeline_ranks", tuple(range(self.pipeline_size)))
        if len(self.pipeline_ranks) != self.pipeline_size:
            raise ValueError(
                f"pipeline_ranks length ({len(self.pipeline_ranks)}) must match "
                f"pipeline_size ({self.pipeline_size})"
            )

    def rank(self) -> int:
        """Return the replica-local pipeline rank."""

        return self.pipeline_rank

    def size(self) -> int:
        """Return the replica-local pipeline size."""

        return self.pipeline_size

    def ranks(self) -> tuple[int, ...]:
        """Return the logical ranks in pipeline order."""

        return self.pipeline_ranks


@dataclass(frozen=True)
class ReplicaStage:
    """One replica-local pipeline stage in a v2 nonuniform parallel layout."""

    local_stage_id: int
    layer_start: int
    layer_end: int
    tp_size: int
    tp_ranks: tuple[int, ...] = ()
    leader_rank: int = -1

    def __post_init__(self) -> None:
        if self.local_stage_id < 0:
            raise ValueError(f"local_stage_id must be non-negative, got {self.local_stage_id}")
        if self.layer_start < 0:
            raise ValueError(f"layer_start must be non-negative, got {self.layer_start}")
        if self.layer_end <= self.layer_start:
            raise ValueError(
                f"layer_end ({self.layer_end}) must be greater than layer_start "
                f"({self.layer_start}) for stage {self.local_stage_id}"
            )
        if self.tp_size <= 0:
            raise ValueError(f"tp_size must be positive, got {self.tp_size}")
        if self.tp_ranks:
            if len(self.tp_ranks) != self.tp_size:
                raise ValueError(
                    f"stage {self.local_stage_id} has {len(self.tp_ranks)} ranks but "
                    f"tp_size is {self.tp_size}"
                )
            if self.leader_rank != self.tp_ranks[0]:
                raise ValueError(
                    f"stage {self.local_stage_id} leader_rank must be the first TP rank"
                )
        elif self.leader_rank != -1:
            raise ValueError("leader_rank cannot be set without tp_ranks")

    @property
    def num_layers(self) -> int:
        """Number of decoder layers covered by this stage."""

        return self.layer_end - self.layer_start

    @property
    def layers(self) -> tuple[int, int]:
        """Return the schema-level half-open layer interval."""

        return (self.layer_start, self.layer_end)


@dataclass(frozen=True)
class ReplicaPlan:
    """One replica's pipeline plan, ranks, and microbatch count."""

    replica_id: int
    stages: tuple[ReplicaStage, ...]
    num_microbatches: int
    ranks: tuple[int, ...] = ()
    pipeline_leaders: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.replica_id < 0:
            raise ValueError(f"replica_id must be non-negative, got {self.replica_id}")
        if self.num_microbatches <= 0:
            raise ValueError(
                f"replica {self.replica_id} num_microbatches must be positive, "
                f"got {self.num_microbatches}"
            )
        if not self.stages:
            raise ValueError(f"replica {self.replica_id} must contain at least one stage")
        expected_start = 0
        for expected_stage_id, stage in enumerate(self.stages):
            if stage.local_stage_id != expected_stage_id:
                raise ValueError(
                    f"replica {self.replica_id} stages must be ordered by contiguous "
                    f"local_stage_id values; expected {expected_stage_id}, "
                    f"got {stage.local_stage_id}"
                )
            if stage.layer_start != expected_start:
                raise ValueError(
                    f"replica {self.replica_id} layer intervals must be contiguous and "
                    f"start at 0; stage {stage.local_stage_id} starts at "
                    f"{stage.layer_start}, expected {expected_start}"
                )
            expected_start = stage.layer_end
        if self.ranks:
            expected_ranks = tuple(rank for stage in self.stages for rank in stage.tp_ranks)
            if self.ranks != expected_ranks:
                raise ValueError(
                    f"replica {self.replica_id} ranks must match stage tp_ranks in order"
                )
        if self.pipeline_leaders:
            expected_leaders = tuple(stage.leader_rank for stage in self.stages)
            if self.pipeline_leaders != expected_leaders:
                raise ValueError(
                    f"replica {self.replica_id} pipeline_leaders must match stage leaders"
                )

    @property
    def local_pp_size(self) -> int:
        """Return this replica's pipeline size."""

        return len(self.stages)

    @property
    def num_layers(self) -> int:
        """Return the number of decoder layers in this replica."""

        return self.stages[-1].layer_end

    @property
    def rank_chain(self) -> tuple[tuple[int, ...], ...]:
        """Return stage TP groups in pipeline order."""

        return tuple(stage.tp_ranks for stage in self.stages)

    def stage_for_interval(self, layer_start: int, layer_end: int) -> ReplicaStage:
        """Return the unique stage that owns a half-open decoder layer interval."""

        for stage in self.stages:
            if stage.layer_start <= layer_start and layer_end <= stage.layer_end:
                return stage
        raise ValueError(
            f"replica {self.replica_id} has no stage covering layer interval "
            f"[{layer_start}, {layer_end})"
        )


@dataclass(frozen=True)
class ReplicaMicrobatchPlan:
    """Sample counts assigned to one replica in one global step."""

    local_num_microbatches: int
    local_num_samples: int
    global_num_samples: int
    global_sample_offset: int

    def __post_init__(self) -> None:
        if self.local_num_microbatches <= 0:
            raise ValueError("local_num_microbatches must be positive")
        if self.local_num_samples <= 0:
            raise ValueError("local_num_samples must be positive")
        if self.global_num_samples <= 0:
            raise ValueError("global_num_samples must be positive")
        if self.global_sample_offset < 0:
            raise ValueError("global_sample_offset must be non-negative")


@dataclass(frozen=True, order=True)
class ParameterSemanticId:
    """Stable identity for one logical dense GPT parameter."""

    component: str
    layer_id: int | None
    parameter_path: str

    def __post_init__(self) -> None:
        allowed_components = {"embedding", "decoder", "final_norm", "output"}
        if self.component not in allowed_components:
            raise ValueError(
                f"component must be one of {sorted(allowed_components)}, got {self.component}"
            )
        if self.component == "decoder":
            if self.layer_id is None or self.layer_id < 0:
                raise ValueError("decoder semantic ids require a non-negative layer_id")
        elif self.layer_id is not None:
            raise ValueError(f"{self.component} semantic ids must not set layer_id")
        if not self.parameter_path:
            raise ValueError("parameter_path cannot be empty")


def semantic_id_for_dense_gpt_parameter_name(
    name: str, *, decoder_layer_offset: int = 0
) -> ParameterSemanticId | None:
    """Map a dense GPT module parameter name to its global semantic identity."""

    while name.startswith("module."):
        name = name.removeprefix("module.")
    if name.startswith("embedding."):
        return ParameterSemanticId("embedding", None, name.removeprefix("embedding."))
    if name.startswith("output_layer."):
        return ParameterSemanticId("output", None, name.removeprefix("output_layer."))
    if name.startswith("decoder.final_layernorm."):
        return ParameterSemanticId(
            "final_norm", None, name.removeprefix("decoder.final_layernorm.")
        )
    if name.startswith("decoder.layers."):
        parts = name.split(".")
        if len(parts) < 4:
            raise ValueError(f"unexpected decoder parameter name: {name}")
        return ParameterSemanticId(
            "decoder", decoder_layer_offset + int(parts[2]), ".".join(parts[3:])
        )
    return None


@dataclass(frozen=True)
class StageRank:
    """One rank's place in the nonuniform parallel topology."""

    global_rank: int
    replica_id: int
    stage_id: int
    tp_rank: int
    local_tp_size: int
    local_pp_size: int
    num_microbatches: int


@dataclass(frozen=True)
class StageBoundaryLink:
    """Leader-to-leader pipeline boundary metadata for one replica."""

    replica_id: int
    src_stage_id: int
    dst_stage_id: int
    sender_rank: int
    receiver_rank: int
    sender_tp_group: tuple[int, ...]
    receiver_tp_group: tuple[int, ...]


@dataclass(frozen=True)
class RankTopologyMetadata:
    """Topology view derived for one concrete global rank."""

    stage_rank: StageRank
    stage_interval_idx: int
    layer_start: int | None
    layer_end: int | None
    tp_group: tuple[int, ...]
    pp_chain: tuple[tuple[int, ...], ...]
    replica_ranks: tuple[int, ...]
    stage_family_groups: tuple[tuple[int, ...], ...]
    stage_leader_ranks: tuple[int, ...]
    embedding_group: tuple[int, ...]
    position_embedding_group: tuple[int, ...]


@dataclass(frozen=True)
class NonuniformParallelTopology:
    """Derived topology metadata for one nonuniform parallel layout."""

    layout: "NonuniformParallelLayout"
    tp_groups: tuple[tuple[int, ...], ...]
    pp_chains: tuple[tuple[tuple[int, ...], ...], ...]
    stage_family_groups: tuple[tuple[tuple[int, ...], ...], ...]
    stage_tp_zero_groups: tuple[tuple[int, ...], ...]
    sync_interval_rank_groups: tuple[tuple[tuple[int, ...], ...], ...]
    embedding_groups: tuple[tuple[int, ...], ...]
    position_embedding_groups: tuple[tuple[int, ...], ...]
    stage_boundary_links: tuple[StageBoundaryLink, ...]

    def metadata_for_rank(self, global_rank: int) -> RankTopologyMetadata:
        """Return rank-local runtime metadata derived from this topology."""

        stage_rank = self.layout.stage_rank(global_rank)
        replica = self.layout.get_replica(stage_rank.replica_id)
        replica_stage = replica.stages[stage_rank.stage_id]
        replica_index = self.layout.replica_index(stage_rank.replica_id)
        pp_chain = self.pp_chains[replica_index]
        stage_interval_idx = self.layout.interval_index_for_stage(
            stage_rank.replica_id, stage_rank.stage_id
        )
        return RankTopologyMetadata(
            stage_rank=stage_rank,
            stage_interval_idx=stage_interval_idx,
            layer_start=replica_stage.layer_start,
            layer_end=replica_stage.layer_end,
            tp_group=pp_chain[stage_rank.stage_id],
            pp_chain=pp_chain,
            replica_ranks=tuple(rank for stage_group in pp_chain for rank in stage_group),
            stage_family_groups=self.stage_family_groups[stage_interval_idx],
            stage_leader_ranks=tuple(stage_group[0] for stage_group in pp_chain),
            embedding_group=self.embedding_groups[replica_index],
            position_embedding_group=self.position_embedding_groups[replica_index],
        )


@dataclass(frozen=True)
class NonuniformParallelLayout:
    """Explicit dense GPT nonuniform parallel v2 layout."""

    replicas: tuple[ReplicaPlan, ...]

    def __post_init__(self) -> None:
        if not self.replicas:
            raise ValueError("layout must contain at least one replica")
        expected_num_layers = self.replicas[0].num_layers
        seen_replica_ids: set[int] = set()
        seen_ranks: set[int] = set()
        for replica in self.replicas:
            if replica.replica_id in seen_replica_ids:
                raise ValueError(
                    f"duplicate replica_id {replica.replica_id} in nonuniform parallel layout"
                )
            seen_replica_ids.add(replica.replica_id)
            if replica.num_layers != expected_num_layers:
                raise ValueError(
                    "all replicas must cover the same number of decoder layers; "
                    f"expected {expected_num_layers}, got {replica.num_layers} in "
                    f"replica {replica.replica_id}"
                )
            for rank in replica.ranks:
                if rank in seen_ranks:
                    raise ValueError(f"duplicate rank {rank} in nonuniform parallel layout")
                seen_ranks.add(rank)

    @classmethod
    def from_file(cls, path: str | Path) -> "NonuniformParallelLayout":
        """Load a v2 layout from a YAML file."""

        path = Path(path)
        with path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
        return cls.from_dict(raw, source=str(path))

    @classmethod
    def from_dict(
        cls, raw: dict[str, Any] | None, *, source: str = "<dict>"
    ) -> "NonuniformParallelLayout":
        """Parse and validate a v2 layout mapping."""

        if not isinstance(raw, dict):
            raise ValueError(f"nonuniform parallel layout {source} must be a mapping")
        raw_version = raw.get("version")
        if raw_version != 2:
            raise ValueError(
                f"nonuniform parallel layout {source} requires version: 2, got {raw_version}"
            )
        if "global_num_stages" in raw:
            raise ValueError(f"nonuniform parallel layout {source} v2 rejects global_num_stages")
        raw_top_level_stages = raw.get("stages")
        if raw_top_level_stages is not None:
            raise ValueError(f"nonuniform parallel layout {source} v2 rejects top-level stages")
        raw_replicas = raw.get("replicas")
        if not isinstance(raw_replicas, list) or not raw_replicas:
            raise ValueError(
                f"nonuniform parallel layout {source} must contain a non-empty 'replicas' list"
            )
        replicas: list[ReplicaPlan] = []
        expected_num_layers: int | None = None
        for idx, replica in enumerate(raw_replicas):
            if not isinstance(replica, dict):
                raise ValueError(f"replicas[{idx}] in {source} must be a mapping")
            raw_replica_id = replica.get("replica_id", idx)
            if not isinstance(raw_replica_id, int):
                raise ValueError(f"replicas[{idx}].replica_id in {source} must be an integer")
            if raw_replica_id < 0:
                raise ValueError(f"replicas[{idx}].replica_id in {source} must be non-negative")
            if "stage_tp_sizes" in replica:
                raise ValueError(f"replicas[{idx}] in {source} v2 rejects stage_tp_sizes")
            raw_num_microbatches = replica.get("num_microbatches")
            if not isinstance(raw_num_microbatches, int) or raw_num_microbatches <= 0:
                raise ValueError(
                    f"replicas[{idx}].num_microbatches in {source} must be a positive integer"
                )
            raw_stages = replica.get("stages")
            if not isinstance(raw_stages, list) or not raw_stages:
                raise ValueError(
                    f"replicas[{idx}] in {source} must contain a non-empty stages list"
                )
            stages: list[ReplicaStage] = []
            for stage_idx, raw_stage in enumerate(raw_stages):
                if isinstance(raw_stage, int):
                    raise ValueError(
                        f"replicas[{idx}].stages[{stage_idx}] in {source} must be a mapping, "
                        "not an integer"
                    )
                if not isinstance(raw_stage, dict):
                    raise ValueError(
                        f"replicas[{idx}].stages[{stage_idx}] in {source} must be a mapping"
                    )
                raw_layers = raw_stage.get("layers")
                if (
                    not isinstance(raw_layers, list)
                    or len(raw_layers) != 2
                    or not all(isinstance(value, int) for value in raw_layers)
                ):
                    raise ValueError(
                        f"replicas[{idx}].stages[{stage_idx}].layers in {source} "
                        "must be [layer_start, layer_end]"
                    )
                raw_tp_size = raw_stage.get("tp_size")
                if not isinstance(raw_tp_size, int) or raw_tp_size <= 0:
                    raise ValueError(
                        f"replicas[{idx}].stages[{stage_idx}].tp_size in {source} "
                        "must be a positive integer"
                    )
                raw_ranks = raw_stage.get("ranks")
                if not isinstance(raw_ranks, list):
                    raise ValueError(
                        f"replicas[{idx}].stages[{stage_idx}].ranks in {source} " "must be a list"
                    )
                if len(raw_ranks) != raw_tp_size:
                    raise ValueError(
                        f"replicas[{idx}].stages[{stage_idx}].ranks in {source} "
                        f"has length {len(raw_ranks)} but tp_size is {raw_tp_size}"
                    )
                if not all(isinstance(rank, int) for rank in raw_ranks):
                    raise ValueError(
                        f"replicas[{idx}].stages[{stage_idx}].ranks in {source} "
                        "must contain only integers"
                    )
                if any(rank < 0 for rank in raw_ranks):
                    raise ValueError(
                        f"replicas[{idx}].stages[{stage_idx}].ranks in {source} "
                        "must contain only non-negative integers"
                    )
                tp_ranks = tuple(raw_ranks)
                stages.append(
                    ReplicaStage(
                        local_stage_id=stage_idx,
                        layer_start=raw_layers[0],
                        layer_end=raw_layers[1],
                        tp_size=raw_tp_size,
                        tp_ranks=tp_ranks,
                        leader_rank=tp_ranks[0],
                    )
                )
            replica_plan = ReplicaPlan(
                replica_id=raw_replica_id,
                stages=tuple(stages),
                num_microbatches=raw_num_microbatches,
                ranks=tuple(rank for stage in stages for rank in stage.tp_ranks),
                pipeline_leaders=tuple(stage.leader_rank for stage in stages),
            )
            if expected_num_layers is None:
                expected_num_layers = replica_plan.num_layers
            elif replica_plan.num_layers != expected_num_layers:
                raise ValueError(
                    f"replicas[{idx}] in {source} covers {replica_plan.num_layers} "
                    f"decoder layers, expected {expected_num_layers}"
                )
            replicas.append(replica_plan)
        return cls(replicas=tuple(replicas))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the layout to its exact v2 mapping (``from_dict``'s inverse).

        The rank binding is part of the identity — a REALIZED layout (argmax
        shape bound to the surviving ranks' original labels) cannot be
        re-derived from its structure, so the mapping carries ``ranks``
        verbatim and ``from_dict`` rebuilds the layout bit-for-bit.
        """

        return {
            "version": 2,
            "replicas": [
                {
                    "replica_id": replica.replica_id,
                    "num_microbatches": replica.num_microbatches,
                    "stages": [
                        {
                            "layers": [stage.layer_start, stage.layer_end],
                            "tp_size": stage.tp_size,
                            "ranks": list(stage.tp_ranks),
                        }
                        for stage in replica.stages
                    ],
                }
                for replica in self.replicas
            ],
        }

    @property
    def pp_size(self) -> int:
        """Maximum replica-local pipeline size.

        Legacy callers need a scalar. Rank-local code should prefer
        ``ReplicaPlan.local_pp_size`` or ``StageRank.local_pp_size``.
        """

        return max(replica.local_pp_size for replica in self.replicas)

    @property
    def dp_size(self) -> int:
        """Return the number of replicas."""

        return len(self.replicas)

    @property
    def active_ranks(self) -> tuple[int, ...]:
        """Return all active logical ranks in layout order."""

        return tuple(rank for replica in self.replicas for rank in replica.ranks)

    @property
    def num_active_ranks(self) -> int:
        """Return the number of active logical ranks."""

        return len(self.active_ranks)

    @property
    def max_rank(self) -> int:
        """Return the largest active logical rank."""

        return max(self.active_ranks)

    @property
    def max_local_tp_size(self) -> int:
        """Return the largest stage-local TP degree."""

        return max(stage.tp_size for replica in self.replicas for stage in replica.stages)

    @property
    def local_tp_lcm(self) -> int:
        """LCM of every local TP degree used by the layout."""

        return lcm(*(stage.tp_size for replica in self.replicas for stage in replica.stages))

    @property
    def total_num_microbatches(self) -> int:
        """Return the global number of microbatches across replicas."""

        return sum(replica.num_microbatches for replica in self.replicas)

    def microbatch_plan(self, replica_id: int, micro_batch_size: int) -> ReplicaMicrobatchPlan:
        """Return the fixed sample assignment for one replica and global step."""

        self._validate_replica_id(replica_id)
        if micro_batch_size <= 0:
            raise ValueError(f"micro_batch_size must be positive, got {micro_batch_size}")
        replica_index = self.replica_index(replica_id)
        replica = self.replicas[replica_index]
        return ReplicaMicrobatchPlan(
            local_num_microbatches=replica.num_microbatches,
            local_num_samples=micro_batch_size * replica.num_microbatches,
            global_num_samples=micro_batch_size * self.total_num_microbatches,
            global_sample_offset=micro_batch_size
            * sum(prior.num_microbatches for prior in self.replicas[:replica_index]),
        )

    @property
    def num_layers(self) -> int | None:
        """Return the common decoder-layer count."""

        return self.replicas[0].num_layers

    @property
    def is_uniform(self) -> bool:
        """Return whether every replica has the same layout and microbatch count."""

        baseline = tuple((stage.layers, stage.tp_size) for stage in self.replicas[0].stages)
        baseline_microbatches = self.replicas[0].num_microbatches
        return all(
            tuple((stage.layers, stage.tp_size) for stage in replica.stages) == baseline
            and replica.num_microbatches == baseline_microbatches
            for replica in self.replicas[1:]
        )

    @property
    def uniform_tensor_model_parallel_size(self) -> int:
        """Return the common TP degree for a uniform layout."""

        if not self.is_uniform:
            raise ValueError("layout is nonuniform; no single tensor-model-parallel size exists")
        tp_sizes = {stage.tp_size for stage in self.replicas[0].stages}
        if len(tp_sizes) != 1:
            raise ValueError("layout is nonuniform; no single tensor-model-parallel size exists")
        return next(iter(tp_sizes))

    @property
    def stage_local_tp_sizes(self) -> tuple[tuple[int, ...], ...]:
        """Return replica TP degrees for each minimal layer interval."""

        boundaries = self.layer_boundaries()
        intervals = tuple(zip(boundaries, boundaries[1:]))
        return tuple(
            tuple(
                replica.stage_for_interval(layer_start, layer_end).tp_size
                for replica in self.replicas
            )
            for layer_start, layer_end in intervals
        )

    def layer_boundaries(self) -> tuple[int, ...]:
        """Return all minimal decoder-layer interval boundaries."""

        boundaries = {0, self.num_layers}
        for replica in self.replicas:
            for stage in replica.stages:
                boundaries.add(stage.layer_start)
                boundaries.add(stage.layer_end)
        return tuple(sorted(boundaries))

    def interval_index_for_stage(self, replica_id: int, stage_id: int) -> int:
        """Return the first minimal global layer interval owned by a replica stage."""

        self._validate_replica_id(replica_id)
        replica = self.get_replica(replica_id)
        if not 0 <= stage_id < replica.local_pp_size:
            raise ValueError(
                f"stage_id must be in [0, {replica.local_pp_size}) for replica "
                f"{replica_id}, got {stage_id}"
            )
        stage = replica.stages[stage_id]
        intervals = tuple(zip(self.layer_boundaries(), self.layer_boundaries()[1:]))
        for interval_idx, (layer_start, layer_end) in enumerate(intervals):
            if stage.layer_start <= layer_start and layer_end <= stage.layer_end:
                return interval_idx
        raise RuntimeError(
            f"stage {stage_id} in replica {replica_id} does not own any layer interval"
        )

    def interval_index_for_layer(self, layer_id: int) -> int:
        """Return the minimal global layer interval containing one decoder layer."""

        if not 0 <= layer_id < self.num_layers:
            raise ValueError(f"layer_id must be in [0, {self.num_layers}), got {layer_id}")
        intervals = tuple(zip(self.layer_boundaries(), self.layer_boundaries()[1:]))
        for interval_idx, (layer_start, layer_end) in enumerate(intervals):
            if layer_start <= layer_id < layer_end:
                return interval_idx
        raise RuntimeError(f"layer {layer_id} was not covered by any nonuniform parallel interval")

    def iter_stage_ranks(self) -> tuple[StageRank, ...]:
        """Return rank metadata for every active stage rank."""

        ranks: list[StageRank] = []
        for replica in self.replicas:
            for stage in replica.stages:
                for tp_rank, global_rank in enumerate(stage.tp_ranks):
                    ranks.append(
                        StageRank(
                            global_rank=global_rank,
                            replica_id=replica.replica_id,
                            stage_id=stage.local_stage_id,
                            tp_rank=tp_rank,
                            local_tp_size=stage.tp_size,
                            local_pp_size=replica.local_pp_size,
                            num_microbatches=replica.num_microbatches,
                        )
                    )
        return tuple(ranks)

    def stage_rank(self, global_rank: int) -> StageRank:
        """Look up one rank's layout coordinates."""

        for stage_rank in self.iter_stage_ranks():
            if stage_rank.global_rank == global_rank:
                return stage_rank
        raise ValueError(
            f"global rank {global_rank} was not found in the nonuniform parallel layout"
        )

    def replica_ranks(self, replica_id: int) -> tuple[int, ...]:
        """Return every global rank that belongs to one replica."""

        self._validate_replica_id(replica_id)
        return self.get_replica(replica_id).ranks

    def stage_family_ranks(self, layer_start: int, layer_end: int) -> tuple[tuple[int, ...], ...]:
        """Return owner TP groups for one minimal global layer interval."""

        members: list[tuple[int, ...]] = []
        for replica in self.replicas:
            members.append(replica.stage_for_interval(layer_start, layer_end).tp_ranks)
        return tuple(members)

    def stage_pipeline_ranks(self, replica_id: int) -> tuple[tuple[int, ...], ...]:
        """Return stage TP groups for one replica."""

        self._validate_replica_id(replica_id)
        return self.get_replica(replica_id).rank_chain

    def embedding_ranks(self, replica_id: int, *, untied_embeddings: bool) -> tuple[int, ...]:
        """Return embedding-owner leaders for one replica."""

        pp_groups = self.stage_pipeline_ranks(replica_id)
        pp_leaders = [group[0] for group in pp_groups]
        ranks = [pp_leaders[0]]
        if len(pp_leaders) > 1 and not untied_embeddings:
            ranks.extend(default_embedding_ranks(pp_leaders)[1:])
        return tuple(sorted(set(ranks)))

    def position_embedding_ranks(self, replica_id: int) -> tuple[int, ...]:
        """Return position-embedding-owner leaders for one replica."""

        pp_groups = self.stage_pipeline_ranks(replica_id)
        pp_leaders = [group[0] for group in pp_groups]
        return tuple(default_position_embedding_ranks(pp_leaders))

    def summary(self) -> str:
        """Return a compact human-readable layout summary."""

        replica_specs = []
        for replica in self.replicas:
            stages = ",".join(
                f"{stage.layer_start}:{stage.layer_end}x{stage.tp_size}" for stage in replica.stages
            )
            replica_specs.append(f"mb={replica.num_microbatches}[{stages}]")
        summary = (
            f"replicas={len(self.replicas)} "
            f"max_pp={self.pp_size} "
            f"active_ranks={self.num_active_ranks} "
            f"max_rank={self.max_rank} "
            f"layout={';'.join(replica_specs)}"
        )
        boundaries = ",".join(str(boundary) for boundary in self.layer_boundaries())
        summary += f" boundaries={boundaries}"
        return summary

    def pipeline_model_parallel_layout(self, replica_id: int = 0) -> list[list[LayerType]]:
        """Build a Megatron PP layer layout for one replica.

        nonuniform parallel v2 supports mixed PP degrees. The returned layout is only a bootstrap
        compatibility view for a rank-local runtime path.
        """

        self._validate_replica_id(replica_id)
        replica = self.get_replica(replica_id)
        layout: list[list[LayerType]] = []
        for stage_id, stage in enumerate(replica.stages):
            stage_layers: list[LayerType] = []
            if stage_id == 0:
                stage_layers.append(LayerType.embedding)
            stage_layers.extend([LayerType.decoder] * stage.num_layers)
            if stage_id == replica.local_pp_size - 1:
                stage_layers.append(LayerType.loss)
            layout.append(stage_layers)
        return layout

    def validate_stage_local_model_dims(
        self,
        *,
        hidden_size: int | None,
        num_attention_heads: int | None,
        ffn_hidden_size: int | None,
        num_query_groups: int | None = None,
        padded_vocab_size: int | None = None,
    ) -> None:
        """Validate stage-local divisibility constraints required by TP sharding."""

        checks = (
            ("hidden_size", hidden_size),
            ("num_attention_heads", num_attention_heads),
            ("ffn_hidden_size", ffn_hidden_size),
            ("num_query_groups", num_query_groups),
            ("padded_vocab_size", padded_vocab_size),
        )
        for replica in self.replicas:
            for stage in replica.stages:
                local_tp_size = stage.tp_size
                for field_name, value in checks:
                    if value is None:
                        continue
                    if value % local_tp_size != 0:
                        raise ValueError(
                            f"{field_name} ({value}) must be divisible by replica "
                            f"{replica.replica_id} stage {stage.local_stage_id} local TP "
                            f"size {local_tp_size}"
                        )

    def build_topology(self, *, untied_embeddings: bool) -> NonuniformParallelTopology:
        """Build rank-group metadata from the explicit layout."""

        pp_chains = tuple(
            self.stage_pipeline_ranks(replica.replica_id) for replica in self.replicas
        )
        tp_groups = tuple(group for chain in pp_chains for group in chain)
        boundaries = self.layer_boundaries()
        intervals = tuple(zip(boundaries, boundaries[1:]))
        stage_family_groups = tuple(
            self.stage_family_ranks(layer_start, layer_end) for layer_start, layer_end in intervals
        )
        stage_tp_zero_groups = tuple(
            tuple(group[0] for group in family_groups) for family_groups in stage_family_groups
        )
        sync_interval_rank_groups = []
        for family_groups in stage_family_groups:
            sync_degree = min(len(group) for group in family_groups)
            sync_interval_rank_groups.append(
                tuple(
                    tuple(group[sync_rank] for group in family_groups)
                    for sync_rank in range(sync_degree)
                )
            )
        embedding_groups = tuple(
            self.embedding_ranks(replica.replica_id, untied_embeddings=untied_embeddings)
            for replica in self.replicas
        )
        position_embedding_groups = tuple(
            self.position_embedding_ranks(replica.replica_id) for replica in self.replicas
        )
        stage_boundary_links: list[StageBoundaryLink] = []
        for replica, chain in zip(self.replicas, pp_chains):
            for stage_id in range(len(chain) - 1):
                src_group = chain[stage_id]
                dst_group = chain[stage_id + 1]
                stage_boundary_links.append(
                    StageBoundaryLink(
                        replica_id=replica.replica_id,
                        src_stage_id=stage_id,
                        dst_stage_id=stage_id + 1,
                        sender_rank=src_group[0],
                        receiver_rank=dst_group[0],
                        sender_tp_group=src_group,
                        receiver_tp_group=dst_group,
                    )
                )
        return NonuniformParallelTopology(
            layout=self,
            tp_groups=tp_groups,
            pp_chains=pp_chains,
            stage_family_groups=stage_family_groups,
            stage_tp_zero_groups=stage_tp_zero_groups,
            sync_interval_rank_groups=tuple(sync_interval_rank_groups),
            embedding_groups=embedding_groups,
            position_embedding_groups=position_embedding_groups,
            stage_boundary_links=tuple(stage_boundary_links),
        )

    def _validate_replica_id(self, replica_id: int) -> None:
        if replica_id not in self.replica_ids:
            raise ValueError(
                f"replica_id {replica_id} is not active in this nonuniform parallel layout; "
                f"active replica_ids are {self.replica_ids}"
            )

    @property
    def replica_ids(self) -> tuple[int, ...]:
        """Stable replica IDs in layout order."""

        return tuple(replica.replica_id for replica in self.replicas)

    def has_replica_id(self, replica_id: int) -> bool:
        """Return whether a stable replica ID is active."""

        return replica_id in self.replica_ids

    def replica_index(self, replica_id: int) -> int:
        """Return the layout-order index for a stable replica ID."""

        for idx, replica in enumerate(self.replicas):
            if replica.replica_id == replica_id:
                return idx
        raise ValueError(
            f"replica_id {replica_id} is not active in this nonuniform parallel layout; "
            f"active replica_ids are {self.replica_ids}"
        )

    def get_replica(self, replica_id: int) -> ReplicaPlan:
        """Return the plan for a stable replica ID."""

        return self.replicas[self.replica_index(replica_id)]


def stage_local_model_dims(args: Any) -> dict[str, int | None]:
    """Stage-local model-dimension kwargs for ``validate_stage_local_model_dims``.

    The single definition of the args-to-dims mapping shared by the training
    argument validator, the recovery compiler, and the online recovery step.
    ``num_query_groups`` participates only under group-query attention; every
    missing dimension reads as ``None``, which the validator skips.
    """

    return {
        "hidden_size": getattr(args, "hidden_size", None),
        "num_attention_heads": getattr(args, "num_attention_heads", None),
        "ffn_hidden_size": getattr(args, "ffn_hidden_size", None),
        "num_query_groups": (
            getattr(args, "num_query_groups", None)
            if getattr(args, "group_query_attention", False)
            else None
        ),
        "padded_vocab_size": getattr(args, "padded_vocab_size", None),
    }


def rank_ownership(
    layout: NonuniformParallelLayout, global_rank: int
) -> tuple[int, int, int, int]:
    """Return the logical ownership key ``(layer_start, layer_end, tp_size, tp_index)`` of a rank.

    Two ranks with equal ownership hold the same reduced parameter shards; a change in this key is
    exactly the condition under which a rank's local state must be migrated or rebuilt. The TP
    group position is part of the key: the same layer range and TP size at another position is a
    different shard. The key is replica-id agnostic: data-parallel replicas are homogeneous, so a
    rank that keeps its layer range, TP size and TP position while moving to a different replica
    already holds the correct shards.
    """

    return rank_ownership_index(layout)[global_rank]


def rank_ownership_index(
    layout: NonuniformParallelLayout,
) -> dict[int, tuple[int, int, int, int]]:
    """Return ``{global_rank: rank_ownership(layout, rank)}`` for every active rank.

    The single definition of the ownership key: one pass over the stages
    (``stage_rank`` is a linear scan, so building the index per rank would be
    quadratic — this is the placement context's hot primitive).
    """

    return {
        rank: (stage.layer_start, stage.layer_end, stage.tp_size, tp_index)
        for replica in layout.replicas
        for stage in replica.stages
        for tp_index, rank in enumerate(stage.tp_ranks)
    }


def cross_node_tp_group_count(layout: NonuniformParallelLayout, ranks_per_node: int) -> int:
    """Number of stages whose TP ranks span more than one node (``rank // ranks_per_node``)."""

    return sum(
        1
        for replica in layout.replicas
        for stage in replica.stages
        if len({rank // ranks_per_node for rank in stage.tp_ranks}) > 1
    )


def rebuild_target_replica_ids(
    source: NonuniformParallelLayout, target: NonuniformParallelLayout
) -> frozenset[int]:
    """Target replicas with at least one rank whose ownership changed versus ``source``.

    ANY-changed rule: a replica rebuilds iff any of its ranks changed ownership, so the whole replica
    rebuilds together (unchanged ranks do a no-op self migration). Ownership comparison is
    replica-id agnostic, so ranks that merely moved between replicas do not trigger a rebuild.
    """

    source_index = rank_ownership_index(source)
    target_index = rank_ownership_index(target)
    return frozenset(
        replica.replica_id
        for replica in target.replicas
        if any(source_index[rank] != target_index[rank] for rank in replica.ranks)
    )


def migration_is_feasible(source: NonuniformParallelLayout, failed: Collection[int]) -> bool:
    """True iff every layer's parameters are fully covered by surviving owners.

    For each layer, every surviving rank whose stage contains it contributes its TP fractional slice
    ``[tp_rank/tp_size, (tp_rank+1)/tp_size)`` of the parameter axis; the layer is recoverable iff
    those slices cover ``[0, 1)``. If any layer is uncovered, some parameter slice has no surviving
    owner and the fault is physically unrecoverable -- it must surface as a COVERAGE_GAP, not a
    phantom target that crashes migration at runtime.

    This is *exactly* the migration planner's coverage condition for tp-partitioned parameters at
    any ``partition_stride``: the stride cancels in fractional form (a reduced range of a stride-s
    piece is ``[r/t, (r+1)/t)`` of the piece's axis regardless of ``s``), and stage placement of
    embedding/final-norm/output parameters coincides with the stages covering layers ``0`` and
    ``num_layers - 1``. Hence gate(source, failed) is true iff ``build_migration_plan`` succeeds for
    every realizable target -- pinned by property tests, not assumed. For replicated parameters the
    check is conservative (full TP coverage where a single survivor suffices); that divergence is
    unreachable in practice because every stage also holds tp-partitioned decoder parameters, and
    its failure direction is a clean COVERAGE_GAP, never a wrong recovery.
    """

    failed_set = frozenset(failed)
    for layer in range(source.num_layers):
        slices: list[tuple[Fraction, Fraction]] = []
        for replica in source.replicas:
            for stage in replica.stages:
                if stage.layer_start <= layer < stage.layer_end:
                    for tp_rank, rank in enumerate(stage.tp_ranks):
                        if rank not in failed_set:
                            slices.append(
                                (
                                    Fraction(tp_rank, stage.tp_size),
                                    Fraction(tp_rank + 1, stage.tp_size),
                                )
                            )
        if not _slices_cover_unit(slices):
            return False
    return True


def _slices_cover_unit(slices: Collection[tuple[Fraction, Fraction]]) -> bool:
    """True iff the half-open fractional slices cover ``[0, 1)`` with no gap."""

    if not slices:
        return False
    covered = Fraction(0)
    for lo, hi in sorted(slices):
        if lo > covered:
            return False
        if hi > covered:
            covered = hi
        if covered >= 1:
            return True
    return covered >= 1


def _uniform_parallel_rank(
    *,
    tp_rank: int,
    dp_rank: int,
    pp_rank: int,
    tensor_model_parallel_size: int,
    data_parallel_size: int,
    pipeline_model_parallel_size: int,
    order: str,
) -> int:
    """Map homogeneous TP/DP/PP coordinates to Megatron's global rank order."""

    name_to_size = {
        "tp": tensor_model_parallel_size,
        "cp": 1,
        "ep": 1,
        "dp": data_parallel_size,
        "pp": pipeline_model_parallel_size,
    }
    name_to_rank = {"tp": tp_rank, "cp": 0, "ep": 0, "dp": dp_rank, "pp": pp_rank}
    tokens = order.lower().split("-")
    unknown_tokens = sorted(set(tokens) - set(name_to_size))
    if unknown_tokens:
        raise ValueError(f"parallel order {order!r} contains unsupported tokens: {unknown_tokens}")
    if len(tokens) != len(set(tokens)):
        raise ValueError(f"parallel order {order!r} contains duplicate tokens")
    for name, size in name_to_size.items():
        if name not in tokens:
            if size != 1:
                raise ValueError(
                    f"parallel order {order!r} does not include non-unit {name} dimension"
                )
            tokens.append(name)

    rank = 0
    stride = 1
    for token in tokens:
        rank += name_to_rank[token] * stride
        stride *= name_to_size[token]
    return rank


def build_uniform_nonuniform_parallel_layout(
    *,
    num_layers: int,
    tensor_model_parallel_size: int,
    pipeline_model_parallel_size: int,
    data_parallel_size: int,
    num_microbatches_per_replica: int,
    order: str = "tp-cp-ep-dp-pp",
) -> NonuniformParallelLayout:
    """Build a v2 layout equivalent to Megatron's homogeneous TP/PP/DP mapping."""

    positive_ints = {
        "num_layers": num_layers,
        "tensor_model_parallel_size": tensor_model_parallel_size,
        "pipeline_model_parallel_size": pipeline_model_parallel_size,
        "data_parallel_size": data_parallel_size,
        "num_microbatches_per_replica": num_microbatches_per_replica,
    }
    for name, value in positive_ints.items():
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value}")
    if num_layers % pipeline_model_parallel_size != 0:
        raise ValueError(
            "num_layers must be divisible by pipeline_model_parallel_size when deriving "
            "a uniform nonuniform parallel layout; got "
            f"num_layers={num_layers}, pipeline_model_parallel_size={pipeline_model_parallel_size}"
        )

    layers_per_stage = num_layers // pipeline_model_parallel_size
    replicas: list[ReplicaPlan] = []
    for replica_id in range(data_parallel_size):
        stages: list[ReplicaStage] = []
        for stage_id in range(pipeline_model_parallel_size):
            layer_start = stage_id * layers_per_stage
            layer_end = layer_start + layers_per_stage
            tp_ranks = tuple(
                _uniform_parallel_rank(
                    tp_rank=tp_rank,
                    dp_rank=replica_id,
                    pp_rank=stage_id,
                    tensor_model_parallel_size=tensor_model_parallel_size,
                    data_parallel_size=data_parallel_size,
                    pipeline_model_parallel_size=pipeline_model_parallel_size,
                    order=order,
                )
                for tp_rank in range(tensor_model_parallel_size)
            )
            stages.append(
                ReplicaStage(
                    local_stage_id=stage_id,
                    layer_start=layer_start,
                    layer_end=layer_end,
                    tp_size=tensor_model_parallel_size,
                    tp_ranks=tp_ranks,
                    leader_rank=tp_ranks[0],
                )
            )
        replicas.append(
            ReplicaPlan(
                replica_id=replica_id,
                stages=tuple(stages),
                num_microbatches=num_microbatches_per_replica,
                ranks=tuple(rank for stage in stages for rank in stage.tp_ranks),
                pipeline_leaders=tuple(stage.leader_rank for stage in stages),
            )
        )

    return NonuniformParallelLayout(replicas=tuple(replicas))


def load_nonuniform_parallel_layout(path: str | Path | None) -> NonuniformParallelLayout | None:
    """Load an nonuniform parallel layout if one was provided."""

    if path is None:
        return None
    return NonuniformParallelLayout.from_file(path)
