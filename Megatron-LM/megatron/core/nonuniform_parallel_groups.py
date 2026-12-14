"""Ordered group membership shared by CPU cost estimation and the training runtime."""
import os

from .nonuniform_parallel_layout import NonuniformParallelTopology

_RUNTIME_PROCESS_GROUP_NAMESPACE = "nonuniform-parallel-runtime"
_RESHARD_PRE_PROCESS_GROUP_NAMESPACE = "nonuniform-parallel-reshard-pre"
_RESHARD_POST_PROCESS_GROUP_NAMESPACE = "nonuniform-parallel-reshard-post"
_ACTIVE_PROCESS_GROUP_NAMESPACE = "nonuniform-parallel-active"
_BOUNDARY_PROCESS_GROUP_NAMESPACE = "nonuniform-parallel-boundary"


def _env_flag(name: str) -> bool:
    """Read one boolean environment flag with the canonical truthy set."""

    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _dedupe_rank_groups(rank_groups: tuple[tuple[int, ...], ...]) -> tuple[tuple[int, ...], ...]:
    """Return rank groups in first-seen order with duplicates removed."""

    seen: set[tuple[int, ...]] = set()
    deduped: list[tuple[int, ...]] = []
    for ranks in rank_groups:
        ranks = tuple(ranks)
        if ranks in seen:
            continue
        seen.add(ranks)
        deduped.append(ranks)
    return tuple(deduped)


def _process_group_specs(topology: NonuniformParallelTopology) -> tuple[tuple[int, ...], ...]:
    groups: list[tuple[int, ...]] = []
    groups.extend(topology.tp_groups)
    groups.extend(tuple((rank,) for rank in topology.layout.active_ranks))
    groups.extend(
        tuple(tuple(rank for stage in chain for rank in stage) for chain in topology.pp_chains)
    )
    groups.extend(
        tuple(tuple(stage_group[0] for stage_group in chain) for chain in topology.pp_chains)
    )
    groups.extend(topology.stage_tp_zero_groups)
    groups.extend(
        tuple(
            sync_group
            for interval_groups in topology.sync_interval_rank_groups
            for sync_group in interval_groups
        )
    )
    # B1 dead-rebuild removal: stage_family groups have no ProcessGroups
    # consumer (only len(stage_family_groups) metadata indexing), and the
    # embedding/position_embedding specs are never installed as groups
    # (configure_parallel_state_overrides injects None; only their
    # GLOBAL_RANKS lists are consumed). Rebuilding them as communicators
    # on every recovery wasted ~40-90 specs per event.
    return _dedupe_rank_groups(tuple(groups))


def _boundary_group_specs(
    topology: NonuniformParallelTopology, sequence_parallel: bool | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Omit full TP boundaries only on the validated non-SP path."""
    groups = set()
    for link in topology.stage_boundary_links:
        groups.add(tuple(sorted((link.sender_rank, link.receiver_rank))))
        if sequence_parallel is not False:
            groups.add(tuple(sorted((*link.sender_tp_group, *link.receiver_tp_group))))
    return tuple(sorted(groups))


def _process_group_specs_by_namespace(
    topology: NonuniformParallelTopology, sequence_parallel: bool | None = None,
) -> dict[str, tuple[tuple[int, ...], ...]]:
    """Return every cached process-group specification required by a topology."""

    return {
        _RUNTIME_PROCESS_GROUP_NAMESPACE: _process_group_specs(topology),
        _RESHARD_PRE_PROCESS_GROUP_NAMESPACE: topology.tp_groups,
        _RESHARD_POST_PROCESS_GROUP_NAMESPACE: topology.tp_groups,
        _BOUNDARY_PROCESS_GROUP_NAMESPACE: _boundary_group_specs(topology, sequence_parallel),
        _ACTIVE_PROCESS_GROUP_NAMESPACE: (tuple(topology.layout.active_ranks),),
    }
