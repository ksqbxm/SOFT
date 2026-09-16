# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Feasible recovery-layout skeleton library.

``enumerate_skeletons`` emits every structurally feasible target shape over the
surviving ranks (pure combinatorics from ``shape_space``) plus the RETIRE
fallback. RECONFIGURE skeletons bind placeholder rank ids ``0..N-1``; rank
binding, feasibility filtering, scoring, and selection all live downstream
(``placement.place``, the ``coverage`` build entry points, ``engine.evaluate``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Collection, Iterable

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout
from megatron.core.recovery_decision.context import TemplateID, template_id_of_layout
from megatron.core.recovery_decision.layout_transforms import replace_replica_stages, retire_replica
from megatron.core.recovery_decision.shape_space import (
    Shape,
    canonical_shape_string,
    materialize,
    shapes,
)

OwnerClass = tuple[int, int, int]
StageView = tuple[tuple[int, OwnerClass, int | None, int | None], ...]


def stage_view(layout: NonuniformParallelLayout) -> StageView:
    """Flatten ``layout`` into per-stage ``(tp_size, class, prev, next)`` rows.

    The single derivation of a skeleton's structural stage view: each row is
    the stage's TP size, its ownership class ``(layer_start, layer_end,
    tp_size)``, and the flat position of its predecessor/follower stage
    (``None`` at replica boundaries). ``placement``'s pattern search and rank
    reification both consume exactly this view, so it is computed once here
    and cached on the :class:`Skeleton`.
    """

    stages = [
        (stage, stage_index, len(replica.stages))
        for replica in layout.replicas
        for stage_index, stage in enumerate(replica.stages)
    ]
    view = []
    for position, (stage, stage_index, replica_stages) in enumerate(stages):
        previous = position - 1 if stage_index > 0 else None
        following = position + 1 if stage_index + 1 < replica_stages else None
        view.append(
            (
                stage.tp_size,
                (stage.layer_start, stage.layer_end, stage.tp_size),
                previous,
                following,
            )
        )
    return tuple(view)


@dataclass(frozen=True)
class Skeleton:
    """One feasible target-layout structure in the offline candidate library.

    ``template_id`` is derived once at construction (``init=False``);
    ``stage_view`` is derived lazily on first read (``_stage_view`` memo).
    Both are pure functions of ``layout`` and excluded from equality and
    hash (``compare=False``): carrying them into the value identity would
    only re-derive what ``layout`` already pins. ``stage_view`` is consumed
    only by ``placement.place`` on candidate skeletons, so the realized
    skeletons created per realization in the compile hot path never pay for
    its derivation.
    """

    layout: NonuniformParallelLayout
    template_id: TemplateID = field(init=False, compare=False, repr=False)
    is_retire: bool = False
    retired_replica_ids: tuple[int, ...] = ()
    name: str = ""
    _stage_view: StageView | None = field(init=False, compare=False, repr=False, default=None)

    def __post_init__(self) -> None:
        object.__setattr__(self, "retired_replica_ids", tuple(sorted(self.retired_replica_ids)))
        if self.is_retire and not self.retired_replica_ids:
            raise ValueError("RETIRE skeletons must name retired replica IDs")
        if not self.is_retire and self.retired_replica_ids:
            raise ValueError("RECONFIGURE skeletons cannot name retired replica IDs")
        object.__setattr__(self, "template_id", template_id_of_layout(self.layout))
        if not self.name:
            kind = "retire" if self.is_retire else "reconfigure"
            object.__setattr__(self, "name", f"{kind}:{self.template_id!r}")

    @property
    def stage_view(self) -> StageView:
        """Structural stage view, derived once on first read.

        Only ``placement.place`` (via ``_optimal_patterns``) consumes it, on
        candidate skeletons; realized skeletons never read it, so keeping the
        derivation lazy spares the compile hot path a wasted per-realization
        walk.
        """

        view = self._stage_view
        if view is None:
            view = stage_view(self.layout)
            object.__setattr__(self, "_stage_view", view)
        return view


def retire_skeleton(source: NonuniformParallelLayout, failed: frozenset[int]) -> Skeleton | None:
    """Return the RETIRE skeleton for the damaged replicas, or ``None``.

    ``None`` means every replica is damaged, so there is nothing to retire into.

    KNOWN GAP (DCU port, unresolved — see the port report): retirement
    REBALANCES the whole microbatch total onto the survivors
    (``layout_transforms.retire_replica``), so on a dp = 2 source it collapses
    the run to a single replica — a target that cannot survive the next
    single-rank fault. The pool spec's ``MIN_REPLICAS`` floor governs every
    RECONFIGURE shape but not this candidate, so on a uniform dp = 2 source the
    search can pick RETIRE for the first fault and the scheduled second fault
    then aborts at startup with ``PORTFOLIO_COVERAGE_GAP`` (verified against
    the shipped two-fault table). Applying the same floor here — returning
    ``None`` when ``source.dp_size - len(damaged_ids) < MIN_REPLICAS`` — makes
    the chain validate (verified: fault 1 becomes a dp = 3 RECONFIGURE), but it
    changes the candidate space, so it must land together with the record
    gate's empty-pool handling and the tests pinning the current RETIRE
    behaviour.
    """

    damaged_ids = tuple(
        replica.replica_id for replica in source.replicas if failed & set(replica.ranks)
    )
    if len(damaged_ids) >= source.dp_size:
        return None
    return Skeleton(
        layout=retire_replica(source, damaged_ids),
        is_retire=True,
        retired_replica_ids=damaged_ids,
        name="retire:" + ",".join(str(replica_id) for replica_id in damaged_ids),
    )


def reconfigure_name(shape: Shape) -> str:
    """The canonical RECONFIGURE candidate name — ``score_candidates``' tie-break key.

    The single definition of the name format: every site that builds or
    re-derives a RECONFIGURE candidate's name (``reconfigure_skeleton``, the
    certifier's absent-shape walk) must compute through it, so the
    certification can never compare tie-break names in a stale format
    against ``score_candidates``' order.
    """

    return "reconfigure:" + canonical_shape_string(shape)


@lru_cache(maxsize=None)
def reconfigure_skeleton(shape: Shape, total_microbatches: int) -> Skeleton:
    """The shared RECONFIGURE skeleton of one ``(shape, microbatches)`` pair.

    The single factory every RECONFIGURE candidate flows through. The cache
    key is the raw ``(shape, total_microbatches)`` — never the capped replica
    count — so distinct microbatch totals yield distinct skeletons, and every
    caller shares one immutable object.
    """

    return Skeleton(layout=materialize(shape, total_microbatches), name=reconfigure_name(shape))


def enumerate_skeletons(
    source: NonuniformParallelLayout, failed_ranks: Collection[int], *, allow_retire: bool = True
) -> tuple[Skeleton, ...]:
    """Enumerate every structurally feasible target shape over the survivors, plus RETIRE.

    RECONFIGURE skeletons bind placeholder rank ids ``0..N-1``; the physical
    rank-to-slot mapping is re-decided by ``placement.place``. Each reconfigure
    skeleton comes from the shared ``reconfigure_skeleton`` factory, so
    cross-key callers share one set of immutable skeleton objects.
    """

    failed = frozenset(failed_ranks)
    num_survivors = source.num_active_ranks - len(failed)
    skeletons = [
        reconfigure_skeleton(shape, source.total_num_microbatches)
        for shape in shapes(
            num_survivors, source.num_layers, min(num_survivors, source.total_num_microbatches)
        )
    ]
    if allow_retire:
        retire = retire_skeleton(source, failed)
        if retire is not None:
            skeletons.append(retire)
    return tuple(skeletons)


def _relabel_layout(
    layout: NonuniformParallelLayout, rank_order: Iterable[int]
) -> NonuniformParallelLayout:
    rank_order = tuple(rank_order)
    if len(rank_order) != layout.num_active_ranks:
        raise ValueError("rank realization must have one rank per target slot")
    if len(set(rank_order)) != len(rank_order):
        raise ValueError("rank realization cannot contain duplicates")
    mapping = dict(zip(layout.active_ranks, rank_order))
    replicas = []
    for replica in layout.replicas:
        stages = []
        for stage in replica.stages:
            ranks = tuple(mapping[rank] for rank in stage.tp_ranks)
            stages.append(replace(stage, tp_ranks=ranks, leader_rank=ranks[0]))
        replicas.append(replace_replica_stages(replica, tuple(stages)))
    return NonuniformParallelLayout(tuple(replicas))


def realize_skeleton(
    skeleton: Skeleton, placement_result: Collection[int]
) -> NonuniformParallelLayout:
    """Realize a skeleton on an ordered placement of surviving ranks.

    ``placement_result`` is the placement tuple from ``placement.place`` — one
    rank per target slot in ``skeleton.layout.active_ranks`` order. The
    physical rank-to-slot mapping is decided upstream by ``place``; this only
    relabels the skeleton's placeholder ranks onto it. Rank validity against
    the source layout is validated once in ``prepare_placement_context``.
    """

    return _relabel_layout(skeleton.layout, placement_result)


def clear_compile_caches() -> None:
    """Drop the ``reconfigure_skeleton`` memo populated by one compile.

    The key is the raw ``(shape, microbatches)`` grid but each value is a whole
    materialized skeleton, so one compile leaves the distinct shapes it
    touched resident. Pure memoization: clearing is semantically neutral, and
    the compile's ``finally`` calls this exactly once at the end. Idempotent
    and harmless on ranks that never populated it.
    """

    reconfigure_skeleton.cache_clear()


__all__ = [
    "Skeleton",
    "clear_compile_caches",
    "enumerate_skeletons",
    "realize_skeleton",
    "reconfigure_name",
    "reconfigure_skeleton",
    "retire_skeleton",
    "stage_view",
]
