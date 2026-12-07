"""Surgical template library (design doc §10-4): fast first feasible solutions.

Failed replicas MUST change (fact B: ownership contains tp_size), but the
surgery can stay small. Every in-place shrink goes through the D_legal
filter — for Qwen3-8B the legal set is {1, 2, 4, 8}, so "tp4 loses one rank
-> tp3" is illegal and the shrink is tp4 -> tp2, which evicts one surviving
rank that must land somewhere (a second touched stage at minimum).

Templates (per failed replica; when a replica lost ranks in more than one
stage only the rearrange template applies):

  A. ``tp_shrink``   — shrink the failed stage's TP to a legal width below
     its current one; evicted survivors land by widening another stage
     (same or another replica) to a legal TP width that absorbs all of them.
  B. ``boundary_recut`` — drop the failed stage and hand its layer range to
     one neighbour; the stage no longer exists, so ALL of its surviving
     ranks are evicted and land by widening a stage as in A.
  C. ``replica_rearrange`` — re-pipeline the failed replica's survivors into
     a fresh bounded set of shapes.

When two or more replicas are damaged (e.g. a whole node dies), every
single-replica candidate still holds the other replicas' failed ranks, so
``joint_repair`` candidates chain per-replica variants under a small beam.

Candidates are layout spec dicts (``[(replica_id, num_microbatches,
[(l0, l1, tp, ranks), ...]), ...]``) ready for
``NonuniformParallelLayout.from_dict``; the constraint checker is the filter.
"""

import itertools

# Landing placements kept per evicted set (A/B variants).
_MAX_LANDINGS = 8
# Joint repair: variants taken per damaged replica, and the beam width.
_JOINT_VARIANTS_PER_REPLICA = 2
_JOINT_BEAM = 16


def spec_of(layout):
    """Layout -> spec tuples [(replica_id, mb, [(l0, l1, tp, ranks), ...])]."""
    return [
        (
            replica.replica_id,
            replica.num_microbatches,
            [
                (s.layer_start, s.layer_end, s.tp_size, tuple(s.tp_ranks))
                for s in replica.stages
            ],
        )
        for replica in layout.replicas
    ]


def canonical_spec(spec):
    """Fully-tupled hashable form of any spec (``spec_of`` yields nested lists).

    The search keys candidate specs by set membership; the list form raises
    TypeError there. Canonicalization is idempotent and layout-preserving.
    """
    return tuple(
        (replica_id, mb, tuple((l0, l1, tp, tuple(ranks)) for l0, l1, tp, ranks in stages))
        for replica_id, mb, stages in spec
    )


def _clone(base):
    return [[rid, mb, [[l0, l1, tp, list(ranks)] for l0, l1, tp, ranks in stages]]
            for rid, mb, stages in base]


def _landing_placements(evicted, base, legal_tps, forbid, failed):
    """Yield mutated copies of ``base`` with all evicted ranks in one widened stage.

    Stages still holding a failed rank are skipped: the checker would reject
    any candidate that keeps them.
    """
    for rep_idx in range(len(base)):
        for stage_idx in range(len(base[rep_idx][2])):
            if (rep_idx, stage_idx) in forbid:
                continue
            if any(r in failed for r in base[rep_idx][2][stage_idx][3]):
                continue
            tp = base[rep_idx][2][stage_idx][2]
            new_tp = tp + len(evicted)
            if new_tp not in legal_tps:
                continue
            clone = _clone(base)
            stage = clone[rep_idx][2][stage_idx]
            stage[2] = new_tp
            stage[3] = stage[3] + sorted(evicted)
            yield clone


def _rearranged_widths(num_ranks, legal_tps, num_layers):
    """Distinct stage-width sequences that place exactly ``num_ranks`` ranks.

    One sequence per legal width ``t`` (descending): ``num_ranks // t`` stages
    of width ``t``, the remainder filled greedily with smaller legal widths.
    Sequences that cannot be filled exactly, or need more stages than there
    are layers, are skipped.
    """
    seen = set()
    for tp in sorted(legal_tps, reverse=True):
        widths = [tp] * (num_ranks // tp)
        rest = num_ranks - tp * len(widths)
        for smaller in sorted((w for w in legal_tps if w < tp), reverse=True):
            while rest >= smaller:
                widths.append(smaller)
                rest -= smaller
        widths = tuple(widths)
        if rest or len(widths) > num_layers or widths in seen:
            continue
        seen.add(widths)
        yield widths


def _layer_split(widths, num_layers):
    """Layers per stage proportional to its width, each >= 1, summing exactly."""
    total = sum(widths)
    layers = [max(1, num_layers * w // total) for w in widths]
    diff = num_layers - sum(layers)
    idx = 0
    while diff:
        i = idx % len(layers)
        if diff > 0:
            layers[i] += 1
            diff -= 1
        elif layers[i] > 1:
            layers[i] -= 1
            diff += 1
        idx += 1
    return layers


def _rearranged_specs(base, rep_idx, survivors, legal_tps, num_layers, budget=8):
    if not survivors:
        clone = [r for i, r in enumerate(_clone(base)) if i != rep_idx]
        if clone:
            yield clone
        return
    # Exact rank budget: a rearranged replica must place EVERY survivor, so
    # the shapes are constructed to spend all of them (ALL_RANKS_PLACED).
    rank_order = sorted(survivors)
    for widths in itertools.islice(
        _rearranged_widths(len(rank_order), legal_tps, num_layers), budget
    ):
        stages = []
        start = 0
        pool = list(rank_order)
        for tp, layers in zip(widths, _layer_split(widths, num_layers)):
            ranks, pool = pool[:tp], pool[tp:]
            stages.append([start, start + layers, tp, ranks])
            start += layers
        clone = _clone(base)
        clone[rep_idx][2] = stages
        yield clone


def _yield_landed(kind, variant, evicted, legal_tps, forbid, failed):
    """Yield one surgical variant; evicted ranks land by widening a stage.

    With no evicted ranks the variant is complete as-is. A widened stage may
    belong to any replica (docstring: "same or another") except those in
    ``forbid`` — the stages this variant already mutated. At most
    ``_MAX_LANDINGS`` placements are kept.
    """
    if not evicted:
        yield (kind, canonical_spec(variant))
        return
    for landed in itertools.islice(
        _landing_placements(evicted, variant, legal_tps, forbid, failed), _MAX_LANDINGS
    ):
        yield (kind, canonical_spec(landed))


def _surgical_for_replica(base, rep_idx, failed, legal_tps, num_layers, max_rearrangements):
    """Yield ``(kind, spec)`` single-replica surgeries for ``base[rep_idx]``."""
    _rid, _mb, stages = base[rep_idx]
    lost_stages = [
        idx
        for idx, (_l0, _l1, _tp, ranks) in enumerate(stages)
        if any(r in failed for r in ranks)
    ]
    if not lost_stages:
        return
    survivors = [
        r for _l0, _l1, _tp, ranks in stages for r in ranks if r not in failed
    ]

    if len(lost_stages) == 1:
        stage_idx = lost_stages[0]
        l0, l1, tp, ranks = stages[stage_idx]
        stage_survivors = [r for r in ranks if r not in failed]

        # A: shrink the failed stage in place to a legal smaller width.
        # The first new_tp survivors stay; the rest are evicted and land
        # by widening a stage (any replica except the shrunk one itself).
        for new_tp in sorted(t for t in legal_tps if t < tp):
            if new_tp > len(stage_survivors) or new_tp == 0:
                continue
            clone = _clone(base)
            clone[rep_idx][2][stage_idx][2] = new_tp
            clone[rep_idx][2][stage_idx][3] = stage_survivors[:new_tp]
            yield from _yield_landed(
                "tp_shrink",
                clone,
                sorted(stage_survivors[new_tp:]),
                legal_tps,
                forbid={(rep_idx, stage_idx)},
                failed=failed,
            )

        # B: drop the failed stage; one neighbour absorbs its layer
        # range. The stage no longer exists, so EVERY one of its
        # survivors is evicted and lands by widening a stage (any
        # replica except the neighbour that just absorbed the layers;
        # an upper neighbour sits one index lower after the delete).
        # With no stage survivors the variant is complete as-is.
        for neighbour in (stage_idx - 1, stage_idx + 1):
            if not 0 <= neighbour < len(stages):
                continue
            clone = _clone(base)
            rep_stages = clone[rep_idx][2]
            if neighbour < stage_idx:
                rep_stages[neighbour][1] = l1
            else:
                rep_stages[neighbour][0] = l0
            del rep_stages[stage_idx]
            yield from _yield_landed(
                "boundary_recut",
                clone,
                sorted(stage_survivors),
                legal_tps,
                forbid={(rep_idx, neighbour if neighbour < stage_idx else neighbour - 1)},
                failed=failed,
            )

    # C: whole-replica rearrange (always available).
    for clone in _rearranged_specs(
        base, rep_idx, survivors, legal_tps, num_layers,
        budget=max_rearrangements,
    ):
        yield ("replica_rearrange", canonical_spec(clone))


def _has_failed_rank(spec, failed):
    return any(r in failed for _rid, _mb, stages in spec for *_rest, ranks in stages for r in ranks)


def surgical_candidates(source, failed_ranks, *, legal_tps, max_rearrangements=8):
    """Yield ``(kind, spec)`` surgical targets; the checker filters illegals."""
    failed = set(failed_ranks)
    num_layers = source.num_layers
    base = spec_of(source)

    for rep_idx in range(len(base)):
        yield from _surgical_for_replica(
            base, rep_idx, failed, legal_tps, num_layers, max_rearrangements
        )

    damaged_ids = sorted(
        rid
        for rid, _mb, stages in base
        if any(r in failed for *_rest, ranks in stages for r in ranks)
    )
    if len(damaged_ids) < 2:
        return
    # Joint repair: repair the damaged replicas one by one (replica_id order),
    # keeping the first few variants of each under a bounded beam. Replicas
    # are looked up by id because a rearrange may delete an earlier replica.
    beam = [canonical_spec(base)]
    for rid in damaged_ids:
        grown = []
        for spec in beam:
            rep_idx = next(idx for idx, replica in enumerate(spec) if replica[0] == rid)
            variants = _surgical_for_replica(
                spec, rep_idx, failed, legal_tps, num_layers, max_rearrangements
            )
            grown.extend(
                variant
                for _kind, variant in itertools.islice(variants, _JOINT_VARIANTS_PER_REPLICA)
            )
        beam = list(dict.fromkeys(grown))[:_JOINT_BEAM]
    for spec in beam:
        if not _has_failed_rank(spec, failed):
            yield ("joint_repair", spec)
