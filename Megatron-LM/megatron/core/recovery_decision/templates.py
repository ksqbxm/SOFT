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
``joint_repair`` candidates chain per-replica variants without discarding intermediate variants.

Candidates are layout spec dicts (``[(replica_id, num_microbatches,
[(l0, l1, tp, ranks), ...]), ...]``) ready for
``NonuniformParallelLayout.from_dict``; the constraint checker is the filter.
"""

import heapq
import itertools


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


def _landing_placements(evicted, base, legal_tps, forbid, failed, ranks_per_node):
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
            ranks = base[rep_idx][2][stage_idx][3] + list(evicted)
            if new_tp not in legal_tps or len({r // ranks_per_node for r in ranks}) > 1:
                continue
            clone = _clone(base)
            stage = clone[rep_idx][2][stage_idx]
            stage[2] = new_tp
            stage[3] = stage[3] + sorted(evicted)
            yield clone


def _node_groups(stages, survivors, max_tp, legal_tps, ranks_per_node, *, allow_idle=False):
    """Pack each physical node, preferring existing complete TP groups."""
    available = set(survivors)
    groups = []
    for width in sorted((w for w in legal_tps if w <= max_tp), reverse=True):
        for _, _, old_tp, ranks in stages:
            if old_tp == width and set(ranks) <= available and len({r // ranks_per_node for r in ranks}) == 1:
                groups.append(tuple(ranks))
                available.difference_update(ranks)
        for _, ranks in itertools.groupby(sorted(available), key=lambda r: r // ranks_per_node):
            local = list(ranks)
            for offset in range(0, len(local) - width + 1, width):
                chunk = tuple(local[offset:offset + width])
                groups.append(chunk)
                available.difference_update(chunk)
    return tuple(groups) if allow_idle or not available else ()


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


def _rearranged_specs(base, rep_idx, survivors, legal_tps, num_layers, ranks_per_node=8):
    if not survivors:
        clone = [r for i, r in enumerate(_clone(base)) if i != rep_idx]
        if clone:
            yield clone
        return
    seen = set()
    for tp in sorted(legal_tps, reverse=True):
        groups = _node_groups(base[rep_idx][2], survivors, tp, legal_tps, ranks_per_node)
        if not groups or len(groups) > num_layers or groups in seen:
            continue
        seen.add(groups)
        widths = [len(group) for group in groups]
        clone = _clone(base)
        clone[rep_idx][2] = _stages_for_groups(groups, _layer_split(widths, num_layers))
        yield clone


def _stages_for_groups(groups, layers):
    stages = []
    start = 0
    for group, count in zip(groups, layers):
        stages.append((start, start + count, len(group), tuple(group)))
        start += count
    return stages


def _yield_landed(kind, variant, evicted, legal_tps, forbid, failed, ranks_per_node):
    """Yield one surgical variant; evicted ranks land by widening a stage.

    With no evicted ranks the variant is complete as-is. A widened stage may
    belong to any replica (docstring: "same or another") except those in
    ``forbid`` — the stages this variant already mutated.
    """
    if not evicted:
        yield (kind, canonical_spec(variant))
        return
    for landed in _landing_placements(evicted, variant, legal_tps, forbid, failed, ranks_per_node):
        yield (kind, canonical_spec(landed))


def _surgical_for_replica(base, rep_idx, failed, legal_tps, num_layers, ranks_per_node, only_kind=None):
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
        widths = sorted(t for t in legal_tps if t < tp) if only_kind in (None, "tp_shrink") else ()
        for new_tp in widths:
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
                failed=failed, ranks_per_node=ranks_per_node,
            )

        # B: drop the failed stage; one neighbour absorbs its layer
        # range. The stage no longer exists, so EVERY one of its
        # survivors is evicted and lands by widening a stage (any
        # replica except the neighbour that just absorbed the layers;
        # an upper neighbour sits one index lower after the delete).
        # With no stage survivors the variant is complete as-is.
        neighbours = (stage_idx - 1, stage_idx + 1) if only_kind in (None, "boundary_recut") else ()
        for neighbour in neighbours:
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
                failed=failed, ranks_per_node=ranks_per_node,
            )

    if only_kind not in (None, "replica_rearrange"):
        return
    # C: whole-replica rearrange (always available).
    for clone in _rearranged_specs(
        base, rep_idx, survivors, legal_tps, num_layers,
        ranks_per_node=ranks_per_node,
    ):
        yield ("replica_rearrange", canonical_spec(clone))


def _has_failed_rank(spec, failed):
    return any(r in failed for _rid, _mb, stages in spec for *_rest, ranks in stages for r in ranks)


def surgical_candidates(source, failed_ranks, *, legal_tps, ranks_per_node=8, only_kind=None):
    """Yield ``(kind, spec)`` surgical targets; the checker filters illegals."""
    failed = set(failed_ranks)
    num_layers = source.num_layers
    base = spec_of(source)

    damaged = [
        idx for idx, (_rid, _mb, stages) in enumerate(base)
        if any(not failed.isdisjoint(ranks) for *_rest, ranks in stages)
    ]
    if len(damaged) == 1 and only_kind != "joint_repair":
        yield from _surgical_for_replica(
            base, damaged[0], failed, legal_tps, num_layers, ranks_per_node,
            only_kind=only_kind,
        )
    if len(damaged) < 2 or only_kind not in (None, "joint_repair"):
        return
    damaged_ids = sorted(base[idx][0] for idx in damaged)
    # Joint repair: repair the damaged replicas one by one (replica_id order),
    # retaining each distinct placement. Replicas are looked up by id because a rearrange may delete an earlier replica.
    beam = [canonical_spec(base)]
    for rid in damaged_ids:
        grown = []
        for spec in beam:
            rep_idx = next(idx for idx, replica in enumerate(spec) if replica[0] == rid)
            variants = _surgical_for_replica(
                spec, rep_idx, failed, legal_tps, num_layers, ranks_per_node
            )
            grown.extend(
                variant
                for _kind, variant in variants
            )
        beam = list(dict.fromkeys(grown))
    for spec in beam:
        if not _has_failed_rank(spec, failed):
            yield ("joint_repair", spec)


def drop_damaged(source, failed):
    """Drop every damaged replica while retaining any healthy replicas."""
    remaining = [rep for rep in spec_of(source) if all(
        failed.isdisjoint(ranks) for _, _, _, ranks in rep[2]
    )]
    if remaining and len(remaining) < source.dp_size:
        yield canonical_spec(remaining)


def _cost_split(groups, num_layers, stage_cost, caps=None):
    # tau is affine and increasing in layer count. Assign the cheapest
    # possible next layer until all layers are placed (minimax bottleneck).
    layers = [1] * len(groups)
    def cost(i, n):
        return stage_cost(n, len(groups[i]), i == 0, i == len(groups) - 1)
    if caps is None:
        caps = [num_layers] * len(groups)
    if min(caps) < 1 or sum(caps) < num_layers:
        return None
    next_layer = [(cost(i, 2), i) for i, cap in enumerate(caps) if cap >= 2]
    heapq.heapify(next_layer)
    for _ in range(num_layers - len(groups)):
        _, index = next_layer[0]
        layers[index] += 1
        if layers[index] == caps[index]:
            heapq.heappop(next_layer)
        else:
            heapq.heapreplace(next_layer, (cost(index, layers[index] + 1), index))
    return max(cost(i, n) for i, n in enumerate(layers)), layers


def global_uniform_repairs(source, failed, ranks_per_node, initial_pp, stage_cost, *, force_pp=None):
    """Minimax TP4 cuts at every feasible DP and PP, with two deterministic placements.

    Reuse intact groups with the most local layers first or pack in physical
    order. Each prefix of whole replicas is a distinct candidate. The full
    constraint checker excludes any cut that strands optimizer shards.
    """
    survivors = set(source.active_ranks) - failed
    if force_pp is not None:
        # Exercise control-only rank zero and multi-worker exits in the 16-card smoke.
        if force_pp != 1 or initial_pp != 2 or survivors != set(range(16)) - {7}:
            raise ValueError("directed placement is only valid for the first smoke fault")
        groups = ((1, 2, 3, 4), (8, 9, 10, 11), (12, 13, 14, 15))
        yield tuple((i, 1, ((0, source.num_layers, 4, group),)) for i, group in enumerate(groups))
        return

    stages = [stage for _, _, rep in spec_of(source) for stage in rep]
    intact = _node_groups(stages, survivors, 4, (4,), ranks_per_node, allow_idle=True)
    compact = _node_groups((), survivors, 4, (4,), ranks_per_node, allow_idle=True)
    old = {ranks: (lo, hi) for lo, hi, tp, ranks in stages if tp == 4}
    max_pp = min(source.num_layers, len(intact), initial_pp * 2)
    for pp in range((initial_pp + 1) // 2, max_pp + 1):
        _, layers = _cost_split(intact[:pp], source.num_layers, stage_cost)
        remaining = list(intact)
        slots = _stages_for_groups(intact[:pp], layers)
        reuse = []
        for _ in range(len(intact) // pp):
            for lo, hi, _, _group in slots:
                def score(group):
                    start, end = old.get(group, (0, 0))
                    return (lo == start and hi == end, min(hi, end) - max(lo, start))
                best = max(remaining, key=score)
                remaining.remove(best)
                reuse.append(best)
        for groups in (reuse, compact):
            result = []
            for rid in range(len(groups) // pp):
                placed = groups[rid * pp:(rid + 1) * pp]
                result.append((rid, 1, tuple(_stages_for_groups(placed, layers))))
                yield tuple(result)


def shrink_idle(source, failed, legal_tps, ranks_per_node, *, allow_node0_idle=False):
    """Keep the largest legal surviving subset of each affected TP group."""
    base = _clone(spec_of(source))
    for _rid, _mb, stages in base:
        for stage in stages:
            kept = [r for r in stage[3] if r not in failed]
            if len(kept) == len(stage[3]):
                continue
            widths = [tp for tp in legal_tps if tp <= len(kept)]
            if not widths:
                return
            width = max(widths)
            if not allow_node0_idle and any(r < ranks_per_node for r in kept[width:]):
                return
            stage[2:] = [width, kept[:width]]
    yield canonical_spec(base)


def proportional_shrink_idle(source, failed, legal_tps, ranks_per_node, *, allow_node0_idle=False):
    """Rebalance each damaged replica in proportion to its surviving TP widths."""
    for spec in shrink_idle(source, failed, legal_tps, ranks_per_node, allow_node0_idle=allow_node0_idle):
        changed = _clone(spec)
        for replica, row in zip(source.replicas, changed):
            if not failed.isdisjoint(replica.ranks):
                groups = [stage[3] for stage in row[2]]
                layers = _layer_split([len(group) for group in groups], source.num_layers)
                row[2] = _stages_for_groups(groups, layers)
        yield canonical_spec(changed)


def cost_repartitions(source, failed, legal_tps, ranks_per_node, stage_cost, stop, layer_caps=None,
                      *, allow_node0_idle=False):
    """Emit both directions and all rotations. Only the search can bound J."""
    damaged = {r.replica_id for r in source.replicas if not failed.isdisjoint(r.ranks)}
    seeds = (spec for kind, spec in surgical_candidates(
        source, failed, legal_tps=legal_tps, ranks_per_node=ranks_per_node
    ) if kind in ("joint_repair", "replica_rearrange"))
    shrunk = shrink_idle(source, failed, legal_tps, ranks_per_node, allow_node0_idle=allow_node0_idle)
    # Cache layer cuts, never discard placements with equal TP widths.
    # Their node boundaries and migration sources need not be equivalent.
    splits = {}
    for spec in itertools.chain(shrunk, seeds):
        for index, (rid, mb, stages) in enumerate(spec):
            if rid not in damaged:
                continue
            groups = tuple(st[3] for st in stages)
            for direction in (groups, groups[::-1]):
                for offset in range(len(direction)):
                    if stop():
                        return
                    ordered = direction[offset:] + direction[:offset]
                    widths = tuple(map(len, ordered))
                    caps = layer_caps(ordered) if layer_caps else None
                    # Full-occupancy caps can guide a second cut but are
                    # not conclusive before the actual microbatch split.
                    for limits in ((None, caps) if caps is not None else (None,)):
                        key = (widths, limits)
                        if key not in splits:
                            splits[key] = _cost_split(ordered, source.num_layers, stage_cost, limits)
                        if splits[key] is not None:
                            _, layers = splits[key]
                            changed = (rid, mb, tuple(_stages_for_groups(ordered, layers)))
                            yield spec[:index] + (changed,) + spec[index + 1:]
