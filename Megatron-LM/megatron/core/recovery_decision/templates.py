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
     one neighbour; its surviving ranks land exactly as in A.
  C. ``replica_rearrange`` — re-pipeline the failed replica's survivors into
     a fresh bounded set of shapes.

Candidates are layout spec dicts (``[(replica_id, num_microbatches,
[(l0, l1, tp, ranks), ...]), ...]``) ready for
``NonuniformParallelLayout.from_dict``; the constraint checker is the filter.
"""

import itertools

from megatron.core.recovery_decision.layout_gen import _replica_shapes
from megatron.core.recovery_decision.model_shape import ModelShape

_UNBOUNDED_SHAPE = ModelShape(
    decoder_params_per_layer=0.0,
    embedding_params=0.0,
    output_params=0.0,
    final_norm_params=0.0,
)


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


def _finalize(replicas):
    return tuple(
        (rid, mb, tuple((s[0], s[1], s[2], tuple(s[3])) for s in stages))
        for rid, mb, stages in replicas
    )


def _landing_placements(evicted, base, legal_tps, forbid):
    """Yield mutated copies of ``base`` with all evicted ranks in one widened stage."""
    for rep_idx in range(len(base)):
        for stage_idx in range(len(base[rep_idx][2])):
            if (rep_idx, stage_idx) in forbid:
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


def _divisors(num_layers, cap=18):
    return tuple(d for d in range(1, min(num_layers, cap) + 1) if num_layers % d == 0)


def _rearranged_specs(base, rep_idx, survivors, legal_tps, num_layers, budget=8):
    if not survivors:
        clone = [r for i, r in enumerate(_clone(base)) if i != rep_idx]
        if clone:
            yield clone
        return
    shapes = _replica_shapes(
        layer_choices=_divisors(num_layers),
        legal_tps=legal_tps,
        num_layers=num_layers,
        rank_budget=len(survivors),
        model_shape=_UNBOUNDED_SHAPE,
        hbm_bytes=float("inf"),
    )
    rank_order = sorted(survivors)
    for shape in shapes[:budget]:
        stages = []
        start = 0
        pool = list(rank_order)
        for layers, tp in shape.stages:
            ranks, pool = pool[:tp], pool[tp:]
            stages.append([start, start + layers, tp, ranks])
            start += layers
        clone = _clone(base)
        clone[rep_idx][2] = stages
        yield clone


def surgical_candidates(source, failed_ranks, *, legal_tps, max_rearrangements=8):
    """Yield ``(kind, spec)`` surgical targets; the checker filters illegals."""
    failed = set(failed_ranks)
    num_layers = source.num_layers
    base = spec_of(source)

    for rep_idx, (rid, mb, stages) in enumerate(base):
        lost_stages = [
            idx
            for idx, (_l0, _l1, _tp, ranks) in enumerate(stages)
            if any(r in failed for r in ranks)
        ]
        if not lost_stages:
            continue
        survivors = [
            r for _l0, _l1, _tp, ranks in stages for r in ranks if r not in failed
        ]

        if len(lost_stages) == 1:
            stage_idx = lost_stages[0]
            l0, l1, tp, ranks = stages[stage_idx]
            stage_survivors = [r for r in ranks if r not in failed]
            for new_tp in sorted(t for t in legal_tps if t < tp):
                if new_tp > len(stage_survivors) or new_tp == 0:
                    continue
                evicted = sorted(stage_survivors[new_tp:])
                shrunk_variants = []
                # A: shrink in place.
                clone = _clone(base)
                clone[rep_idx][2][stage_idx][2] = new_tp
                clone[rep_idx][2][stage_idx][3] = stage_survivors[:new_tp]
                shrunk_variants.append(clone)
                # B: drop the stage, neighbour absorbs its layers.
                for neighbour in (stage_idx - 1, stage_idx + 1):
                    if not 0 <= neighbour < len(stages):
                        continue
                    clone = _clone(base)
                    rep_stages = clone[rep_idx][2]
                    n_l0, n_l1, n_tp, n_ranks = rep_stages[neighbour]
                    if neighbour < stage_idx:
                        rep_stages[neighbour][1] = l1
                    else:
                        rep_stages[neighbour][0] = l0
                    del rep_stages[stage_idx]
                    shrunk_variants.append(clone)
                    # undo for the other neighbour iteration
                    clone = _clone(base)
                for variant in shrunk_variants:
                    if not evicted:
                        yield ("tp_shrink" if variant[rep_idx][2] and len(variant[rep_idx][2]) == len(base[rep_idx][2]) else "boundary_recut", _finalize(variant))
                    else:
                        forbid = {
                            (r, s)
                            for r, (_rid2, _mb2, st2) in enumerate(base)
                            for s in range(len(st2))
                            if _rid2 == rid
                        }
                        for landed in _landing_placements(
                            evicted, variant, legal_tps, forbid
                        ):
                            kind = (
                                "tp_shrink"
                                if len(landed[rep_idx][2]) == len(base[rep_idx][2])
                                else "boundary_recut"
                            )
                            yield (kind, _finalize(landed))

        # C: whole-replica rearrange (always available).
        for clone in _rearranged_specs(
            base, rep_idx, survivors, legal_tps, num_layers,
            budget=max_rearrangements,
        ):
            yield ("replica_rearrange", _finalize(clone))
