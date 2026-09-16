# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The warm-start constructor: the U* family injected at the certify seam.

D3 level 1 (plan Phase 1): every record's candidate pool is seeded with
walk-free DP-derived members so the incumbent — and therefore the reported
gap — is honest from t=0. The family (O(records) materializations, dp >= 2
pool spec):

* **equilibrium** — the completion DP's max rate sum, backtraced into one
  profile per part through the replica-rate DP: the water-filling
  argmax class's canonical member;
* **aligned** — the source layout trimmed by the failed ranks (per-stage
  ``tp_ranks``), emptied stages folded into the first survivor: the
  zero-mismatch transport candidate.

A fastest-single member (the best dp=1 profile) is deliberately NOT a
family member — see :func:`family_shapes` for the exclusion argument.

Value-neutrality is structural: every member is a real dims-ok candidate of
the record's space, so injection only converts would-be pops into skips.
The served decision and utility face are therefore unmoved: an above-band
member is one the walk would materialize anyway, and a below-band member's
utility cannot beat the incumbent the constructor itself installed. The
walk's stop bound can only TIGHTEN (an injected member the walk would have
tier-A-stopped on becomes a present skip, so the cursor continues deeper);
admissibility is untouched either way. S0 measured zero certificate-face
movement across the 8-card family, and the measured gap₀ collapse (n8l8
1592.76 → 4.3e-8; n8l16 38% → 0.59%; n7l16 65% → 6.5%) is what the
frozen/certified rows report from t=0.

The DP backtraces ride on the tables' public API
(``RateTables.backtrace_profile`` / ``RateTables.completion_split``);
a stored DP value is exactly one compared candidate, so first-exact-match
backtraces are deterministic.
"""

from __future__ import annotations

from megatron.core.recovery_decision.bounds import BoundsTables
from megatron.core.recovery_decision.generation import RateTables
from megatron.core.recovery_decision.shape_space import (
    MIN_REPLICAS,
    ReplicaProfile,
    Shape,
    shape_dims_ok,
)


def _canonical_shape(profiles: list[ReplicaProfile]) -> Shape | None:
    if not profiles or len({profile.num_layers for profile in profiles}) != 1:
        return None
    ordered = sorted(profiles, key=lambda p: (-p.num_ranks, p.canonical_key))
    return Shape(tuple(ordered))


def family_shapes(
    record,
    allowed: frozenset[int] | None,
    tables: BoundsTables,
    rates_cache: dict,
) -> list[Shape]:
    """The U* family for one record: three walk-free dims-ok candidates.

    ``rates_cache`` (keyed by the record's space) is the caller's — the
    certifier keeps one per compile, so the DP tables build once per space.
    """

    survivors, layers, microbatches = record.space
    rates = rates_cache.get(record.space)
    if rates is None:
        sizes = allowed if allowed is not None else frozenset(range(1, survivors + 1))
        rates = rates_cache[record.space] = RateTables(
            survivors, layers, microbatches, sizes, tables
        )

    shapes_out: list[Shape] = []
    parts = rates.completion_split()
    profiles = [rates.backtrace_profile(part) for part in parts]
    if parts and len(parts) >= MIN_REPLICAS and all(profile is not None for profile in profiles):
        shape = _canonical_shape(profiles)
        if shape is not None:
            shapes_out.append(shape)
    # fastest-single (the dp=1 incumbent) is NOT injected: a single-replica
    # shape is outside the pool (MIN_REPLICAS). Single-replica classes
    # survive only as active_set's dp=1 exploration — a bound face, never a
    # served candidate — and a dp=1 utility is NOT a lower bound of the
    # dp>=2 pool's best (a lone big replica can outrun any split), so it is
    # not a u* source either.
    failed = set(record.delta)
    profiles = []
    viable = True
    for replica in record.source.replicas:
        sizes: list[int] = []
        cut: list[int] = []
        lost = 0
        for stage in replica.stages:
            if not stage.tp_ranks:
                viable = False  # unpopulated ownership: no aligned member
                break
            surviving_tp = tuple(rank for rank in stage.tp_ranks if rank not in failed)
            stage_layers = stage.layer_end - stage.layer_start
            if not surviving_tp:
                lost += stage_layers
                continue
            sizes.append(len(surviving_tp))
            cut.append(stage_layers)
        if not viable:
            break
        if sizes:
            cut[0] += lost  # emptied stages fold into the first survivor
            profiles.append(ReplicaProfile(sizes=tuple(sizes), cut=tuple(cut)))
    if viable and profiles:
        shape = _canonical_shape(profiles)
        if shape is not None:
            shapes_out.append(shape)

    # ``allowed is None`` means no model-dimension filter (the caller's
    # convention, same as ``_candidate_order``). The pool's dp >= 2 floor
    # filters the family last: an aligned trim down to one replica is not a
    # pool member.
    return [
        shape
        for shape in shapes_out
        if len(shape.profiles) >= MIN_REPLICAS
        and (allowed is None or shape_dims_ok(shape, allowed))
    ]


__all__ = ["family_shapes"]
