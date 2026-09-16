# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Class counting and template inversion over the ``shapes()`` space.

The canonical rank/unrank machinery (``shape_at``/``shape_rank``) that the
eager scan used to order its bound stream is gone with the scan — the
quotient trie emits members directly in canonical order. What remains:

* ``shape_count`` — the closed-form total (Vandermonde profile counts), the
  measurement scripts' yardstick for the space a compile did NOT touch.
* ``shape_of_template`` — the inverse of ``materialize`` + ``template_id``:
  recover the shape (and per-replica microbatch counts) from a
  ``TemplateID``, for targeted materialization of a selected structural key.

Both are pure functions of ``(num_ranks, num_layers, max_replicas)``.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import groupby
from math import comb

from megatron.core.recovery_decision.context import TemplateID
from megatron.core.recovery_decision.shape_space import (
    MAX_STAGES,
    MAX_TP_SIZE,
    MIN_REPLICAS,
    Shape,
    ReplicaProfile,
    partitions_desc,
)


@lru_cache(maxsize=None)
def _groups(part: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    return tuple((value, len(list(members))) for value, members in groupby(part))


@lru_cache(maxsize=None)
def _block_size(part: tuple[int, ...], num_layers: int) -> int:
    """Number of shapes in one ``(dp, partition)`` block of the enumeration."""

    size = 1
    for value, multiplicity in _groups(part):
        size *= comb(_profile_count(value, num_layers) + multiplicity - 1, multiplicity)
    return size


def _profile_count(num_ranks: int, num_layers: int) -> int:
    """|replica_profiles(v, L)| under the pool spec.

    Old uncapped closed form: C(v + L - 2, v - 1) (Vandermonde over all
    stage counts). The pool spec caps the stage count at ``MAX_STAGES`` and
    every ``sizes`` part at ``MAX_TP_SIZE`` (``cut`` parts stay unbounded),
    so the count is the explicit sum over pp of bounded-sizes compositions
    (inclusion-exclusion on parts above the TP cap) times free cut
    compositions.
    """

    total = 0
    for pp in range(1, min(MAX_STAGES, num_ranks, num_layers) + 1):
        sizes_count = 0
        for extra in range(pp + 1):
            remaining = num_ranks - extra * (MAX_TP_SIZE + 1)
            if remaining < pp:
                break
            sign = -1 if extra % 2 else 1
            sizes_count += sign * comb(pp, extra) * comb(remaining - 1, pp - 1)
        total += sizes_count * comb(num_layers - 1, pp - 1)
    return total


@lru_cache(maxsize=None)
def shape_count(num_ranks: int, num_layers: int, max_replicas: int) -> int:
    """Total number of canonically ordered shapes over ``(num_ranks, layers, cap)``.

    The pool spec's ``MIN_REPLICAS`` floor applies: dp = 1 partitions are
    not pool members and not counted.
    """

    if num_ranks <= 0 or num_layers <= 0 or max_replicas <= 0:
        return 0
    if num_ranks < MIN_REPLICAS or max_replicas < MIN_REPLICAS:
        return 0
    return sum(
        _block_size(part, num_layers)
        for dp in range(MIN_REPLICAS, min(num_ranks, max_replicas) + 1)
        for part in partitions_desc(num_ranks, dp)
    )


def shape_of_template(template_id: TemplateID) -> tuple[Shape, tuple[int, ...]]:
    """Invert ``materialize`` + ``template_id``: recover the shape and microbatches.

    Each template entry's stage triples give the replica's ``sizes`` and
    ``cut`` directly; the per-replica microbatch counts ride along inside the
    template. The profiles are re-sorted into the canonical shape order
    (rank count descending, then canonical key) — the template's own
    ``(microbatches, stages)`` sort order differs when equally structured
    replicas receive different microbatch counts through the
    largest-remainder loop.
    """

    entries = []
    for microbatches, stages in template_id.replicas:
        profile = ReplicaProfile(
            sizes=tuple(tp_size for _, _, tp_size in stages),
            cut=tuple(layer_end - layer_start for layer_start, layer_end, _ in stages),
        )
        entries.append((profile, microbatches))
    entries.sort(key=lambda entry: (-entry[0].num_ranks, entry[0].canonical_key))
    shape = Shape(tuple(profile for profile, _ in entries))
    return shape, tuple(microbatches for _, microbatches in entries)


def clear_compile_caches() -> None:
    """Drop the shape-index memos populated by one compile.

    Clears ``_groups`` and ``_block_size``. Keys are small integer grids;
    this is a predictability measure (no stale grid across recompiles), not
    a leak fix. Pure memoization: clearing is semantically neutral, and the
    compile's ``finally`` calls this exactly once at the end. Idempotent and
    harmless on ranks that never populated the caches.
    """

    _groups.cache_clear()
    _block_size.cache_clear()
    shape_count.cache_clear()


__all__ = ["clear_compile_caches", "shape_count", "shape_of_template"]
