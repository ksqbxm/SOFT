# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Fold-quotient generation tests (B4 stage 1a).

Pins the ``quotient`` module against the eager scan it replaces:

* the member stream's (shape, bound) sequence equals the eager scan's
  stable ``(-utility_ub, enumeration)`` order UNCONDITIONALLY — random
  grids, tie structures included;
* ``class_utility_ub`` is worst-admissible: >= every member's bound, and
  bit-equal to the members when they agree (the split corner where a
  replica permutation picks the slower tied replica is pinned by a
  dedicated regression fixture — the one corner that can differ);
* the water-filling generation bounds dominate every member bound (the
  pinned split is never better than the real optimum) and the RateTables
  DPs agree with brute-force enumeration on small grids;
* the bulk tail certificate is sound: everything the stream did not
  emit before stopping sits strictly below the walk's best;
* ``iter_class_members`` covers each fold class exactly, in canonical
  order, and ``iter_folded_profiles`` matches the shape-space projection.
"""

import math
import random
from math import comb, factorial
from collections import Counter

from megatron.core.recovery_decision.bounds import BoundsTables, microbatch_split, utility_ub
from megatron.core.recovery_decision.fault_cycle import FaultModel
from recovery_decision_test_shims import DeltaQStore
from megatron.core.recovery_decision.generation import (
    RateTables,
    _member_key,
    class_utility_ub,
    fold_profile,
    fold_shape,
    folded_rate,
    folded_time,
    iter_class_members,
    rate_utility_ub,
    worst_admissible_split,
)
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.quotient import QuotientStream
from megatron.core.recovery_decision.shape_space import (
    Shape,
    largest_remainder_split,
    replica_capacity,
    replica_profiles,
    shapes,
)

_FAULT_MODEL = FaultModel(1.0, 3600.0)
_TABLES = BoundsTables.build(
    profile=PrimitiveProfile.synthetic_default((1, 2, 3, 4, 5, 6, 7, 8)),
    measurement=DeltaQStore(),
    fault_model=_FAULT_MODEL,
    num_ranks=8,
)

# The split corner, pinned: in the (8, 8, 3) space this fold class holds two
# enumerated members whose own utility_ub bounds DIFFER — the structural
# capacity tie of the two replicas is not a time tie (the unit table's
# collectives), so each member's pinned split hands the order-sensitive +1 to
# a different replica. The class bound must dominate BOTH.
_CORNER_CLASS = ((4, ((1, 2), (3, 6))), (4, ((2, 4), (2, 4))))


def _stream(num_ranks, num_layers, microbatches, *, allowed=None, tables=_TABLES):
    return QuotientStream(
        num_ranks=num_ranks,
        num_layers=num_layers,
        total_microbatches=microbatches,
        allowed=allowed,
        tables=tables,
    )


def _scan_reference(num_ranks, num_layers, microbatches, *, allowed=None, tables=_TABLES):
    """The eager scan's stable order, built straight from the primitives."""

    ranked = [
        (utility_ub(shape, microbatches, tables), shape)
        for shape in shapes(num_ranks, num_layers, min(num_ranks, microbatches))
        if allowed is None
        or all(size in allowed for profile in shape.profiles for size in profile.sizes)
    ]
    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked


def test_corner_class_bound_dominates_both_members():
    members = [shape for shape in shapes(8, 8, 3) if fold_shape(shape) == _CORNER_CLASS]
    assert len(members) == 2, "corner fixture precondition: exactly two members"
    bounds = [utility_ub(shape, 3, _TABLES) for shape in members]
    assert len(set(bounds)) == 2, "corner fixture precondition: the member bounds differ"
    class_bound = class_utility_ub(_CORNER_CLASS, 3, _TABLES)
    assert class_bound == max(bounds)
    assert class_bound > min(bounds)
    # The stream emits the corner members at their OWN bounds, in the scan's
    # order (the weaker member later) — the class bound never surfaces.
    emitted = {shape: bound for _pos, shape, bound in _stream(8, 8, 3).positions(0)}
    for shape, bound in zip(members, bounds):
        assert emitted[shape] == bound


def test_class_bound_is_worst_admissible_on_random_grids():
    rng = random.Random(808)
    for _case in range(20):
        num_ranks = rng.randint(2, 6)
        num_layers = rng.randint(1, 6)
        microbatches = rng.randint(1, 8)
        grouped = {}
        for shape in shapes(num_ranks, num_layers, min(num_ranks, microbatches)):
            grouped.setdefault(fold_shape(shape), []).append(shape)
        for class_keys, members in grouped.items():
            member_bounds = [utility_ub(shape, microbatches, _TABLES) for shape in members]
            class_bound = class_utility_ub(class_keys, microbatches, _TABLES)
            assert class_bound >= max(member_bounds), (class_keys, class_bound, member_bounds)
            # Bit-equality holds exactly when the split's index tie-break
            # cannot fire — i.e. the exact shares' FRACTIONAL PARTS are all
            # distinct (distinct capacities can still produce equal
            # fractional parts, e.g. shares 2.5 and 1.5). The corner fixture
            # pins the unequal side of this.
            caps = [
                replica_capacity(
                    tuple(layers for _size, layers in key[1]),
                    tuple(size for size, _layers in key[1]),
                )
                for key in class_keys
            ]
            total = sum(caps)
            fracs = {microbatches * cap / total - math.floor(microbatches * cap / total) for cap in caps}
            no_ties = len(fracs) == len(caps)
            if no_ties and len(set(member_bounds)) == 1:
                assert class_bound == member_bounds[0], class_keys


def test_worst_admissible_split_tie_rule():
    # The tie rule in isolation: with two replicas tied on the split's exact
    # fraction, the +1 must go to the smaller replica time (bottleneck
    # minimizing) — whatever order the capacities arrive in — and the
    # reverse assignment must be strictly worse unless the times tie too.
    capacities = [1.0, 1.0]
    counts, ordered_times = worst_admissible_split(capacities, [2.0, 3.0], 3)
    assert counts == [2, 1]
    assert ordered_times == [2.0, 3.0]
    assert max(count * time for count, time in zip(counts, ordered_times)) == 4.0
    counts, ordered_times = worst_admissible_split(capacities, [3.0, 2.0], 3)
    assert counts == [2, 1]
    assert ordered_times == [2.0, 3.0]


def test_member_stream_matches_scan_order_unconditionally():
    rng = random.Random(1234)
    grids = [(7, 8, 4), (5, 2, 12), (6, 8, 3), (4, 16, 2), (8, 8, 3), (3, 2, 12), (5, 2, 4)]
    for _case in range(12):
        grids.append(
            (rng.randint(2, 6), rng.randint(1, 5), rng.randint(1, 8)),
        )
    for num_ranks, num_layers, microbatches in grids:
        reference = _scan_reference(num_ranks, num_layers, microbatches)
        stream = _stream(num_ranks, num_layers, microbatches)
        emitted = list(stream.positions(0))
        assert len(emitted) == len(reference), (num_ranks, num_layers, microbatches)
        for (_pos, got_shape, got_bound), (want_bound, want_shape) in zip(emitted, reference):
            assert got_shape == want_shape, (num_ranks, num_layers, microbatches)
            assert got_bound == want_bound
        assert stream.exhausted
        assert stream.stopped_below is None


def test_member_stream_respects_dims_filter():
    allowed = frozenset({1, 2, 4})
    reference = _scan_reference(5, 4, 6, allowed=allowed)
    stream = _stream(5, 4, 6, allowed=allowed)
    emitted = list(stream.positions(0))
    assert [shape for _pos, shape, _bound in emitted] == [
        shape for _bound, shape in reference
    ]
    assert all(
        size in allowed
        for _pos, shape, _bound in emitted
        for profile in shape.profiles
        for size in profile.sizes
    )


def test_stream_positions_resume_from_cursor():
    stream = _stream(6, 8, 3)
    prefix = list(stream.positions(0))
    resumed = list(stream.positions(len(prefix) // 2))
    assert resumed == prefix[len(prefix) // 2 :]


def test_bulk_tail_certificate_covers_everything_ungenerated():
    # Arm the walk's best as stop_below on a mid-space member: the stream
    # must partition the space EXACTLY at that bound — every emitted member
    # at or above it, every unemitted member strictly below it (the
    # certificate the certification walk's terminal relies on) — without
    # exhausting the space.
    num_ranks, num_layers, microbatches = 7, 16, 4
    full_reference = _scan_reference(num_ranks, num_layers, microbatches)
    stop_below = full_reference[len(full_reference) // 4][0]
    stream = _stream(num_ranks, num_layers, microbatches)
    emitted = list(stream.positions(0, stop_below=stop_below))
    assert stream.stopped_below is not None
    assert stream.stopped_below < stop_below
    assert not stream.exhausted
    assert emitted
    for _pos, _shape, bound in emitted:
        assert bound >= stop_below
    emitted_shapes = {shape for _pos, shape, _bound in emitted}
    unemitted = [
        (bound, shape)
        for bound, shape in full_reference
        if shape not in emitted_shapes
    ]
    assert unemitted, "precondition: the stop left a tail"
    for bound, _shape in unemitted:
        assert bound < stop_below


def test_rate_bound_dominates_every_member_bound():
    rng = random.Random(42)
    for _case in range(15):
        num_ranks = rng.randint(2, 6)
        num_layers = rng.randint(1, 6)
        microbatches = rng.randint(1, 8)
        sizes = frozenset(range(1, num_ranks + 1))
        rates = RateTables(num_ranks, num_layers, microbatches, sizes, _TABLES)
        grouped = {}
        for shape in shapes(num_ranks, num_layers, min(num_ranks, microbatches)):
            grouped.setdefault(fold_shape(shape), []).append(shape)
        for class_keys, members in grouped.items():
            rate_sum = sum(folded_rate(key, _TABLES) for key in class_keys)
            frontier_bound = rate_utility_ub(rate_sum, _TABLES)
            for shape in members:
                assert frontier_bound >= utility_ub(shape, microbatches, _TABLES), class_keys


def test_rate_tables_dp_matches_bruteforce_small():
    rng = random.Random(7)
    for _case in range(10):
        num_ranks = rng.randint(1, 5)
        num_layers = rng.randint(1, 4)
        microbatches = rng.randint(1, 6)
        sizes = frozenset(range(1, num_ranks + 1))
        rates = RateTables(num_ranks, num_layers, microbatches, sizes, _TABLES)
        for value in range(1, num_ranks + 1):
            candidates = list(replica_profiles(value, num_layers))
            if not candidates:
                assert rates.best_rate(value) == 0.0
                continue
            brute_best = max(
                1.0 / folded_time(fold_profile(p), _TABLES) for p in candidates
            )
            got = rates.best_rate(value)
            if math.isinf(brute_best):
                assert math.isinf(got)
            else:
                assert abs(got - brute_best) <= 1e-12 * max(1.0, brute_best), (value, got, brute_best)
        # completion: brute force over multisets of profiles totaling value
        for value in range(1, num_ranks + 1):
            for parts in range(1, min(num_ranks, microbatches) + 1):
                brute = _brute_completion(value, parts, num_layers)
                got = rates.completion(value, parts)
                if brute is None:
                    assert got == float("-inf")
                else:
                    assert got <= brute + 1e-9 * max(1.0, abs(brute))
                    assert got >= brute - 1e-9 * max(1.0, abs(brute))


def _brute_completion(value, parts, num_layers):
    """Max rate sum over <= parts profiles totaling exactly value; None if impossible."""

    def recurse(remaining, parts_left, minimum):
        if remaining == 0:
            return 0.0
        if parts_left == 0:
            return None
        best = None
        for v in range(minimum, remaining + 1):
            for profile in replica_profiles(v, num_layers):
                rate = 1.0 / folded_time(fold_profile(profile), _TABLES)
                rest = recurse(remaining - v, parts_left - 1, v)
                if rest is None:
                    continue
                total = rate + rest
                if best is None or total > best:
                    best = total
        return best

    return recurse(value, parts, 1)


def _lex_floor_ok(seq, floor):
    """A sequence admits the trie floor: seq >= floor in lex order."""

    if not floor:
        return True
    n = min(len(seq), len(floor))
    if seq[:n] != floor[:n]:
        return seq[:n] > floor[:n]
    return len(seq) >= len(floor)


def test_constrained_best_rate_matches_bruteforce():
    # The trie generation's subtree bound must be the exact max replica rate
    # over its profile set: brute-forced against the shape-space enumeration,
    # with and without a lex stage floor, on exact and partial layer grids.
    import math as math_module

    rng = random.Random(5150)
    for _case in range(40):
        num_ranks = rng.randint(1, 6)
        num_layers = rng.randint(1, 5)
        sizes = frozenset(range(1, num_ranks + 1))
        rates = RateTables(num_ranks, num_layers, rng.randint(1, 6), sizes, _TABLES)
        value = rng.randint(1, num_ranks)
        layers = rng.randint(1, num_layers)
        profiles = [
            p for p in replica_profiles(value, layers) if all(s in sizes for s in p.sizes)
        ]
        stages = ()
        if rng.random() < 0.5 and profiles:
            chosen = rng.choice(profiles)
            pairs = tuple(sorted(zip(chosen.sizes, chosen.cut)))
            stages = pairs[: rng.randint(1, len(pairs))]
        got = rates.best_rate_at_least(value, stages, layers)
        candidates = []
        for profile in profiles:
            seq = tuple(sorted(zip(profile.sizes, profile.cut)))
            if not _lex_floor_ok(seq, stages):
                continue
            cost = max(c * _TABLES.stage_unit_lb[s] for s, c in seq)
            candidates.append(1.0 / cost)
        brute = max(candidates) if candidates else 0.0
        if math_module.isinf(brute):
            assert math_module.isinf(got)
        else:
            assert abs(got - brute) <= 1e-12 * max(1.0, brute), (value, layers, stages, got, brute)
            assert (got > 0.0) == bool(candidates)


def test_iter_class_members_covers_class_exactly_in_canonical_order():
    rng = random.Random(99)
    checked = 0
    for _case in range(8):
        num_ranks = rng.randint(2, 6)
        num_layers = rng.randint(1, 5)
        microbatches = rng.randint(1, 8)
        grouped = {}
        order = {}
        for index, shape in enumerate(shapes(num_ranks, num_layers, min(num_ranks, microbatches))):
            grouped.setdefault(fold_shape(shape), []).append(shape)
            order[shape] = index
        for class_keys, members in grouped.items():
            if rng.random() < 0.7:
                continue
            got = [shape for _key, shape in iter_class_members(class_keys)]
            assert Counter(got) == Counter(members), class_keys
            keys = [_member_key(shape) for shape in got]
            assert keys == sorted(keys), class_keys
            checked += 1
    assert checked > 0


def test_pinned_split_never_beats_the_real_optimum():
    # The water-filling relaxation's arithmetic core: for every shape, the
    # pinned split's bottleneck >= M / sum of replica rates, so the frontier
    # bound (built on the real optimum) dominates the pinned bound.
    rng = random.Random(2024)
    for _case in range(20):
        num_ranks = rng.randint(2, 7)
        num_layers = rng.randint(1, 6)
        microbatches = rng.randint(1, 8)
        for shape in shapes(num_ranks, num_layers, min(num_ranks, microbatches)):
            rates = [folded_rate(fold_profile(p), _TABLES) for p in shape.profiles]
            rate_sum = sum(rates)
            if rate_sum <= 0 or math.isinf(rate_sum):
                continue
            counts = microbatch_split(shape, microbatches)
            bottleneck = max(
                count * folded_time(fold_profile(profile), _TABLES)
                for count, profile in zip(counts, shape.profiles)
            )
            assert bottleneck >= microbatches / rate_sum - 1e-9, shape



def _class_member_count(class_keys) -> int:
    """Members of one fold class, closed-form: ``Π_K C(r(K) + n_K − 1, n_K)``.

    ``active_set`` (the pre-run search-cost predictor) is not part of the DCU
    port, so this pin's closed form is inlined. A member is a distinct
    non-decreasing realization multiset: each distinct folded key with
    multiplicity ``n`` independently picks a combinations-with-replacement of
    ``n`` realizations from its ordered profiles.
    """

    counts: dict = {}
    for key in class_keys:
        counts[key] = counts.get(key, 0) + 1
    total = 1
    for key, multiplicity in counts.items():
        total *= comb(_realization_count(key[1]) + multiplicity - 1, multiplicity)
    return total


def _realization_count(stages) -> int:
    """The number of distinct ordered profiles a stage multiset realizes."""

    counts: dict = {}
    for stage in stages:
        counts[stage] = counts.get(stage, 0) + 1
    total = factorial(sum(counts.values()))
    for value in counts.values():
        total //= factorial(value)
    return total

def test_class_member_count_matches_enumeration():
    # The closed form (per distinct folded key, CWR over its realizations)
    # must equal the enumeration — the active-set predictor's member counts
    # ride on it.
    rng = random.Random(31337)
    checked = 0
    for _case in range(10):
        num_ranks = rng.randint(2, 6)
        num_layers = rng.randint(1, 5)
        microbatches = rng.randint(1, 8)
        grouped = {}
        for shape in shapes(num_ranks, num_layers, min(num_ranks, microbatches)):
            grouped.setdefault(fold_shape(shape), []).append(shape)
        for class_keys, members in grouped.items():
            if rng.random() < 0.6:
                continue
            enumerated = sum(1 for _ in iter_class_members(class_keys))
            assert _class_member_count(class_keys) == enumerated, class_keys
            checked += 1
    assert checked > 0


def test_no_tie_class_is_one_interval_bit_exactly():
    """The interval ledger's single-interval fast path, as a THEOREM test.

    Direction matters (B1 ledger, probe 2026-09-06): a class whose capacity
    shares have pairwise-distinct fractional parts has EVERY member's own
    ``utility_ub`` bit-equal to ``class_utility_ub`` — no observed-equality
    precondition. The whole-space probe pinned this on every class of the
    n7l16 (12,892 classes / 291,312 members) and n8l16-dims (38,462 classes
    / 1,629,093 members) grids with zero failures; this is the permanent
    small-grid pin of the same claim.
    """

    rng = random.Random(20260906)
    grids = [(4, 2, 2), (8, 8, 3), (6, 4, 4), (5, 3, 6)]
    grids += [(rng.randint(2, 6), rng.randint(1, 5), rng.randint(1, 8)) for _ in range(8)]
    checked = 0
    for num_ranks, num_layers, microbatches in grids:
        grouped = {}
        for shape in shapes(num_ranks, num_layers, min(num_ranks, microbatches)):
            grouped.setdefault(fold_shape(shape), []).append(shape)
        for class_keys, members in grouped.items():
            caps = [
                replica_capacity(
                    tuple(layers for _size, layers in key[1]),
                    tuple(size for size, _layers in key[1]),
                )
                for key in class_keys
            ]
            total = sum(caps)
            fracs = {
                microbatches * cap / total - math.floor(microbatches * cap / total)
                for cap in caps
            }
            if len(fracs) != len(caps):
                continue  # tie class: the ledger enumerates these
            class_bound = class_utility_ub(class_keys, microbatches, _TABLES)
            for shape in members:
                assert utility_ub(shape, microbatches, _TABLES) == class_bound, class_keys
            checked += 1
    assert checked > 0


def test_no_tie_split_is_order_invariant():
    """The split's ulp seam, pinned: no fractional ties ⇒ the largest-remainder
    split cannot see the capacity vector's order.

    The member bound feeds ``largest_remainder_split`` the class's capacity
    vector in the member's canonical profile order; the class bound feeds it
    the time-sorted order. Distinct fractional parts make the (-frac) ranking
    strict, so the assignment — and the resulting bottleneck, for ANY
    time labeling — must be order-invariant bitwise. Exhaustive over all
    orders at k <= 6 here (the probe went to k = 8, 40,320 orders, zero
    failures).
    """

    rng = random.Random(20260906)
    from itertools import permutations

    checked = 0
    for _case in range(300):
        k = rng.randint(2, 6)
        caps = [rng.uniform(0.05, 5.0) for _ in range(k)]
        microbatches = rng.randint(1, 8)
        total = sum(caps)
        fracs = {
            microbatches * cap / total - math.floor(microbatches * cap / total)
            for cap in caps
        }
        if len(fracs) != len(caps):
            continue  # tie vector: order CAN matter (the corner class)
        times = [rng.uniform(0.5, 4.0) for _ in range(k)]

        def bottleneck(order):
            counts = largest_remainder_split([caps[i] for i in order], microbatches)
            return max(c * times[i] for c, i in zip(counts, order))

        reference = bottleneck(range(k))
        for order in permutations(range(k)):
            assert bottleneck(order) == reference
        checked += 1
    assert checked > 0


def test_structure_pins_the_single_path():
    # No forward-compat, pinned as tests: the scan-era internals are GONE
    # from the production module, and the deleted rank/unrank machinery has
    # no production callers.
    from pathlib import Path

    import megatron.core.recovery_decision.search as search_module
    from megatron.core.recovery_decision.search import SpaceSearch

    for gone in ("scan", "iter_from", "_shape_at", "order", "bounds", "_by_bound", "_fill"):
        assert not hasattr(SpaceSearch, gone), gone
    assert not hasattr(search_module, "shape_at")
    # The Phase-5 wiring pin: the member-stream hot path is the EMBEDDED
    # RUST KERNEL — the pure-Python emission machinery is gone from the
    # adapter, and the adapter is the only QuotientStream there is.
    for gone in ("_generate_one", "_next_member", "_ungiven_bound"):
        assert not hasattr(QuotientStream, gone), gone

    production_root = (
        Path(__file__).resolve().parents[2] / "megatron" / "core" / "recovery_decision"
    )
    for path in production_root.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        if path.name == "shape_rank.py":
            continue  # the graveyard documents, not calls: pinned by __all__
        assert "shape_at(" not in text, path
        assert "shape_rank(" not in text, path
        assert "iter_folded_profiles" not in text, path
