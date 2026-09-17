# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The Python generation core of the fold quotient (B4): the reference
walk ``rust/walk_core`` ports, plus its three living consumers.

Production emission runs on the embedded Rust kernel through
``quotient.QuotientStream``; the kernel's DP, frontier, and emission order
are a 1:1 bit-exact port of the machinery here, pinned by the differential
harness (``measure_rust_differential``) and the stream golden. This module
keeps the Python faces that the kernel does not serve:

* ``RateTables`` — the generation DP (best single-replica rates, constrained
  tails, completability rate sums). Production consumer: the warm-start
  constructor (``warm_start.family_shapes`` backtraces the U* family through
  ``backtrace_profile``/``completion_split``).
* ``make_replica_entry`` / ``push_replica_roots`` / ``split_replica_state``
  — the frontier state machinery. Production consumer: the active-set
  predictor (``active_set.estimate_active_set``) walks the same trie
  expansion the kernel generates, counting instead of emitting.
* ``iter_class_members`` / ``_member_key`` / ``class_utility_ub`` — the
  canonical member-enumeration oracles the quotient suite and the
  measurement CLIs pin the kernel against.
* The fold algebra (``fold_profile``/``fold_shape``/``folded_*``) and the
  class/rate bounds (``class_utility_ub``/``rate_utility_ub``) shared by
  all of the above.

Everything here is pure scalar FP with fixed summation order (no
vectorization, no threads) and deterministic tuple ordering throughout —
the bit-exactness contract the kernel must match.
"""

from __future__ import annotations

import bisect
import itertools
import heapq
import math
from collections import Counter
from itertools import groupby
from typing import Iterator

from megatron.core.recovery_decision.bounds import (
    FP_SLACK,
    BoundsTables,
    erl_factor_at,
    erl_factor_grid,
)
from megatron.core.recovery_decision.shape_space import (
    MAX_STAGES,
    MAX_TP_SIZE,
    MIN_REPLICAS,
    ReplicaProfile,
    Shape,
    largest_remainder_split,
)

_NEG_INF = float("-inf")
FoldKey = tuple[int, tuple[tuple[int, int], ...]]  # (num_ranks, sorted stage pairs)
# Covers the ``M / (count * T)`` vs ``1 / T`` double-division seam of the
# collapse above (a handful of ulps); FP_SLACK-sized pads stay reserved for
# the series seam they already cover in ``bounds``.
RATE_FP_PAD = 1.0 + 1e-12


def fold_profile(profile: ReplicaProfile) -> FoldKey:
    """The permutation-invariant projection of one replica profile."""

    return (profile.num_ranks, tuple(sorted(zip(profile.sizes, profile.cut))))


def fold_shape(shape: Shape) -> tuple[FoldKey, ...]:
    """The fold class of a shape: its folded profiles, canonically sorted."""

    return tuple(sorted(fold_profile(profile) for profile in shape.profiles))


def folded_capacity(key: FoldKey) -> float:
    """``shape_space.replica_capacity`` on a folded profile (max is order-free)."""

    return 1.0 / max(layers / size for size, layers in key[1])


def folded_time(key: FoldKey, tables: BoundsTables) -> float:
    """The replica time floor ``max(layers * unit[tp])`` (order-free)."""

    unit = tables.stage_unit_lb
    return max(layers * unit[size] for size, layers in key[1])


def folded_rate(key: FoldKey, tables: BoundsTables) -> float:
    """``1 / folded_time``: the water-filling rate of one folded profile."""

    time = folded_time(key, tables)
    if time == 0.0:
        return float("inf")
    if math.isinf(time):
        return 0.0
    return 1.0 / time


def worst_admissible_split(capacities, times, total_microbatches: int) -> tuple[list[int], list[float]]:
    """The class's worst-admissible split: ``largest_remainder_split`` on a
    time-sorted capacity vector, so the split's stable index tie-break
    resolves capacity-fraction ties toward the smallest replica time.

    The single ``largest_remainder_split`` definition does the arithmetic;
    only the vector order (hence the tie order) is class-canonical. Returns
    the counts and the times they multiply, index-aligned.
    """

    order = sorted(range(len(capacities)), key=lambda index: times[index])
    counts = largest_remainder_split([capacities[index] for index in order], total_microbatches)
    return counts, [times[index] for index in order]


def class_utility_ub(class_keys: tuple[FoldKey, ...], total_microbatches: int, tables: BoundsTables) -> float:
    """The worst-admissible utility bound over every member of one fold class.

    ``>=`` every member's EXACT utility bound (the tie rule maximizes the
    roofline ``q``, and ``q * factor(q)`` is non-decreasing in ``q`` under
    the same guard that makes the credit-corrected factor admissible — see
    ``bounds.credit_factor_ub``); equal to every member's stepped bound
    bit-for-bit when no capacity fraction ties. The tail composition is
    ``bounds.q_post_ub``'s verbatim, with the credit-corrected erl factor
    looked up on the shared step grid.
    """

    capacities = [folded_capacity(key) for key in class_keys]
    times = [folded_time(key, tables) for key in class_keys]
    counts, ordered_times = worst_admissible_split(capacities, times, total_microbatches)
    bottleneck_lb = max(count * time for count, time in zip(counts, ordered_times))
    if not math.isfinite(bottleneck_lb) or bottleneck_lb <= 0.0:
        return math.inf
    q_ub = total_microbatches * tables.micro_batch_size / bottleneck_lb
    return (
        q_ub
        * erl_factor_at(erl_factor_grid(tables, total_microbatches=total_microbatches), q_ub)
        * FP_SLACK
    )


def rate_utility_ub(
    rate_sum: float, tables: BoundsTables, total_microbatches: int | None = None
) -> float:
    """The water-filling utility bound at one rate sum (the frontier's value).

    ``rate_sum * mbs * factor * FP_SLACK * RATE_FP_PAD``: with the
    relaxed real split the bottleneck floor is ``M / rate_sum`` and
    ``q_post_ub``'s ``M / bottleneck`` collapses to ``rate_sum`` — so the
    rate face reads off neither ``M``
    nor the split (the Rust kernel's signature agrees). Any pinned integer
    split of the same replicas has bottleneck at least ``M / rate_sum``, so
    this dominates every member bound above it — ``RATE_FP_PAD`` covers
    the double-division seam where ``M / (count * T)`` and ``1 / T`` round
    to adjacent ulps (the pad is pure documentation-grade slack: looseness
    costs speed, never soundness). ``total_microbatches`` is read ONLY by
    the credit-corrected erl factor (the pause credit is one iteration,
    ``M * micro_batch_size`` samples); it may be ``None`` exactly when the
    factor cannot vary (uncalibrated ``r_const == 0``, where the factor is
    the constant ``MTTF`` — bit-identical to the pre-credit bound).
    """

    if not rate_sum > 0.0:
        return math.inf
    # The rate face is microbatch slots per second; scaling by the samples a
    # microbatch carries reaches the package's samples-per-second unit.
    q_ub = rate_sum * tables.micro_batch_size
    if total_microbatches is None:
        factor = tables.mean_time_to_failure()
    else:
        factor = erl_factor_at(
            erl_factor_grid(tables, total_microbatches=total_microbatches), q_ub
        )
    return q_ub * factor * FP_SLACK * RATE_FP_PAD


def capacity_time_budget(
    threshold: float, tables: BoundsTables, total_microbatches: int
) -> float:
    """The armed threshold's time budget (the capacity prune's arithmetic).

    A member at or above ``threshold`` has ``q >= threshold / (f0 * pads)``
    — the factor grid is non-increasing, ``f0`` its maximum, the pads the
    bound faces' own — hence a bottleneck of at most ``M * micro_batch_size
    / q_min == T``. Exact when ``r_const == 0``, conservative (looser, so
    still sound) beyond. The kernel's ``next_member`` arms with the same
    expression, operation for operation.
    """

    grid = erl_factor_grid(tables, total_microbatches=total_microbatches)
    return (
        total_microbatches
        * tables.micro_batch_size
        * grid[1][0]
        * FP_SLACK
        * RATE_FP_PAD
        / threshold
    )


class RateTables:
    """Per-space generation DP: best single-replica rates and completions.

    ``best_rate[v]`` is the maximal ``1 / max(layers * unit[tp])`` over every
    dims-ok folded profile of ``v`` ranks (enumerating
    ``|replica_profiles(v, L)|`` is infeasible at production sizes — the
    minimax DP over (ranks, layers, stage) is the exact same maximum).
    ``best_rate_at_least(value, stages)`` is the same maximum restricted to
    profiles whose stage sequence is lexicographically >= ``stages`` — the
    bound a slot's REMAINING yields admit after the sequence was already
    generated, which is what lets the generation frontier's top descend with
    the yields instead of freezing at the slot's first (fastest) bound.
    ``completion(value, parts)`` is the maximal rate sum of at most ``parts``
    folded profiles totaling exactly ``value`` ranks. All are pure functions
    of ``(num_ranks, num_layers, sizes, tables)``.
    """

    def __init__(
        self,
        num_ranks: int,
        num_layers: int,
        total_microbatches: int,
        sizes: frozenset[int],
        tables: BoundsTables,
    ) -> None:
        unit = tables.stage_unit_lb
        inf = math.inf
        self._unit = unit
        self._num_layers = num_layers
        self._total_microbatches = total_microbatches
        # f[v][l]: minimal max-stage-cost of a dims-ok folded profile with
        # v ranks over l layers over at most MAX_STAGES stages (the pool
        # spec). Computed per exact stage count k, then collapsed — values
        # identical to the uncapped table whenever min(v, l) <= MAX_STAGES.
        # The per-k table stays for the warm-start backtrace; the collapsed
        # face is what the rate readers and the Rust kernel share (bit-exact:
        # both collapse with exact min).
        max_k = min(MAX_STAGES, num_layers, num_ranks)
        fk = [
            [[inf] * (max_k + 1) for _ in range(num_layers + 1)]
            for _ in range(num_ranks + 1)
        ]
        fk[0][0][0] = 0.0
        ordered_sizes = sorted(
            size for size in sizes if 1 <= size <= num_ranks and size <= MAX_TP_SIZE
        )
        for ranks in range(1, num_ranks + 1):
            for layers in range(1, num_layers + 1):
                for k in range(1, max_k + 1):
                    best = inf
                    for size in ordered_sizes:
                        if size > ranks:
                            break
                        unit_cost = unit[size]
                        previous = fk[ranks - size]
                        for stage_layers in range(1, layers + 1):
                            candidate = previous[layers - stage_layers][k - 1]
                            if candidate >= best:
                                continue
                            cost = stage_layers * unit_cost
                            if cost >= best:
                                break  # stage costs only grow with stage_layers
                            if cost > candidate:
                                candidate = cost
                            best = candidate
                    fk[ranks][layers][k] = best
        # The prefix-min over the stage count: f_cap[v][l][k] dominates the
        # exact-k table for every k' <= k, and f_cap[..][..][max_k] is the
        # collapsed face bit-for-bit (the same mins, chained) — the stage
        # budget the frontier queries with is this table's middle index.
        f_cap = [
            [list(itertools.accumulate(column, min)) for column in row]
            for row in fk
        ]
        f = [[column[max_k] for column in row] for row in f_cap]
        self._f_k = fk
        self._f_cap = f_cap
        self._max_k = max_k
        best_rate = [0.0] * (num_ranks + 1)
        for ranks in range(1, num_ranks + 1):
            floor_cost = f[ranks][num_layers]
            if floor_cost == inf:
                best_rate[ranks] = 0.0  # no dims-ok profile exists
            elif floor_cost == 0.0:
                best_rate[ranks] = inf
            else:
                best_rate[ranks] = 1.0 / floor_cost
        self._best_rate = best_rate
        self._f = f
        # The lex-ordered (tp, layers) pair grid every profile draws from.
        self._pairs = tuple(
            sorted(
                (size, layers)
                for size in ordered_sizes
                for layers in range(1, num_layers + 1)
            )
        )
        # B[v][l]: the maximal replica rate (1 / minimal max-stage-cost) over
        # ALL folded profiles of exactly v ranks and l layers — f's minimax
        # on the exact (v, l) grid. The replica rate is 1/max(stage costs),
        # NEVER a sum of per-stage rates: the minimax composition is the
        # only admissible one.
        self._best_all = tuple(
            tuple(
                0.0 if f[v][l] == inf else (inf if f[v][l] == 0.0 else 1.0 / f[v][l])
                for l in range(num_layers + 1)
            )
            for v in range(num_ranks + 1)
        )
        # Costs (``_constrained_walk``) and rates (``best_rate_at_least``)
        # memoize SEPARATELY: a shared map type-confuses the two whenever a
        # walk's suffix key collides with an entry's floor key — a cost read
        # back as a rate (or the reverse) corrupts the subtree bound.
        self._cost_memo: dict = {}
        self._rate_memo: dict = {}
        # g[v][p]: maximal rate sum of at most p parts totaling exactly v —
        # the replica-count cap is min(N, M) (one rank and one microbatch
        # per replica; every replica covers all layers, so L does not bound
        # the replica count).
        max_parts = min(num_ranks, total_microbatches)
        g = [[_NEG_INF] * (max_parts + 1) for _ in range(num_ranks + 1)]
        for parts in range(max_parts + 1):
            g[0][parts] = 0.0
        for value in range(1, num_ranks + 1):
            for parts in range(1, max_parts + 1):
                best = g[value][parts - 1]
                for part in range(1, value + 1):
                    rate = best_rate[part]
                    if rate <= 0.0:
                        continue
                    rest = g[value - part][parts - 1]
                    if rest == _NEG_INF:
                        continue
                    candidate = rate + rest
                    if candidate > best:
                        best = candidate
                g[value][parts] = best
        self._completion_table = g
        # gf[v][p][m]: like g but every part's rank value is >= m — the
        # canonical fold-key order forces later replicas to be at least as
        # large as the current slot's value, which is what keeps the
        # frontier's completion term tight for deep partial classes.
        gf = [
            [[_NEG_INF] * (num_ranks + 2) for _ in range(max_parts + 1)]
            for _ in range(num_ranks + 1)
        ]
        for min_value in range(num_ranks, 0, -1):
            rate_m = best_rate[min_value]
            for value in range(0, num_ranks + 1):
                for parts in range(0, max_parts + 1):
                    best = gf[value][parts][min_value + 1]
                    if value == 0:
                        best = max(best, 0.0)
                    elif parts >= 1 and min_value <= value and rate_m > 0.0:
                        rest = gf[value - min_value][parts - 1][min_value]
                        if rest > _NEG_INF and rate_m + rest > best:
                            best = rate_m + rest
                    gf[value][parts][min_value] = best
        self._completion_at_least_table = gf
        self._max_parts = max_parts
        # capacity_completion tables keyed by the time budget's bit pattern
        # (one budget per armed drain; an incumbent update re-keys).
        self._capacity_cache: dict[str, list[list[list[int]]]] = {}
        self.tables = tables
        self.num_ranks = num_ranks
        self.num_layers = num_layers
        self.total_microbatches = total_microbatches

    def pair_successor(self, pair: tuple[int, int]) -> tuple[int, int] | None:
        """The lex-next pair on the grid, or None past the last one."""

        index = bisect.bisect_right(self._pairs, pair)
        return self._pairs[index] if index < len(self._pairs) else None

    def best_rate(self, value: int) -> float:
        """The maximal single-replica rate over folded profiles of ``value`` ranks."""

        return self._best_rate[value]

    def best_rate_at_least(
        self,
        value: int,
        stages: tuple[tuple[int, int], ...],
        layers: int | None = None,
        max_stages: int = MAX_STAGES,
    ) -> float:
        """Max replica rate over profiles of ``value`` ranks covering ``layers``
        layers (default: all) whose non-decreasing stage sequence is lex >=
        ``stages`` and whose stage count is at most ``max_stages`` (the pool
        cap's remaining budget — the default is the unconstrained old face
        bit-for-bit). A profile's rate is ``1 / max(stage costs)`` — the
        walk composes COSTS with ``max`` and minimizes; converting to a rate
        happens only at the boundary. ``0.0`` marks an infeasible grid (unit
        costs are positive, so every real rate is > 0).
        """

        if value <= 0 or value >= len(self._best_all):
            return 0.0
        layers = self._num_layers if layers is None else layers
        if not stages:
            cost = self._f_cap[value][layers][min(max_stages, self._max_k)]
            return 0.0 if cost == math.inf else (math.inf if cost == 0.0 else 1.0 / cost)
        key = (value, layers, stages, max_stages)
        memo = self._rate_memo.get(key)
        if memo is None:
            cost = self._constrained_walk(value, layers, stages, max_stages)
            memo = 0.0 if cost == math.inf else (math.inf if cost == 0.0 else 1.0 / cost)
            self._rate_memo[key] = memo
        return memo

    def _constrained_walk(
        self, ranks: int, layers: int, floor: tuple[tuple[int, int], ...], k_budget: int
    ):
        """Minimal max-stage-cost over profiles of (ranks, layers), sequence
        lex >= ``floor`` and stage count at most ``k_budget``. Costs compose
        with ``max``; the recursion minimizes.
        """

        key = (ranks, layers, floor, k_budget)
        memo = self._cost_memo.get(key)
        if memo is not None:
            return memo
        # A profile of a nonzero grid needs at least one stage: an exhausted
        # budget is infeasible.
        if k_budget <= 0:
            self._cost_memo[key] = math.inf
            return math.inf
        first = floor[0]
        rest = floor[1:]
        best = math.inf
        for size, stage_layers in self._pairs:
            pair = (size, stage_layers)
            if pair < first:
                continue
            if size > ranks or stage_layers > layers:
                continue
            cost = stage_layers * self._unit[size]
            if size == ranks and stage_layers == layers:
                if cost < best:
                    best = cost
            elif size < ranks and stage_layers < layers:
                if pair > first or not rest:
                    # strictly past the floor's first pair (or no floor rest
                    # left): the sequence tail is unconstrained within the
                    # remaining budget
                    tail_cost = self._f_cap[ranks - size][layers - stage_layers][
                        min(k_budget - 1, self._max_k)
                    ]
                else:
                    tail_cost = self._constrained_walk(
                        ranks - size, layers - stage_layers, rest, k_budget - 1
                    )
                if tail_cost == math.inf:
                    continue
                candidate = cost if cost > tail_cost else tail_cost
                if candidate < best:
                    best = candidate
        self._cost_memo[key] = best
        return best

    def completion(self, value: int, parts: int) -> float:
        """The maximal rate sum over at most ``parts`` parts totaling ``value``."""

        if value == 0:
            return 0.0
        if value < 0 or parts <= 0:
            return _NEG_INF
        return self._completion_table[value][parts]

    def completion_at_least(self, value: int, parts: int, min_part: int) -> float:
        """``completion`` restricted to parts whose rank value is >= ``min_part``
        (the canonical fold-key order's constraint on later replicas)."""

        if value == 0:
            return 0.0
        if value < 0 or parts <= 0 or min_part > value:
            return _NEG_INF
        min_part = max(1, min_part)
        return self._completion_at_least_table[value][parts][min_part]

    def capacity_completion(
        self, value: int, parts: int, min_part: int, t_budget: float
    ) -> int:
        """The integer-capacity completion of one time budget: the maximal
        ``sum(floor(T / t_r))`` over future replicas — at most ``parts``
        parts totaling ``value`` ranks, each of rank value >= ``min_part``
        (the canonical order's constraint; ``gf``'s shape with the rate-sum
        edge weight swapped for the floor capacity, every part priced at
        its CHEAPEST possible time). A NECESSARY condition only: looser
        than any pinned split rule, which is exactly what makes pruning by
        it sound.
        """

        if value == 0:
            return 0
        if value < 0 or parts <= 0 or min_part > value:
            return 0
        key = float(t_budget).hex()  # the bit-pattern key
        table = self._capacity_cache.get(key)
        if table is None:
            table = self._build_capacity_table(t_budget)
            self._capacity_cache[key] = table
        return max(table[value][min(parts, self._max_parts)][max(1, min_part)], 0)

    def _build_capacity_table(self, t_budget: float) -> list[list[list[int]]]:
        # cap[value][parts][min_value] — gf's recurrence with the floor
        # capacity weight (an infeasible part carries weight 0).
        num_ranks = self.num_ranks
        weights = [
            math.floor(t_budget / self._f_cap[value][self.num_layers][self._max_k])
            for value in range(num_ranks + 1)
        ]
        cap = [
            [[-1] * (num_ranks + 2) for _ in range(self._max_parts + 1)]
            for _ in range(num_ranks + 1)
        ]
        for min_value in range(num_ranks, 0, -1):
            weight = weights[min_value]
            for value in range(0, num_ranks + 1):
                for parts in range(0, self._max_parts + 1):
                    best = cap[value][parts][min_value + 1]
                    if value == 0:
                        best = max(best, 0)
                    elif parts >= 1 and min_value <= value:
                        rest = cap[value - min_value][parts - 1][min_value]
                        if rest >= 0:
                            best = max(best, weight + rest)
                    cap[value][parts][min_value] = best
        return cap

    def backtrace_profile(self, ranks: int) -> ReplicaProfile | None:
        """One profile of ``ranks`` ranks covering all layers at the collapsed
        ``f`` value, with at most ``MAX_STAGES`` stages (the pool spec).

        Walks the per-stage-count table ``_f_k``: the target stage count is the
        smallest argmin ``k`` (deterministic), and each step must match the
        exact-``k`` recurrence. A stored DP value is exactly one compared
        candidate, so first-exact-match backtraces are deterministic.
        """

        f = self._f
        fk = self._f_k
        max_k = self._max_k
        if f[ranks][self._num_layers] == math.inf:
            return None
        target = f[ranks][self._num_layers]
        target_k = next(
            k for k in range(1, max_k + 1) if fk[ranks][self._num_layers][k] == target
        )
        sizes = sorted({pair[0] for pair in self._pairs})
        stages: list[tuple[int, int]] = []
        r, l, k = ranks, self._num_layers, target_k
        while r > 0:
            placed = False
            for size in sizes:
                if size > r:
                    break
                for stage_layers in range(1, l + 1):
                    previous = fk[r - size][l - stage_layers][k - 1]
                    if previous == math.inf:
                        continue
                    cost = stage_layers * self._unit[size]
                    candidate = cost if cost > previous else previous
                    if candidate == fk[r][l][k]:
                        stages.append((size, stage_layers))
                        r -= size
                        l -= stage_layers
                        k -= 1
                        placed = True
                        break
                if placed:
                    break
            if not placed:
                return None
        return ReplicaProfile(sizes=tuple(s for s, _ in stages), cut=tuple(c for _, c in stages))

    def completion_split(self) -> list[int]:
        """The part multiset of the completion DP's max rate sum (deterministic)."""

        g = self._completion_table
        num_ranks = self.num_ranks
        best_parts, best_sum = 0, -math.inf
        for parts in range(MIN_REPLICAS, len(g[0])):
            if g[num_ranks][parts] > best_sum:
                best_sum, best_parts = g[num_ranks][parts], parts
        if best_sum == -math.inf:
            return []
        part_values: list[int] = []
        value, parts = num_ranks, best_parts
        while value > 0:
            advanced = False
            for part in range(1, value + 1):
                rate = self.best_rate(part)
                if rate <= 0.0:
                    continue
                rest = g[value - part][parts - 1]
                if rest == -math.inf:
                    continue
                if rate + rest == g[value][parts]:
                    part_values.append(part)
                    value -= part
                    parts -= 1
                    advanced = True
                    break
            if not advanced:
                parts -= 1  # g[value][parts] == g[value][parts-1]: the cap was slack
                if parts <= 0:
                    return []
        return part_values

    @property
    def pairs(self) -> tuple[tuple[int, int], ...]:
        """The lex-ordered (tp, layers) pair grid profiles draw from."""

        return self._pairs


def _realizations(key: FoldKey) -> tuple[ReplicaProfile, ...]:
    """Every ordered profile realizing a folded profile, canonical-key ascending.

    Multiset permutations of the stage pairs in pair-sequence lex order —
    which is exactly ``ReplicaProfile.canonical_key`` order (the pair
    sequence IS the (sizes, cut) pair).
    """

    stages = key[1]

    def permutations(items):
        if not items:
            yield ()
            return
        for index in range(len(items)):
            if index and items[index] == items[index - 1]:
                continue
            rest = items[:index] + items[index + 1 :]
            for tail in permutations(rest):
                yield (items[index],) + tail

    return tuple(
        ReplicaProfile(
            sizes=tuple(size for size, _layers in permutation),
            cut=tuple(layers for _size, layers in permutation),
        )
        for permutation in permutations(stages)
    )


def _member_key(shape: Shape) -> tuple:
    """The shape's position key in the canonical ``shapes()`` enumeration.

    ``(dp, part-descending, per-group profile-key sequences)``: dp asc,
    partitions in ``partitions_desc`` order (descending lex, encoded as
    negated tuples), then the per-run-length-group choices in
    ``itertools.product`` order (group 0 most significant). Comparing two
    shapes by this key reproduces their enumeration order.
    """

    part = tuple(-profile.num_ranks for profile in shape.profiles)
    sequences = tuple(
        tuple(profile.canonical_key for profile in members)
        for _value, members in groupby(shape.profiles, key=lambda profile: profile.num_ranks)
    )
    return (len(shape.profiles), part, sequences)


def iter_class_members(class_keys: tuple[FoldKey, ...]) -> Iterator[tuple[tuple, Shape]]:
    """Yield every member shape of one fold class in canonical order, keyed.

    The class's folded profiles group by rank value (descending — the
    partition's run-length groups); within a group, member choices are
    non-decreasing (by canonical key) ordered-profile tuples whose folded
    multiset is the group's; groups combine in product order (group 0 most
    significant) — the canonical enumeration restricted to this class.
    """

    groups: list[tuple[int, tuple[FoldKey, ...]]] = [
        (value, tuple(members)) for value, members in groupby(class_keys, key=lambda key: key[0])
    ]
    groups.reverse()  # class keys ascend by rank value; parts enumerate descending

    def group_tuples(target: tuple[FoldKey, ...]):
        count = len(target)

        def recurse(position: int, minimum, remaining: Counter):
            if position == count:
                yield ()
                return
            candidates = []
            for key, available in remaining.items():
                if available <= 0:
                    continue
                for profile in _realizations(key):
                    if profile.canonical_key >= minimum:
                        candidates.append((key, profile))
            candidates.sort(key=lambda item: item[1].canonical_key)
            for key, profile in candidates:
                remaining[key] -= 1
                for tail in recurse(position + 1, profile.canonical_key, remaining):
                    yield (profile,) + tail
                remaining[key] += 1

        yield from recurse(0, (), Counter(target))

    def product(level: int, chosen: list):
        if level == len(groups):
            profiles = sorted(
                (profile for group in chosen for profile in group),
                key=lambda profile: (-profile.num_ranks, profile.canonical_key),
            )
            shape = Shape(tuple(profiles))
            yield _member_key(shape), shape
            return
        for group in group_tuples(groups[level][1]):
            chosen.append(group)
            yield from product(level + 1, chosen)
            chosen.pop()

    yield from product(0, [])


def make_replica_entry(
    rates: RateTables,
    num_ranks: int,
    cap: int,
    value: int,
    ranks_left: int,
    layers_left: int,
    pair_floor: tuple[tuple[int, int], ...],
    partial: tuple[tuple[int, int], ...],
    node: tuple[FoldKey, ...],
    rate_sum: float,
    ranks_done: int,
    armed_t: float | None = None,
):
    """The frontier entry for one replica state, or None when infeasible.

    The subtree bound's replica term is the best rate over the REMAINING
    (ranks_left, layers_left) grid under the floor — not the replica's
    original rank count. The completed state (0, 0) carries the finished
    replica's exact rate: its class is still open, so the rate belongs to
    this state's subtree bound (it only joins ``rate_sum`` when the state
    pops). ``0.0`` from the constrained DP marks an infeasible grid.

    Pool spec (mirrors the kernel's ``make_entry`` guards): a replica spans
    at most ``MAX_STAGES`` stages (each pair is one stage), and a first part
    that already totals every rank could only ever close a single-part
    class — outside ``MIN_REPLICAS``, pruned here rather than dropped at
    completion.
    """

    if len(partial) > MAX_STAGES:
        return None
    if not node and ranks_done + value == num_ranks:
        return None
    if ranks_left == 0 and layers_left == 0:
        replica_bound = folded_rate((value, partial), rates.tables)
    else:
        # The stage budget the pool cap leaves this replica (mirrors the
        # kernel's make_entry): the DP query aggregates only profiles with
        # at most MAX_STAGES - len(partial) future stages — every subtree
        # completion respects the cap, so the restricted aggregate is still
        # an upper bound on the achievable rates.
        replica_bound = rates.best_rate_at_least(
            ranks_left, pair_floor, layers_left, MAX_STAGES - len(partial)
        )
        if partial:
            # The trie-prefix bottleneck (mirrors the kernel's make_entry):
            # the fold rate is 1 / the replica's max stage cost (fk is
            # minimax), and a completion keeps every stage the prefix
            # already fixed — so the prefix's most expensive stage alone
            # caps every completion's rate. min() with the DP's
            # remaining-grid term: both are upper bounds, so the tighter
            # one is too (and the completed state's folded_rate is exactly
            # this cap).
            worst = max(layers * rates._unit[size] for size, layers in partial)
            prefix_rate = 1.0 / worst
            if prefix_rate < replica_bound:
                replica_bound = prefix_rate
        if replica_bound <= 0.0:
            return None
    room = cap - len(node)
    if room == 0:
        return None
    if armed_t is not None:
        # The integer-capacity feasibility gate (mirrors the kernel's
        # make_entry; armed stops only). The relaxed water-filling bound
        # lets microbatches split as reals and ignores that every active
        # replica owes at least one INTEGER microbatch; allowing ARBITRARY
        # integer splits is already looser than the pinned
        # largest-remainder rule, so when even that loose problem cannot
        # deliver the threshold's time budget, no member of this subtree
        # reaches the threshold: J >= threshold => q >= threshold/MTTF' =>
        # bottleneck <= T; a member with bottleneck <= T has c_r >= 1 with
        # c_r * t_r <= T (so floor(T/t_r) >= 1) and M = sum(c_r) <=
        # sum(floor(T/t_r)) — the contrapositive prunes, and the pruned
        # members are STRICTLY below the threshold, so a strict-SC2
        # equality materialization can never lose a winner.
        capacity = 0
        for key in node:
            floors = math.floor(armed_t / folded_time(key, rates.tables))
            if floors < 1:
                return None
            capacity += floors
        if partial:
            current_lb = max(layers * rates._unit[size] for size, layers in partial)
        else:
            current_lb = rates._f_cap[value][rates.num_layers][rates._max_k]
        floors = math.floor(armed_t / current_lb)
        if floors < 1:
            return None
        capacity += floors
        if capacity < rates.total_microbatches:
            capacity += rates.capacity_completion(
                num_ranks - ranks_done - value, room - 1, value, armed_t
            )
            if capacity < rates.total_microbatches:
                return None
    completion = rates.completion_at_least(num_ranks - ranks_done - value, room - 1, value)
    if completion == _NEG_INF:
        return None
    bound = rate_utility_ub(
        rate_sum + replica_bound + completion,
        rates.tables,
        rates._total_microbatches,
    )
    return (
        -bound,
        0,
        value,
        ranks_left,
        layers_left,
        pair_floor,
        partial,
        node,
        rate_sum,
        ranks_done,
    )


def push_replica_roots(
    frontier: list,
    rates: RateTables,
    num_ranks: int,
    cap: int,
    node: tuple[FoldKey, ...],
    rate_sum: float,
    ranks_done: int,
    value_floor: int,
    value_stages: tuple[tuple[int, int], ...],
    armed_t: float | None = None,
) -> None:
    """Push one replica-root state per rank value the next replica may take.

    The canonical fold-key order fixes the value floor (values never
    decrease) and, for a repeat of the previous replica's value, the
    stage-sequence floor (never lex-decreasing).
    """

    remaining = num_ranks - ranks_done
    if cap == len(node):
        # No replica slot left to open: every root dies on the same
        # make_entry guard — the loop bound, hoisted (the kill condition is
        # node-only).
        return
    for value in range(value_floor, min(remaining, num_ranks) + 1):
        pair_floor = value_stages if value == value_floor else ()
        entry = make_replica_entry(
            rates,
            num_ranks,
            cap,
            value,
            value,
            rates.num_layers,
            pair_floor,
            (),
            node,
            rate_sum,
            ranks_done,
            armed_t,
        )
        if entry is not None:
            heapq.heappush(frontier, entry)


def split_replica_state(rates: RateTables, num_ranks: int, cap: int, entry, armed_t=None):
    """The children of one unfinished replica state (never a completed one).

    An empty floor is the unconstrained tail: it branches over every
    feasible pair (each child's floor ``(q,)`` keeps the pairs
    non-decreasing). A non-empty floor splits in two: one child pins the
    floor's first pair (the floor's rest carries over, and when exhausted
    the tail still owes pairs >= the pair just pinned), the other strictly
    passes it. All children's bounds are exact subtree maxima, so the
    frontier's top stays the true best ungenerated member bound.
    """

    (
        _bound,
        _kind,
        value,
        ranks_left,
        layers_left,
        pair_floor,
        partial,
        node,
        rate_sum,
        ranks_done,
    ) = entry
    children = []
    # The stage budget, hoisted: with the prefix at the pool's MAX_STAGES
    # cap no further stage can commit, and every descendant (pinned child,
    # successor chain alike) dies in make_replica_entry's DP query — an
    # exhausted budget leaves the remaining grid infeasible.
    if len(partial) >= MAX_STAGES:
        return children
    # Each of the stages after the committed one absorbs at most
    # num_layers layers, so a pair that leaves more than that un-coverable
    # is born dead — the layer budget, before the child is built.
    absorbable_after = (MAX_STAGES - len(partial) - 1) * rates.num_layers
    if not pair_floor:
        for pair in rates.pairs:
            if pair[0] > ranks_left or pair[1] > layers_left:
                continue
            if layers_left > pair[1] + absorbable_after:
                continue
            child = make_replica_entry(
                rates,
                num_ranks,
                cap,
                value,
                ranks_left - pair[0],
                layers_left - pair[1],
                (pair,),
                partial + (pair,),
                node,
                rate_sum,
                ranks_done,
                armed_t,
            )
            if child is not None:
                children.append(child)
        return children
    first = pair_floor[0]
    if (
        first[0] <= ranks_left
        and first[1] <= layers_left
        and layers_left <= first[1] + absorbable_after
    ):
        rest_floor = pair_floor[1:] or (first,)
        child = make_replica_entry(
            rates,
            num_ranks,
            cap,
            value,
            ranks_left - first[0],
            layers_left - first[1],
            rest_floor,
            partial + (first,),
            node,
            rate_sum,
            ranks_done,
            armed_t,
        )
        if child is not None:
            children.append(child)
    successor = rates.pair_successor(first)
    if successor is not None:
        child = make_replica_entry(
            rates,
            num_ranks,
            cap,
            value,
            ranks_left,
            layers_left,
            (successor,),
            partial,
            node,
            rate_sum,
            ranks_done,
            armed_t,
        )
        if child is not None:
            children.append(child)
    return children


__all__ = [
    "FoldKey",
    "RateTables",
    "RATE_FP_PAD",
    "capacity_time_budget",
    "class_utility_ub",
    "fold_profile",
    "fold_shape",
    "folded_capacity",
    "folded_rate",
    "folded_time",
    "iter_class_members",
    "make_replica_entry",
    "push_replica_roots",
    "rate_utility_ub",
    "split_replica_state",
    "worst_admissible_split",
]
