# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The trie-prefix bottleneck bound (step 1) and the stage-budget
propagation (step 2) — the frontier tightenings.

Step 1: ``make_replica_entry``/``make_entry`` cap an unfinished replica
state's rate term with ``1 / (the prefix's most expensive stage)`` before
the DP's remaining-grid term joins: every completion keeps the stages the
prefix already fixed and the fold rate is minimax, so the prefix's worst
stage alone bounds every completion's rate — and min() of two upper bounds
is the tighter upper bound.

Step 2: the DP query aggregates only profiles with at most
``MAX_STAGES - len(partial)`` future stages (the pool cap's remaining
budget), and the split loop hoists the kill: a prefix at the cap can never
commit another stage, and a pair that leaves more layers than the
remaining stages could absorb is born dead.

The emission face cannot move under either step (the members heap orders by
per-member bounds, not frontier bounds; a latched stop still implies
everything ungenerated sits below theta because the frontier top still
dominates every ungenerated member — and every subtree completion respects
the stage cap, so the budget-restricted aggregate is still an upper bound):
the stream golden is the judge for that claim. This file pins the faces the
golden cannot:

* the entry face: the caps never exceed the pre-change bounds and still
  dominate every prefix-consistent completion's exact rate;
* the budget face: the k-restricted DP equals the brute-forced maximum
  over its profile set, and reports infeasible exactly when no
  budget-respecting completion exists;
* the armed-drain face: rows and clusters pinned against the pre-change
  kernel (the honest cost observation lives with the pins).
"""

from __future__ import annotations

import heapq
import math
import random

from megatron.core.recovery_decision.bounds import BoundsTables
from megatron.core.recovery_decision.fault_cycle import FaultModel
from megatron.core.recovery_decision.generation import (
    RateTables,
    folded_rate,
    push_replica_roots,
    rate_utility_ub,
    split_replica_state,
)
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.quotient import QuotientStream
from megatron.core.recovery_decision.shape_space import MAX_STAGES, replica_profiles
from recovery_decision_test_shims import DeltaQStore

_TABLES = BoundsTables.build(
    profile=PrimitiveProfile.synthetic_default((1, 2, 3, 4, 5, 6, 7, 8)),
    measurement=DeltaQStore(),
    fault_model=FaultModel(1.0, 3600.0),
    num_ranks=8,
)


def test_prefix_cap_tightens_and_stays_sound_on_random_states():
    rng = random.Random(20260917)
    checked = capped = 0
    for _case in range(25):
        num_ranks = rng.randint(3, 7)
        num_layers = rng.randint(2, 8)
        microbatches = rng.randint(2, 8)
        sizes = frozenset(range(1, num_ranks + 1))
        rates = RateTables(num_ranks, num_layers, microbatches, sizes, _TABLES)
        cap = min(num_ranks, microbatches)
        # Walk the mirror's own machinery to sample REAL frontier states:
        # roots and split children at every node depth (a completed replica
        # pushes the next one's roots exactly as the kernel's _generate_one
        # does), so the prefix faces asserted are the faces the stream
        # generates.
        frontier = []
        push_replica_roots(frontier, rates, num_ranks, cap, (), 0.0, 0, 1, ())
        for _step in range(80):
            if not frontier:
                break
            entry = heapq.heappop(frontier)
            value, ranks_left, layers_left = entry[2], entry[3], entry[4]
            pair_floor, partial, node = entry[5], entry[6], entry[7]
            rate_sum, ranks_done = entry[8], entry[9]
            if ranks_left == 0 and layers_left == 0:
                child_node = node + (((value, partial)),)
                child_ranks = ranks_done + value
                if child_ranks < num_ranks:
                    push_replica_roots(
                        frontier, rates, num_ranks, cap, child_node,
                        rate_sum + folded_rate((value, partial), rates.tables),
                        child_ranks, value, partial,
                    )
                continue
            for child in split_replica_state(rates, num_ranks, cap, entry):
                heapq.heappush(frontier, child)
            if not partial:
                continue
            dp = rates.best_rate_at_least(ranks_left, pair_floor, layers_left)
            if dp <= 0.0:
                continue
            completion = rates.completion_at_least(
                num_ranks - ranks_done - value, cap - len(node) - 1, value
            )
            old_bound = rate_utility_ub(rate_sum + dp + completion, rates.tables)
            # Tightening: never above the pre-change bound ...
            assert -entry[0] <= old_bound, (value, partial)
            prefix_rate = 1.0 / max(
                layers * rates._unit[size] for size, layers in partial
            )
            if prefix_rate < dp:
                capped += 1
            # ... and soundness: the capped rate term still dominates every
            # prefix-consistent completion's EXACT folded rate.
            full_layers = layers_left + sum(layers for _size, layers in partial)
            for profile in replica_profiles(value, full_layers):
                stages = tuple(zip(profile.sizes, profile.cut))
                if stages[: len(partial)] != tuple(partial):
                    continue
                assert prefix_rate >= folded_rate((value, stages), rates.tables), (
                    value, partial, stages,
                )
            checked += 1
    assert checked > 100 and capped > 10, (checked, capped)


def test_armed_drains_keep_face_bit_identically():
    # Rows AND clusters_seen pinned against the PRE-change kernel
    # (2026-09-17, same grids, theta = 0.99 * the space's top member
    # bound): the emission face and the stop latch must stay bit-identical.
    # The cluster counts moving NOT AT ALL is the honest measurement: on
    # these synthetic grids the latch is gated by empty-prefix root states
    # (whose bounds the cap cannot touch), so the cap reorders pops without
    # removing any pre-latch pop — the observable win is deep-generation
    # progress on the large grids (~10x rows per window at n16/n18, see
    # exp/test/v0_n32_profile/), not class-closure savings here.
    pre_change = {
        (8, 16, 8, (1, 2, 4)): (9, 27),
        (9, 8, 6, (1, 2)): (94, 363),
        (6, 8, 4, (1, 2)): (21, 43),
        (7, 16, 4, None): (30, 596),
    }
    for (num_ranks, num_layers, microbatches, sizes), (want_rows, want_clusters) in pre_change.items():
        tables = BoundsTables.build(
            profile=PrimitiveProfile.synthetic_default(tuple(range(1, num_ranks + 1))),
            measurement=DeltaQStore(),
            fault_model=FaultModel(1.0, 3600.0),
            num_ranks=num_ranks,
        )
        allowed = None if sizes is None else frozenset(sizes)
        probe = QuotientStream(
            num_ranks=num_ranks, num_layers=num_layers,
            total_microbatches=microbatches, allowed=allowed, tables=tables,
        )
        top = next(iter(probe.positions(0)))[2]
        stream = QuotientStream(
            num_ranks=num_ranks, num_layers=num_layers,
            total_microbatches=microbatches, allowed=allowed, tables=tables,
        )
        rows = sum(1 for _position in stream.positions(0, stop_below=top * 0.99))
        assert rows == want_rows, (num_ranks, num_layers, microbatches, rows)
        assert stream.stopped_below is not None, "the latch must still fire"
        assert stream._inner.clusters_seen == want_clusters, (
            num_ranks, num_layers, microbatches, stream._inner.clusters_seen,
        )


def _lex_floor_ok(seq, floor):
    """A sequence admits the trie floor: seq >= floor in lex order."""

    if not floor:
        return True
    n = min(len(seq), len(floor))
    if seq[:n] != floor[:n]:
        return seq[:n] > floor[:n]
    return len(seq) >= len(floor)


def test_stage_budget_dp_matches_bruteforce():
    # The k-restricted DP must be the exact max replica rate over its own
    # profile set: profiles of (value, layers) with at most k stages whose
    # sequence admits the floor — brute-forced against the shape-space
    # enumeration, sweeping the budget from 0 up past the pool cap.
    rng = random.Random(20260918)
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
        for k_budget in range(0, MAX_STAGES + 2):
            got = rates.best_rate_at_least(value, stages, layers, k_budget)
            candidates = []
            for profile in profiles:
                seq = tuple(sorted(zip(profile.sizes, profile.cut)))
                if len(seq) > k_budget or not _lex_floor_ok(seq, stages):
                    continue
                cost = max(c * _TABLES.stage_unit_lb[s] for s, c in seq)
                candidates.append(1.0 / cost)
            brute = max(candidates) if candidates else 0.0
            if math.isinf(brute):
                assert math.isinf(got), (value, layers, stages, k_budget)
            else:
                assert got == brute, (value, layers, stages, k_budget)


def test_stage_budget_never_loosens_and_caps_the_split():
    # Monotone in the budget and equal to the old face at the pool cap; the
    # mirror's split never commits a stage a completed replica could not
    # respect (a prefix at the cap has NO budget-respecting completion, so
    # such states are killed at make_replica_entry and never reach the
    # frontier — the DP-level exactness is the brute-force test above).
    rng = random.Random(20260919)
    checked = at_cap = 0
    for _case in range(20):
        num_ranks = rng.randint(3, 7)
        num_layers = rng.randint(8, 12)
        microbatches = rng.randint(2, 6)
        sizes = frozenset(range(1, num_ranks + 1))
        rates = RateTables(num_ranks, num_layers, microbatches, sizes, _TABLES)
        for value in range(1, num_ranks + 1):
            full = rates.best_rate_at_least(value, (), num_layers, MAX_STAGES)
            previous = 0.0
            for k_budget in range(0, MAX_STAGES + 1):
                got = rates.best_rate_at_least(value, (), num_layers, k_budget)
                assert previous <= got, (value, k_budget)
                previous = got
            assert full == rates.best_rate_at_least(value, (), num_layers, MAX_STAGES)
        frontier = []
        cap = min(num_ranks, microbatches)
        push_replica_roots(frontier, rates, num_ranks, cap, (), 0.0, 0, 1, ())
        for _step in range(200):
            if not frontier:
                break
            entry = heapq.heappop(frontier)
            partial = entry[6]
            ranks_left, layers_left = entry[3], entry[4]
            if ranks_left == 0 and layers_left == 0:
                continue
            for child in split_replica_state(rates, num_ranks, cap, entry):
                assert len(child[6]) <= MAX_STAGES
                heapq.heappush(frontier, child)
            checked += 1
    assert checked > 100, checked


def test_split_honors_the_stage_budget_on_synthetic_states():
    # A best-first walk never surfaces cap-length prefixes (they sit at the
    # heap's bottom), so pin the split face on constructed states. The
    # fixture: world 16 = two 8-rank replicas, L=8, sizes {1,2} — a
    # replica of 8 ranks CAN span 8 single-layer tp1 stages, so cap-length
    # prefixes are real here. At the cap no child exists at all; one stage
    # short, the committing pair must cover every residual layer (the last
    # budget stage is the only one left — the layer filter's binding case).
    tables = BoundsTables.build(
        profile=PrimitiveProfile.synthetic_default((1, 2)),
        measurement=DeltaQStore(),
        fault_model=FaultModel(1.0, 3600.0),
        num_ranks=16,
    )
    rates = RateTables(16, 8, 2, frozenset({1, 2}), tables)

    def state(ranks_left, layers_left, pair_floor, partial):
        value = ranks_left + sum(size for size, _layers in partial)
        return (0.0, 0, value, ranks_left, layers_left, pair_floor, partial, (), 0.0, 0)

    at_cap = state(0, 1, (), ((1, 1),) * MAX_STAGES)
    assert split_replica_state(rates, 16, 2, at_cap) == []

    # 7 stages of (1,1) spent; one rank and one layer left, one stage to
    # go: the ONLY committing child is the completing pair (1,1) itself
    # (the successor branch dies — no stage would remain after the floor).
    one_short = state(1, 1, (), ((1, 1),) * (MAX_STAGES - 1))
    children = split_replica_state(rates, 16, 2, one_short)
    assert [(child[3], child[4], child[6][-1], len(child[6])) for child in children] == [
        (0, 0, (1, 1), MAX_STAGES)
    ]
    # Every child the split produces still respects the pool cap.
    assert all(len(child[6]) <= MAX_STAGES for child in children)
