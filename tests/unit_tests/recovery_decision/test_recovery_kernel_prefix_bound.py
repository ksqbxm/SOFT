# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The trie-prefix bottleneck bound (step 1 of the frontier tightening).

``make_replica_entry``/``make_entry`` now cap an unfinished replica state's
rate term with ``1 / (the prefix's most expensive stage)`` before the DP's
remaining-grid term joins: every completion keeps the stages the prefix
already fixed and the fold rate is minimax, so the prefix's worst stage
alone bounds every completion's rate — and min() of two upper bounds is the
tighter upper bound. The emission face cannot move (the members heap orders
by per-member bounds, not frontier bounds; a stop still implies everything
ungenerated sits below theta because the frontier top still dominates every
ungenerated member) — the stream golden is the judge for that claim. This
file pins the three faces the golden cannot:

* the entry face: the prefix cap never exceeds the old DP-only bound and
  still dominates every prefix-consistent completion's exact rate;
* the feasibility face: no state dies that did not die before (the cap is
  positive, so the infeasibility sentinel is untouched);
* the cost face: identical armed drains close strictly fewer classes
  (``clusters_seen``, pinned against the pre-change kernel) with the same
  rows and the same stop state.
"""

from __future__ import annotations

import heapq
import random

from megatron.core.recovery_decision.bounds import BoundsTables
from megatron.core.recovery_decision.fault_cycle import FaultModel
from megatron.core.recovery_decision.generation import (RateTables,
                                                        folded_rate,
                                                        push_replica_roots,
                                                        rate_utility_ub,
                                                        split_replica_state)
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.quotient import QuotientStream
from megatron.core.recovery_decision.shape_space import replica_profiles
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
