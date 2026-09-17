# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The integer-capacity feasibility prune (step 3: armed-threshold pruning).

Semantics (the user's spec, verbatim in the gate's comment): the continuous
water-filling relaxation lets microbatches split as REALS across replicas
and ignores that every active replica owes at least one INTEGER microbatch;
allowing ARBITRARY integer splits is already looser than the pinned
largest-remainder rule, and when even that loose problem cannot deliver M
microbatches inside the armed threshold's time budget, every member of the
subtree is STRICTLY below the threshold — prunable, and never a winner of
a strict-SC2 equality materialization.

The threshold's budget: J >= threshold => q >= threshold/MTTF' => bottleneck
<= T = M * micro_batch_size / q_min (exact at r_const == 0, conservative —
looser, still sound — beyond). This file pins:

* the user's regression shape: a two-replica class the continuous
  relaxation keeps but the integer capacity kills, and nothing dies
  unarmed;
* the capacity DP against brute-forced partitions;
* whole drains: the kernel's armed emission equals the reference scan
  filtered by the member-level capacity condition, row for row.
"""

from __future__ import annotations

import math
import random

from recovery_decision_test_shims import DeltaQStore
from megatron.core.recovery_decision.bounds import BoundsTables, utility_ub
from megatron.core.recovery_decision.fault_cycle import FaultModel
from megatron.core.recovery_decision.generation import (
    RateTables,
    capacity_time_budget,
    folded_time,
    make_replica_entry,
)
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.quotient import QuotientStream
from megatron.core.recovery_decision.shape_space import shapes

_TABLES = BoundsTables.build(
    profile=PrimitiveProfile.synthetic_default((1, 2)),
    measurement=DeltaQStore(),
    fault_model=FaultModel(1.0, 3600.0),
    num_ranks=3,
)


def test_user_regression_continuous_yes_integer_no():
    # The user's two-replica example at test scale: a 1-rank tp1 replica
    # (slow, t=2.0) beside a 2-rank tp2 replica (fast, t=1.02), M=2. The
    # continuous relaxation keeps the pair whenever T >= 2/1.48 ~= 1.35
    # (the water-filling bottleneck); the integer capacity kills it until
    # T >= 2.0 (the slow replica owes a whole microbatch). Between those,
    # the armed entry dies and the unarmed entry lives.
    num_ranks, num_layers, microbatches = 3, 2, 2
    rates = RateTables(num_ranks, num_layers, microbatches, frozenset({1, 2}), _TABLES)
    node = ((1, ((1, 2),)),)  # the slow 1-rank replica is already committed
    t_slow = folded_time(node[0], rates.tables)
    t_fast = rates._f_cap[2][num_layers][rates._max_k]
    # the 2-rank replica's cheapest is TWO tp1 stages (1.0), not one tp2
    # stage (1.02) — the minimax prefers the split
    assert (t_slow, t_fast) == (2.0, 1.0)
    continuous_floor = microbatches / (1 / t_slow + 1 / t_fast)
    assert continuous_floor <= 1.34 < 2.0 <= t_slow  # the regression window

    def root(armed_t):
        return make_replica_entry(
            rates, num_ranks, 2, 2, 2, num_layers, (), (), node, 0.5, 1, armed_t
        )

    unarmed = root(None)
    assert unarmed is not None, "unarmed: the continuous relaxation keeps it"
    killed = root(1.5)  # inside the window
    assert killed is None, "armed: the integer capacity kills it"
    alive = root(3.0)  # past the slow replica's whole-microbatch budget
    assert alive is not None


def test_capacity_completion_matches_bruteforce_partitions():
    rng = random.Random(20260921)
    checked = 0
    for _case in range(15):
        num_ranks = rng.randint(2, 6)
        num_layers = rng.randint(1, 5)
        microbatches = rng.randint(1, 6)
        rates = RateTables(num_ranks, num_layers, microbatches, frozenset({1, 2}), _TABLES)
        t_budgets = [rng.uniform(0.5, 8.0) for _ in range(3)]
        for t_budget in t_budgets:
            for value in range(0, num_ranks + 1):
                for parts in range(0, rates._max_parts + 1):
                    for min_part in range(1, num_ranks + 1):
                        got = rates.capacity_completion(value, parts, min_part, t_budget)
                        floors = {
                            v: math.floor(
                                t_budget / rates._f_cap[v][num_layers][rates._max_k]
                            )
                            for v in range(1, num_ranks + 1)
                        }

                        def best(remaining, parts_left, minimum):
                            if remaining == 0:
                                return 0
                            if minimum > remaining:
                                return -1
                            # skip this part size, or take one part of it
                            top = best(remaining, parts_left, minimum + 1)
                            if parts_left >= 1:
                                rest = best(remaining - minimum, parts_left - 1, minimum)
                                if rest >= 0:
                                    candidate = floors[minimum] + rest
                                    if top < 0 or candidate > top:
                                        top = candidate
                            return top

                        brute = best(value, parts, min_part)
                        assert got == max(brute, 0), (value, parts, min_part, t_budget)
                        checked += 1
    assert checked > 500


def test_armed_drain_equals_capacity_filtered_scan():
    # Whole drains under an armed threshold: the kernel's emission equals
    # the eager reference scan (bound desc, key asc) restricted to members
    # at/above theta that pass the member-level capacity condition — every
    # replica fits a whole microbatch in T and the floors sum to M — with
    # every pruned member's own bound still above or below theta
    # consistently.
    rng = random.Random(20260922)
    for num_ranks, num_layers, microbatches in (
        (6, 4, 4),
        (7, 4, 3),
        (5, 6, 5),
        (6, 6, 4),
    ):
        tables = BoundsTables.build(
            profile=PrimitiveProfile.synthetic_default((1, 2)),
            measurement=DeltaQStore(),
            fault_model=FaultModel(1.0, 3600.0),
            num_ranks=num_ranks,
        )
        reference = sorted(
            (
                (utility_ub(shape, microbatches, tables), shape)
                for shape in shapes(num_ranks, num_layers, microbatches)
            ),
            key=lambda item: -item[0],
        )
        # A median bound's budget is far too generous to prune anything
        # (MTTF-scaled); the incumbent regime is a TOP bound — the walk's
        # best.utility sits near the space's top. Arm at 0.99x it: the
        # budget collapses to the minimal bottleneck's scale and the
        # integer capacity genuinely bites.
        theta = reference[0][0] * 0.99
        t_budget = capacity_time_budget(theta, tables, microbatches)

        def capacity_ok(shape):
            floors = [
                math.floor(
                    t_budget
                    / folded_time((p.num_ranks, tuple(sorted(zip(p.sizes, p.cut)))), tables)
                )
                for p in shape.profiles
            ]
            return all(count >= 1 for count in floors) and sum(floors) >= microbatches

        wanted = [shape for bound, shape in reference if bound >= theta and capacity_ok(shape)]
        stream = QuotientStream(
            num_ranks=num_ranks,
            num_layers=num_layers,
            total_microbatches=microbatches,
            allowed=None,
            tables=tables,
        )
        emitted = [shape for _pos, shape, _bound in stream.positions(0, stop_below=theta)]
        assert emitted == wanted, (num_ranks, num_layers, microbatches)
        # Honest observation: on these small synthetic grids the pruned set
        # stays empty at every cut — a rider's pinned-split bound equals
        # the sub-top price exactly, so the capacity boundary and the
        # bound boundary coincide (the unit regression above is the
        # non-vacuous bite; the equality here is the contract).
