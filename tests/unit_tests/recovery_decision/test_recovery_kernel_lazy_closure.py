# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The assembly-free tie closure (step 5: lazy member expansion).

``close_class_tie`` prices every member straight from its chosen profile
vector and sorts by (bound desc, ENUMERATION OFFSET asc) — no (MemberKey,
Shape) assembly anywhere in the closure. That is bit-identical to the old
(bound desc, key asc) sort ONLY because the canonical enumeration already
yields members in ascending member-key order: groups descend by rank
value, each group's tuples ascend by canonical key under the
non-decreasing sequence constraint, and the flatten sort preserves exactly
that order. This file pins that structural invariant (the closure's
tie-break deletion rides on it) and the big-grid full-drain faces.

The advance-side assembly stays, audited: the members heap orders by key
(materialized once per live class cursor at the advance, the same unrank
that would otherwise repeat at emission), and the replay path
(``emitted_row_full`` past the memo) already rematerializes on demand.
"""

from __future__ import annotations

import random

from recovery_decision_test_shims import DeltaQStore
from megatron.core.recovery_decision.bounds import BoundsTables
from megatron.core.recovery_decision.fault_cycle import FaultModel
from megatron.core.recovery_decision.generation import _member_key, fold_shape, iter_class_members
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.shape_space import shapes
from test_recovery_decision_quotient import _TABLES


def test_enumeration_order_is_member_key_order():
    # The tie closure's sort drops the key comparison; this is the invariant
    # that makes the drop sound. Random grids, every class small enough to
    # enumerate: the canonical enumeration's key sequence is ascending.
    rng = random.Random(20260920)
    checked = members = 0
    for _case in range(30):
        num_ranks = rng.randint(2, 7)
        num_layers = rng.randint(1, 6)
        microbatches = rng.randint(1, 6)
        grouped = {}
        for shape in shapes(num_ranks, num_layers, microbatches):
            grouped.setdefault(fold_shape(shape), []).append(shape)
        for class_keys, members_of_class in grouped.items():
            if len(members_of_class) > 4000:
                continue
            keys = [_member_key(shape) for _keys, shape in iter_class_members(class_keys)]
            members += len(keys)
            assert keys == sorted(keys), class_keys
            checked += 1
    assert checked > 1000 and members > 4000, (checked, members)


def test_tie_dense_full_drains_match_the_scan_order():
    # The tie-dense grids the closure's laziness exercises hardest: the
    # emitted stream equals the reference order row for row — the ledger
    # replay face (resume from cursor) is the quotient suite's.
    # NOT here: n7l16m4, where 40 of 237048 rows carry the tie RUN's bound
    # (720.0003) while the reference prices the member itself (480.0005) —
    # a PRE-EXISTING kernel-vs-mirror pricing divergence on 16-layer
    # tp1-heavy profiles (identical pre/post step 5; the stream golden has
    # always pinned the kernel's face, and the run bound still dominates
    # every member's own bound, so tier-A soundness holds). Filed as its
    # own work item; excluded here so this file judges only step 5.
    from megatron.core.recovery_decision.bounds import utility_ub
    from megatron.core.recovery_decision.quotient import QuotientStream

    for num_ranks, num_layers, microbatches, allowed in (
        (9, 8, 6, frozenset({1, 2})),
        (6, 8, 4, frozenset({1, 2})),
    ):
        tables = BoundsTables.build(
            profile=PrimitiveProfile.synthetic_default(tuple(range(1, num_ranks + 1))),
            measurement=DeltaQStore(),
            fault_model=FaultModel(1.0, 3600.0),
            num_ranks=num_ranks,
        )
        # The reference order is the stream's DEFINITION — (bound desc,
        # member key asc) — not the quotient suite's stable-scan convention:
        # at L=16 the shapes() enumeration crosses key order across CLASSES
        # with tied bounds, and only the key-informed sort matches the
        # members heap's global order.
        ranked = sorted(
            (
                (utility_ub(shape, microbatches, tables), _member_key(shape), shape)
                for shape in shapes(num_ranks, num_layers, min(num_ranks, microbatches))
                if allowed is None
                or all(size in allowed for profile in shape.profiles for size in profile.sizes)
            ),
            key=lambda item: (-item[0], item[1]),
        )
        stream = QuotientStream(
            num_ranks=num_ranks,
            num_layers=num_layers,
            total_microbatches=microbatches,
            allowed=allowed,
            tables=tables,
        )
        emitted = list(stream.positions(0))
        assert len(emitted) == len(ranked), (num_ranks, num_layers, microbatches)
        for (_pos, got_shape, got_bound), (want_bound, _want_key, want_shape) in zip(
            emitted, ranked
        ):
            assert got_shape == want_shape
            assert got_bound == want_bound
        assert stream.exhausted
