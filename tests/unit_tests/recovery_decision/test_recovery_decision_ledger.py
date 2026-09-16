# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Interval-ledger tests (B1): the observable contracts of the run-indexed
kernel that the generic suites do not isolate.

* the emitted prefix is stored as RUNS — the O(runs) memory story is
  observable through the ``emitted_runs`` counter (n7l16's 291,312-member
  full drain must collapse to a small fraction of runs);
* the emitted bounds are monotone non-increasing bitwise — the invariant
  ``_freeze_gap``'s admissibility argument reads off ``bound_at`` (a cursor
  position's bound dominates every position after it);
* a budget freeze anywhere in the walk (frontier seam or tie-closure seam)
  followed by a resume must land on the SAME stream: every emitted row
  bit-identical to the unbudgeted drain's prefix of the same length.
"""

from __future__ import annotations

import math

from megatron.core.recovery_decision.bounds import BoundsTables
from megatron.core.recovery_decision.fault_cycle import FaultModel
from recovery_decision_test_shims import DeltaQStore
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.quotient import QuotientStream


def _tables(num_ranks: int) -> BoundsTables:
    return BoundsTables.build(
        profile=PrimitiveProfile.synthetic_default((1, 2)),
        measurement=DeltaQStore(),
        fault_model=FaultModel(1.0, 3600.0),
        num_ranks=num_ranks,
    )


def _stream(num_ranks, num_layers, microbatches):
    return QuotientStream(
        num_ranks=num_ranks,
        num_layers=num_layers,
        total_microbatches=microbatches,
        allowed=None,
        tables=_tables(num_ranks),
    )


def _rows(stream, stop_below=None):
    return [
        (position, shape, bound)
        for position, shape, bound in stream.positions(0, stop_below=stop_below)
    ]


def test_class_storage_collapses_to_intervals():
    # n7l16 fully drained under the pool spec (phase 2, dp >= 2): 237,048
    # members (the dp = 1 block of the old 291,312-member pin is gone). The
    # class storage is the classes' interval ledgers — the eager per-member
    # storage is gone. (The EMITTED prefix's run count is interleaving-bound
    # — classes alternate at shared bound values — and is pinned by the
    # order suites, not compressed here; the class side is where a
    # billion-member class costs one interval.)
    stream = _stream(7, 16, 4)
    rows = _rows(stream)
    assert len(rows) == 237_048, len(rows)
    members = stream._inner.class_members
    intervals = stream._inner.class_intervals
    assert members >= 237_048
    assert intervals < members // 10, (intervals, members)
    runs = stream._inner.emitted_runs
    assert runs <= len(rows)  # interleaving fragments runs; never exceeds members


def test_emitted_bounds_are_monotone_non_increasing():
    # ``bound_at`` must dominate every later position: bitwise non-increasing
    # across the whole drained prefix (the freeze/ε gap certificates read
    # this; a single uptick would make the cursor bound inadmissible).
    stream = _stream(7, 16, 4)
    rows = _rows(stream)
    previous = math.inf
    for position, _shape, bound in rows:
        assert stream.bound_at(position) == bound, position
        assert not bound > previous, (position, bound, previous)
        previous = bound


def test_lazy_shape_facade_zero_construction_when_unconsumed():
    # B4's seam: the stream yields a facade; only a touched member builds
    # its frozen Shape. A counting drain never materializes; a touched one
    # materializes exactly once and is value-indistinguishable from the
    # real object.
    stream = _stream(8, 8, 3)
    facades = [row[1] for row in _rows(stream)]
    assert len(facades) > 100
    assert all(facade._shape is None for facade in facades), "untouched facade built a Shape"

    touched = facades[0]
    assert touched.profiles == facades[0].profiles  # attribute access materializes once
    assert touched._shape is not None
    assert touched._shape is touched._materialize()
    real = touched._materialize()
    assert hash(touched) == hash(real)
    assert touched == real
    assert repr(touched) == repr(real)


def test_stop_latch_and_replay_never_perturb_the_emitted_prefix():
    # The exact compile has no budget and no freeze; what still matters is
    # that the stream is a pure function of (space, stop_below). A stop
    # threshold may only STOP the stream: every row emitted before the stop
    # must be bit-identical to the unbudgeted drain's prefix of the same
    # length, and re-walking the same stream must reproduce the prefix
    # exactly (the latch reset cannot perturb emission).
    reference = _rows(_stream(8, 8, 3))
    assert len(reference) > 100

    # A threshold below every bound cannot stop anything: the full drain.
    # (A threshold ABOVE the emitted bounds stops at once instead — that is
    # the bulk tail certificate doing its job, since the frontier top is
    # already dominated by it.)
    assert len(_rows(_stream(8, 8, 3), stop_below=0.0)) == len(reference)

    # A threshold in the middle stops early, and the prefix matches.
    pivot = reference[len(reference) // 2][2]
    truncated = _rows(_stream(8, 8, 3), stop_below=pivot)
    assert 0 < len(truncated) < len(reference), len(truncated)
    for index, (got, want) in enumerate(zip(truncated, reference)):
        assert got[0] == want[0], index
        assert got[1] == want[1], index
        assert got[2] == want[2], index

    # Re-walking one stream after a stop reproduces the same rows: the
    # stop latch is re-armed per positions() call, never sticky.
    stream = _stream(8, 8, 3)
    first = _rows(stream, stop_below=pivot)
    second = _rows(stream, stop_below=pivot)
    assert [row[0] for row in first] == [row[0] for row in second]
    assert [row[1] for row in first] == [row[1] for row in second]
    assert [row[2] for row in first] == [row[2] for row in second]
