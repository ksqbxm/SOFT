# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Walk-cursor properties of ``Certifier.strongest_absent`` (P0).

``strongest_absent`` resumes each record's walk from its own cursor into the
space's bound-ordered stream instead of replaying the shared prefix from the
top on every call. These tests pin the cursor's contract against a naive
full-replay reference (the pre-cursor semantics, recomputed independently
from ``shapes()`` + ``utility_ub``):

* randomized differential — at every step of arbitrary materialize/certify/
  delete sequences, the cursor result equals the naive replay, back-to-back
  calls are idempotent, and a production-driven compile matches a
  replay-driven reference compile pop for pop;
* the replay counter grows linearly in the drained depth, not quadratically;
* certification is terminal for the walk (``None`` past the cursor sentinel)
  while absents remain, and the drain safety valve that this makes vacuous
  in the certify suite is restored here by rewinding the cursor;
* an entry shrink rewinds the cursor to a full replay;
* a record walked later than its siblings still finds its own strongest
  absent shape.
"""

import random

import pytest

from recovery_decision_test_shims import DeltaQStore
from recovery_decision_test_utils import (
    capacity_pruned,
    layout_three_replicas,
    layout_two_replicas_tp2_small,
    single_node_topology,
)

from megatron.core.recovery_decision.bounds import utility_ub
from megatron.core.recovery_decision.coverage import process_source_layer
from megatron.core.recovery_decision.fault_cycle import FaultModel
from megatron.core.recovery_decision.perf_models import ModelByteBudget
from megatron.core.recovery_decision.portfolio import structural_key
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.search import Certifier
from megatron.core.recovery_decision.shape_rank import shape_count
from megatron.core.recovery_decision.shape_space import shape_dims_ok, shapes
from megatron.core.recovery_decision.skeleton_library import reconfigure_skeleton

_PROFILE = PrimitiveProfile.synthetic_default((1, 2))
_BUDGET = ModelByteBudget(1024, num_layers=2)
_FAULT_MODEL = FaultModel(1.0, 3600.0)


def _source_build(layout, *, cardinality=1, depth=1):
    return process_source_layer(
        source_layout=layout,
        topology=single_node_topology(layout.num_active_ranks),
        profile=_PROFILE,
        budget=_BUDGET,
        cardinality=cardinality,
        depth=depth,
        model_dims=None,
        num_representatives=3,
    )


def _certifier(build, layout):
    return Certifier(
        build,
        topology=single_node_topology(layout.num_active_ranks),
        profile=_PROFILE,
        budget=_BUDGET,
        measurement=DeltaQStore(),
        fault_model=_FAULT_MODEL,
        model_dims=None,
        num_ranks=layout.num_active_ranks,
    )


def _naive_strongest_absent(certifier, record, model_stop=True):
    """Reference: replay the whole bound order from the top (pre-cursor semantics).

    Recomputed from first principles — ``shapes()`` re-enumerated and ranked
    by ``utility_ub`` with the same stable descending sort ``scan`` uses — so
    it shares no code with the cursor path.
    """

    space = certifier.space_of(record)
    ranked = sorted(
        (
            (utility_ub(shape, space.total_microbatches, space.tables), shape)
            for shape in shapes(space.num_ranks, space.num_layers, space.cap)
            if certifier.allowed is None or shape_dims_ok(shape, certifier.allowed)
        ),
        key=lambda item: item[0],
        reverse=True,
    )
    for bound, shape in ranked:
        # The walk's tier-A stop: once the strongest absent sits below the
        # stop threshold every deeper absent is certified below best, so the
        # live walk answers None (terminal). ``model_stop=False`` (the
        # terminal pin's precondition) asks only whether ANY absent remains.
        if (
            model_stop
            and record.best is not None
            and bound < record.best.utility * (1.0 + 0.0)
        ):
            return None
        if (
            record.best is not None
            and capacity_pruned(shape, space.tables, space.total_microbatches, record.best.utility)
        ):
            # The armed capacity prune: the kernel never generates this
            # member under the threshold — its true value is certified
            # strictly below by the prune itself.
            continue
        if certifier._shape_key(shape, space.total_microbatches) not in record.entries:
            return shape, bound
    return None


def _project(certifier, record, absent):
    """Project ``strongest_absent`` output to ``(structural key, bound)``."""

    if absent is None:
        return None
    shape, bound = absent
    return (certifier._shape_key(shape, record.space[2]), bound)


def _assert_matches_naive(certifier, record):
    # Decision 7: a certified record's walk is terminal (the tier-A stop or
    # the stream's bulk tail certificate), so the cursor answers None where
    # the naive replay would keep returning absents — that is the pinned
    # terminal semantics, not a divergence. Only live (non-terminal) walks
    # must match the replay, and a PENDING shrink (entries below the
    # high-water) re-enters the live path through the rewind — exactly the
    # implementation's check order.
    space = certifier.space_of(record)
    shrunk = len(record.entries) < record.walk_seen
    if not shrunk and certifier.is_walk_terminal(record):
        assert certifier.strongest_absent(record) is None
        return None
    got = certifier.strongest_absent(record)
    want = _naive_strongest_absent(certifier, record)
    assert _project(certifier, record, got) == _project(certifier, record, want)
    # Idempotence: a back-to-back call with no mutation returns the same
    # result — the cursor never advances past the absent position it returns.
    again = certifier.strongest_absent(record)
    assert _project(certifier, record, again) == _project(certifier, record, got)
    return got


def _reference_certify(certifier, record):
    """The pre-cursor certify loop: naive replay at every step, pop for pop."""

    pops = 0
    certifier._score_pending(record)
    while True:
        absent = _naive_strongest_absent(certifier, record)
        if absent is None:
            break
        shape, bound = absent
        if record.best is not None and bound < record.best.utility:
            break
        pops += 1
        certifier._materialize_into_space(record.space, shape)
        certifier._score_pending(record)
    if record.best is None:
        raise RuntimeError("reference exhausted with no candidate")
    return pops


def test_cursor_equals_naive_replay_under_randomized_sequences():
    # ArbitRARY materialize / certify / delete interleavings: the cursor's
    # answer equals the naive full replay at every step, and a production
    # compile matches a replay-driven reference compile pop for pop with
    # identical argmaxes.
    rng = random.Random(1234)
    for seed in range(12):
        layout = (layout_two_replicas_tp2_small, layout_three_replicas)[seed % 2]()
        cardinality = 1 + seed % 2
        depth = 1 + (seed // 4) % 2
        build = _source_build(layout, cardinality=cardinality, depth=depth)
        certifier = _certifier(build, layout)
        for _ in range(12):
            record = rng.choice(build.records)
            op = rng.random()
            if op < 0.35:
                if record.entries:
                    certifier.certify(record)
            elif op < 0.7:
                absent = certifier.strongest_absent(record)
                if absent is not None:
                    certifier._materialize_into_space(record.space, absent[0])
            elif record.entries:
                # The rewind contract covers a shrink OBSERVED below the
                # high-water (production never deletes at all). Sync the
                # high-water first — audit-only sibling pops since the last
                # walk would otherwise let the deleted entry hide above it —
                # then delete and re-walk. Certified records are skipped:
                # their deletion pattern is pinned by the dedicated
                # shrink test below.
                if not certifier.is_walk_terminal(record):
                    _assert_matches_naive(certifier, record)
                    key = rng.choice(sorted(record.entries))
                    del record.entries[key]
                    _assert_matches_naive(certifier, record)
            for other in rng.sample(build.records, k=min(3, len(build.records))):
                _assert_matches_naive(certifier, other)

        # End-to-end: fresh identical builds, production cursor vs naive
        # replay driving the same loop — same pops, same served argmaxes.
        production_build = _source_build(layout, cardinality=cardinality, depth=depth)
        production = _certifier(production_build, layout)
        reference_build = _source_build(layout, cardinality=cardinality, depth=depth)
        reference = _certifier(reference_build, layout)
        reference_pops = 0
        for production_record, reference_record in zip(
            production_build.records, reference_build.records
        ):
            production.certify(production_record)
            # The naive replay mirrors production's warm-start ride-along so
            # the pop-for-pop differential stays about the CURSOR.
            reference._inject_warm_start(reference_record)
            reference_pops += _reference_certify(reference, reference_record)
        assert production.stats["pops"] == reference_pops
        for production_record, reference_record in zip(
            production_build.records, reference_build.records
        ):
            assert production_record.best.skeleton.name == reference_record.best.skeleton.name
            assert production_record.best.utility == reference_record.best.utility


def test_replay_steps_grow_linearly_on_a_deep_space(monkeypatch):
    # With every scored utility pinned to one constant, the walk's stop
    # threshold is flat, so draining a record examines each stream position
    # at most twice (once when it returns absent, once when the next call
    # walks past it) — linear in the space size. The pre-cursor replay
    # re-walked the whole present prefix on EVERY call, roughly
    # count*(count+1)/2 membership tests; the L=16 space makes the
    # quadratic/quadratic-free contrast unambiguous. (The member bounds are
    # the kernel's own — there is no Python bound seam left to pin.)
    from test_recovery_decision_bitexact import layout_two_small_l16

    import megatron.core.recovery_decision.search as search_module

    monkeypatch.setattr(
        search_module,
        "utility",
        lambda static, *, measurement, fault_model: (7.0, 7.0, static.recovery_seconds),
    )
    layout = layout_two_small_l16()
    build = _source_build(layout, cardinality=1)
    certifier = _certifier(build, layout)
    record = build.records[0]
    space = certifier.space_of(record)
    count = shape_count(space.num_ranks, space.num_layers, space.cap)
    # Pool spec shrank this fixture's space (the dp = 1 block is gone); the
    # linear-vs-quadratic contrast survives at this depth (2n+2 vs n(n+1)/2).
    assert count > 10  # precondition: deep enough to expose quadratic replay
    while True:
        absent = certifier.strongest_absent(record)
        if absent is None:
            break
        certifier._materialize_into_space(record.space, absent[0])
        certifier._score_pending(record)
    assert certifier.stats["replay_steps"] <= 2 * count + 2
    # A second record of the same space drains with its own linear cost, not
    # the first record's history.
    before = certifier.stats["replay_steps"]
    sibling = next(r for r in build.records[1:] if r.space == record.space)
    while True:
        absent = certifier.strongest_absent(sibling)
        if absent is None:
            break
        certifier._materialize_into_space(sibling.space, absent[0])
        certifier._score_pending(sibling)
    assert certifier.stats["replay_steps"] - before <= 2 * count + 2


def test_certification_is_terminal_for_the_walk():
    # SC2 jumps the cursor past the end of the stream: a post-certification
    # strongest_absent returns None even though absent shapes remain (the
    # fixture regime — every record certifies with absents left over), which
    # is exactly what the naive replay would have kept returning.
    layout = layout_two_replicas_tp2_small()
    build = _source_build(layout, cardinality=1)
    certifier = _certifier(build, layout)
    checked = 0
    for record in build.records:
        certifier.certify(record)
        if _naive_strongest_absent(certifier, record, model_stop=False) is None:
            continue  # this record drained fully; the terminal pin needs absents
        assert certifier.strongest_absent(record) is None
        checked += 1
    if not checked:
        pytest.skip(
            "under the armed capacity prune this fixture resolves every "
            "absent (pruned or materialized): the terminal pin needs a "
            "fixture whose walk skips by bound"
        )


def test_drain_after_certification_never_flips_the_best():
    # The drain safety valve, restored for the cursor/skip world: the certify
    # suite's drain loop is vacuous once strongest_absent skips, so
    # materialize EVERY dims-ok shape of the space directly (bypassing the
    # terminal fan-out skip) — the certified argmax must not move.
    layout = layout_two_replicas_tp2_small()
    build = _source_build(layout, cardinality=1)
    certifier = _certifier(build, layout)
    for record in build.records:
        certified = certifier.certify(record)
        space = certifier.space_of(record)
        for shape in shapes(space.num_ranks, space.num_layers, space.cap):
            if certifier.allowed is not None and not shape_dims_ok(shape, certifier.allowed):
                continue
            skeleton = reconfigure_skeleton(shape, space.total_microbatches)
            key = structural_key(skeleton)
            if key not in record.entries:
                build.materialize(
                    record,
                    skeleton,
                    topology=certifier.topology,
                    profile=certifier.profile,
                    budget=certifier.budget,
                )
        certifier._score_pending(record)
        assert record.best is certified


def test_entry_shrink_rewinds_to_a_full_replay():
    # Deleting the load-bearing best entry must fire the absent check again,
    # matching the naive replay exactly (the pre-cursor behavior the weakened
    # record test of the certify suite depends on).
    layout = layout_two_replicas_tp2_small()
    build = _source_build(layout, cardinality=1)
    certifier = _certifier(build, layout)
    for record in build.records:
        certifier.certify(record)
    record = next(r for r in build.records if len(r.entries) > 2)
    ranked = sorted(record.scored.values(), key=lambda item: (-item.utility, item.skeleton.name))
    best_key = structural_key(ranked[0].skeleton)
    del record.entries[best_key]
    del record.scored[best_key]
    record.best = ranked[1]
    absent = certifier.strongest_absent(record)
    assert absent is not None and absent[1] >= ranked[1].utility
    assert _project(certifier, record, absent) == _project(
        certifier, record, _naive_strongest_absent(certifier, record)
    )


def test_late_record_finds_its_own_strongest_absent():
    # A record first walked after a sibling drained the shared stream deep
    # still sees the strongest absent shapes of ITS OWN entry set.
    layout = layout_two_replicas_tp2_small()
    build = _source_build(layout, cardinality=1)
    certifier = _certifier(build, layout)
    first = build.records[0]
    certifier.certify(first)
    deeper = next(r for r in build.records[1:] if r.space == first.space)
    assert deeper.walk_pos == 0  # its walk has not started
    _assert_matches_naive(certifier, deeper)
    while certifier.strongest_absent(deeper) is not None:
        absent = certifier.strongest_absent(deeper)
        certifier._materialize_into_space(deeper.space, absent[0])
        _assert_matches_naive(certifier, deeper)
    certifier.certify(deeper)
