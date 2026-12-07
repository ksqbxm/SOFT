"""Surgical-template tests: every emitted candidate must be rank-complete.

The retired boundary_recut dropped the deleted stage's kept survivors on the
floor (100% ALL_RANKS_PLACED rejections), and _rearranged_specs treated
rank_budget as an upper bound (3/8 candidates left survivors unplaced). These
tests pin the invariant the warm start depends on: a surgical candidate is
either checker-rejected for a REAL reason (tp legality, memory, microbatch
sum) or places every survivor exactly.
"""

import time

import pytest
from megatron.core.recovery_decision.constraints import (
    ALL_RANKS_PLACED, RecoveryConstraintChecker)
from megatron.core.recovery_decision.layout_gen import layout_from_spec
from megatron.core.recovery_decision.templates import surgical_candidates
from recovery_decision_test_utils import QWEN3_8B_DIMS, param_schema_for_layers

LEGAL_TPS = (1, 2, 4, 8)


def _checker(source, failed, num_layers, gbs=8, mbs=1):
    return RecoveryConstraintChecker(
        source=source,
        failed_ranks=frozenset(failed),
        model_dims=QWEN3_8B_DIMS,
        global_batch_size=gbs,
        micro_batch_size=mbs,
    )


# 8 ranks, 4 layers: replica0 = two tp2 stages, replica1 = two tp1 stages
# (a tp1 stage exists so a single evicted rank has a legal landing width).
PARTIAL_STAGE_LOSS = [
    (0, 4, [(0, 2, 2, [0, 1]), (2, 4, 2, [2, 3])]),
    (1, 4, [(0, 2, 1, [4]), (2, 4, 1, [5])]),
]
WHOLE_STAGE_LOSS = [
    (0, 4, [(0, 2, 2, [0, 1]), (2, 4, 2, [2, 3])]),
    (1, 4, [(0, 2, 2, [4, 5]), (2, 4, 2, [6, 7])]),
]


def _candidates(source, failed, legal_tps=LEGAL_TPS):
    yield from surgical_candidates(source, frozenset(failed), legal_tps=legal_tps)


class TestTemplatesNeverDropRanks:
    @pytest.mark.parametrize("source_spec,failed", [
        (PARTIAL_STAGE_LOSS, {3}),
        (PARTIAL_STAGE_LOSS, {2, 3}),   # partial stage loss evicting 2 ranks
        (WHOLE_STAGE_LOSS, {2, 3}),     # whole stage death
        (PARTIAL_STAGE_LOSS, {0, 3}),   # two lost stages -> rearrange only
    ])
    def test_no_candidate_ever_violates_all_ranks_placed(self, source_spec,
                                                         failed):
        source = layout_from_spec(source_spec)
        checker = _checker(source, failed, 4)
        produced = 0
        for _kind, spec in _candidates(source, failed):
            produced += 1
            report = checker.check(layout_from_spec(spec))
            assert ALL_RANKS_PLACED not in report.violation_codes, spec
        assert produced > 0


class TestBoundaryRecut:
    def test_partial_stage_loss_yields_feasible_candidate(self):
        # Rank 3 dies in replica0's second stage; rank 2 survives. The stage
        # is dropped, the neighbour absorbs its layers, and rank 2 lands by
        # widening replica1's tp1 stage to tp2. The retired implementation
        # dropped rank 2 silently and every candidate was rejected.
        source = layout_from_spec(PARTIAL_STAGE_LOSS)
        checker = _checker(source, {3}, 4)
        feasible = [
            spec for kind, spec in _candidates(source, {3})
            if kind == "boundary_recut" and checker.check(layout_from_spec(spec)).ok
        ]
        assert feasible
        target = layout_from_spec(feasible[0])
        assert 2 in target.active_ranks
        assert 3 not in target.active_ranks

    def test_whole_stage_death_yields_neighbour_absorb(self):
        # The entire failed stage is dead: nothing to land, the neighbour
        # absorbs the layer range directly.
        source = layout_from_spec(WHOLE_STAGE_LOSS)
        checker = _checker(source, {2, 3}, 4)
        feasible = [
            spec for kind, spec in _candidates(source, {2, 3})
            if kind == "boundary_recut" and checker.check(layout_from_spec(spec)).ok
        ]
        assert feasible
        target = layout_from_spec(feasible[0])
        assert set(target.active_ranks) == {0, 1, 4, 5, 6, 7}


class TestTpShrink:
    def test_partial_stage_loss_yields_feasible_shrink(self):
        source = layout_from_spec(PARTIAL_STAGE_LOSS)
        checker = _checker(source, {3}, 4)
        feasible = [
            spec for kind, spec in _candidates(source, {3})
            if kind == "tp_shrink" and checker.check(layout_from_spec(spec)).ok
        ]
        assert feasible
        target = layout_from_spec(feasible[0])
        assert set(target.active_ranks) == {0, 1, 2, 4, 5}


class TestReplicaRearrange:
    def test_rearranged_candidates_use_every_survivor(self):
        source = layout_from_spec(PARTIAL_STAGE_LOSS)
        checker = _checker(source, {0, 3}, 4)  # both replica0 stages touched
        produced = feasible = 0
        for kind, spec in _candidates(source, {0, 3}):
            if kind != "replica_rearrange":
                continue
            produced += 1
            report = checker.check(layout_from_spec(spec))
            assert ALL_RANKS_PLACED not in report.violation_codes, spec
            feasible += report.ok
        assert produced > 0
        assert feasible > 0


def _grid(num_replicas, tp, pp, num_layers=36, mb=4):
    """Uniform TPxPP world, replica-major contiguous ranks."""
    per = num_layers // pp
    return [
        (r, mb, [
            (s * per, (s + 1) * per if s < pp - 1 else num_layers, tp,
             list(range(r * tp * pp + s * tp, r * tp * pp + (s + 1) * tp)))
            for s in range(pp)
        ])
        for r in range(num_replicas)
    ]


def _rebalanced(spec, total):
    """Even microbatch re-split (the search's cap-check does this exactly)."""
    base, extra = divmod(total, len(spec))
    return [
        (rid, base + (1 if idx < extra else 0), stages)
        for idx, (rid, _mb, stages) in enumerate(spec)
    ]


class TestRearrangeScales:
    @pytest.mark.parametrize("pp", [4, 8])  # 31 and 63 replica survivors
    def test_rearrange_is_constructive_and_bounded(self, pp):
        # Replica 1 is the donor that keeps rank 5's slices covered.
        source = layout_from_spec(_grid(2, 8, pp))
        failed = {5}
        start = time.perf_counter()
        rearranged = [
            spec for kind, spec in _candidates(source, failed)
            if kind == "replica_rearrange"
        ]
        assert time.perf_counter() - start < 0.5
        assert 0 < len(rearranged) <= 8
        checker = _checker(source, failed, 36, gbs=8)
        for spec in rearranged:
            report = checker.check(layout_from_spec(spec))
            assert report.ok, (spec, report)


class TestJointRepair:
    @pytest.mark.parametrize("failed", [
        set(range(8, 16)),  # whole node: two TP2PP2 replicas die entirely
        {1, 5},             # partial loss in two replicas
    ])
    def test_multi_replica_fault_has_a_feasible_candidate(self, failed):
        source = layout_from_spec(_grid(64, 2, 2, mb=2))  # 256 ranks
        checker = _checker(source, failed, 36, gbs=128)
        feasible = [
            spec for _kind, spec in _candidates(source, failed)
            if not failed & {r for _rid, _mb, stages in spec
                             for *_rest, ranks in stages for r in ranks}
            and checker.check(layout_from_spec(_rebalanced(spec, 128))).ok
        ]
        assert feasible


class TestBoundaryRecutForbid:
    def test_evicted_ranks_never_land_on_the_absorbing_neighbour(self):
        # Middle stage loses rank 2; survivor 1 is evicted. When the UPPER
        # neighbour absorbs [2, 4) it shifts down one index after the
        # delete, so the forbid index must shift with it.
        source = layout_from_spec([
            (0, 4, [(0, 2, 1, [0]), (2, 4, 2, [1, 2]), (4, 6, 1, [3])]),
            (1, 4, [(0, 6, 2, [4, 5])]),
        ])
        produced = 0
        for kind, spec in _candidates(source, {2}):
            if kind != "boundary_recut":
                continue
            produced += 1
            _rid, _mb, stages = spec[0]
            absorbing = [s for s in stages if s[0] <= 2 and 4 <= s[1]]
            assert len(absorbing) == 1
            assert 1 not in absorbing[0][3], spec
        assert produced > 0
