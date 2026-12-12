"""Constraint checker for the recovery decision layer (design doc §9-4).

Covers: D_legal derivation, the all-survivors-placed pin (the constraint the
migration planner does NOT enforce — migration.py preconditions only require a
subset), GBS/microbatch accounting, the coverage gate, per-stage memory budget,
and an exhaustive small-universe equivalence against a test-local oracle that
re-derives legality independently of the checker.
"""

import itertools

import pytest
from megatron.core.nonuniform_parallel_layout import (
    NonuniformParallelLayout, ReplicaPlan, ReplicaStage,
    build_uniform_nonuniform_parallel_layout, migration_is_feasible)
from megatron.core.nonuniform_parallel_migration import build_migration_plan
from megatron.core.recovery_decision.constraints import (
    ALL_RANKS_PLACED, COVERAGE_GAP, FAILED_RANK_PLACED, HBM_EXCEEDED,
    LAYER_COUNT_MISMATCH, MICROBATCH_SUM, TARGET_NOT_SUBSET, TP_DIVISIBILITY,
    ModelDims, RecoveryConstraintChecker)
from megatron.core.recovery_decision.legal_tp import legal_tp_sizes
from megatron.core.recovery_decision.model_shape import (
    QWEN3_8B_SHAPE, replica_stage_memory_estimator)
from recovery_decision_test_utils import (QWEN3_8B_DIMS, SMALL_DIMS,
                                          layout_from_spec,
                                          param_schema_for_layers)


class TestLegalTp:
    def test_qwen3_8b_legal_set(self):
        assert legal_tp_sizes(
            hidden_size=4096,
            num_attention_heads=32,
            ffn_hidden_size=12288,
            num_query_groups=8,
            padded_vocab_size=151936,
        ) == (1, 2, 4, 8)

    def test_tp3_is_illegal_for_qwen3_8b(self):
        # The design doc's §10-4 example: "tp4 loses one rank -> tp3" is not a
        # legal in-place shrink for Qwen3-8B; the legal shrink is tp4 -> tp2.
        legal = legal_tp_sizes(
            hidden_size=4096,
            num_attention_heads=32,
            ffn_hidden_size=12288,
            num_query_groups=8,
            padded_vocab_size=151936,
        )
        assert 3 not in legal
        assert 2 in legal

    def test_none_dims_are_ignored(self):
        assert legal_tp_sizes(hidden_size=8) == (1, 2, 4, 8)

    def test_agrees_with_validate_stage_local_model_dims(self):
        kwargs = dict(
            hidden_size=120,
            num_attention_heads=40,
            ffn_hidden_size=240,
        )
        legal = set(legal_tp_sizes(**kwargs))
        for tp in range(1, 9):
            layout = layout_from_spec([(0, 1, [(0, 4, tp, list(range(tp)))])])
            if tp in legal:
                layout.validate_stage_local_model_dims(**kwargs)
            else:
                with pytest.raises(ValueError):
                    layout.validate_stage_local_model_dims(**kwargs)


def _make_checker(source, failed, dims, gbs=4, mbs=1, **kwargs):
    return RecoveryConstraintChecker(
        source=source,
        failed_ranks=frozenset(failed),
        model_dims=dims,
        global_batch_size=gbs,
        micro_batch_size=mbs,
        **kwargs,
    )


class TestAllSurvivorsPlaced:
    SOURCE = layout_from_spec(
        [
            (0, 2, [(0, 2, 2, [0, 1]), (2, 4, 2, [2, 3])]),
            (1, 2, [(0, 4, 4, [4, 5, 6, 7])]),
        ]
    )

    def test_idle_bystander_rank_is_rejected(self):
        # Ranks 3 and 4 survive but are placed nowhere: at runtime every world
        # member needs a stage identity, so the checker must reject "spectator
        # ranks". The migration planner would ACCEPT this target (subset
        # suffices) — the exact gap §9-4 closes; pinned below.
        target = layout_from_spec(
            [
                (0, 2, [(0, 2, 2, [1, 2]), (2, 4, 1, [5])]),
                (1, 2, [(0, 4, 2, [6, 7])]),
            ]
        )
        checker = _make_checker(self.SOURCE, {0}, SMALL_DIMS)
        report = checker.check(target)
        assert not report.ok
        assert report.violation_codes == {ALL_RANKS_PLACED}

    def test_planner_would_have_accepted_the_bystander(self):
        # Pins that the constraint is *ours*: build_migration_plan's documented
        # precondition is only a rank subset, so this must NOT raise.
        target = layout_from_spec(
            [
                (0, 2, [(0, 2, 2, [1, 2]), (2, 4, 1, [5])]),
                (1, 2, [(0, 4, 2, [6, 7])]),
            ]
        )
        plan = build_migration_plan(self.SOURCE, target, param_schema_for_layers(4), {0})
        assert plan is not None

    def test_exact_placement_passes(self):
        # All seven survivors {1..7} placed, tp sizes in {1, 2, 4}, sum(b)=4.
        target = layout_from_spec(
            [
                (0, 2, [(0, 2, 2, [1, 2]), (2, 4, 2, [3, 5])]),
                (1, 2, [(0, 2, 1, [4]), (2, 4, 2, [6, 7])]),
            ]
        )
        checker = _make_checker(self.SOURCE, {0}, SMALL_DIMS)
        assert checker.check(target).ok

    def test_foreign_rank_rejected(self):
        # Places rank 9 *in addition to* every survivor, so the only violation
        # is the foreign rank itself.
        target = layout_from_spec(
            [
                (0, 2, [(0, 2, 2, [1, 2]), (2, 4, 2, [3, 5])]),
                (1, 2, [(0, 2, 2, [4, 7]), (2, 4, 2, [6, 9])]),  # rank 9 never existed
            ]
        )
        checker = _make_checker(self.SOURCE, {0}, SMALL_DIMS)
        report = checker.check(target)
        assert report.violation_codes == {TARGET_NOT_SUBSET}

    def test_failed_rank_placed_rejected(self):
        # Places failed rank 0 *in addition to* every survivor, so the only
        # violation is the resurrection itself.
        target = layout_from_spec(
            [
                (0, 2, [(0, 2, 2, [0, 2]), (2, 4, 2, [3, 5])]),
                (1, 2, [(0, 2, 2, [4, 1]), (2, 4, 2, [6, 7])]),
            ]
        )
        checker = _make_checker(self.SOURCE, {0}, SMALL_DIMS)
        report = checker.check(target)
        assert report.violation_codes == {FAILED_RANK_PLACED}


class TestGbsMicrobatchAccounting:
    SOURCE = layout_from_spec(
        [(0, 2, [(0, 2, 2, [0, 1]), (2, 4, 2, [2, 3])]), (1, 2, [(0, 4, 4, [4, 5, 6, 7])])]
    )

    def test_exact_sum_passes(self):
        target = layout_from_spec(
            [
                (0, 3, [(0, 2, 2, [1, 2]), (2, 4, 2, [3, 5])]),
                (1, 1, [(0, 2, 1, [4]), (2, 4, 2, [6, 7])]),
            ]
        )
        checker = _make_checker(self.SOURCE, {0}, SMALL_DIMS, gbs=4, mbs=1)
        assert checker.check(target).ok

    def test_off_by_one_rejected(self):
        target = layout_from_spec(
            [
                (0, 3, [(0, 2, 2, [1, 2]), (2, 4, 2, [3, 5])]),
                (1, 2, [(0, 2, 1, [4]), (2, 4, 2, [6, 7])]),
            ]
        )
        checker = _make_checker(self.SOURCE, {0}, SMALL_DIMS, gbs=4, mbs=1)
        report = checker.check(target)
        assert report.violation_codes == {MICROBATCH_SUM}

    def test_nonunit_mbs_scaling(self):
        # GBS = mbs * sum(b_i) exactly (fact C): mbs=2 doubles the requirement.
        target = layout_from_spec(
            [
                (0, 1, [(0, 2, 2, [1, 2]), (2, 4, 2, [3, 5])]),
                (1, 1, [(0, 2, 1, [4]), (2, 4, 2, [6, 7])]),
            ]
        )
        ok = _make_checker(self.SOURCE, {0}, SMALL_DIMS, gbs=4, mbs=2)
        assert ok.check(target).ok
        bad = _make_checker(self.SOURCE, {0}, SMALL_DIMS, gbs=6, mbs=2)
        assert bad.check(target).violation_codes == {MICROBATCH_SUM}


class TestCoverageGate:
    # Killing both rank 0 and rank 4 leaves layer 0's [0, 1/2) slice ownerless.
    SOURCE = layout_from_spec(
        [(0, 2, [(0, 2, 2, [0, 1]), (2, 4, 2, [2, 3])]), (1, 2, [(0, 4, 2, [4, 5])])]
    )

    def test_unrecoverable_fault_reports_coverage_gap(self):
        checker = _make_checker(self.SOURCE, {0, 4}, SMALL_DIMS)
        report = checker.context_report()
        assert not report.ok
        assert COVERAGE_GAP in report.violation_codes

    def test_gate_matches_migration_is_feasible(self):
        for failed in ({0}, {4}, {0, 4}, {0, 1}, {2}, set()):
            checker = _make_checker(self.SOURCE, failed, SMALL_DIMS)
            has_gap = COVERAGE_GAP in checker.context_report().violation_codes
            assert has_gap != migration_is_feasible(self.SOURCE, failed)

    def test_layer_count_mismatch(self):
        # All five survivors {1..5} placed (tp=5 is legal for SMALL_DIMS), so
        # the only violation is the 3-vs-4 layer count.
        other_layers = layout_from_spec([(0, 4, [(0, 3, 5, [1, 2, 3, 4, 5])])])
        checker = _make_checker(self.SOURCE, {0}, SMALL_DIMS)
        report = checker.check(other_layers)
        assert report.violation_codes == {LAYER_COUNT_MISMATCH}


class TestMemoryBudget:
    SOURCE = layout_from_spec(
        [(0, 2, [(0, 2, 2, [0, 1]), (2, 4, 2, [2, 3])]), (1, 2, [(0, 4, 4, [4, 5, 6, 7])])]
    )

    def test_over_budget_stage_rejected(self):
        target = layout_from_spec(
            [
                (0, 2, [(0, 4, 4, [1, 2, 3, 5])]),
                (1, 2, [(0, 2, 1, [4]), (2, 4, 2, [6, 7])]),
            ]
        )
        # Fat stages (>= 2 layers) blow the budget; thin ones fit.
        estimator = lambda stage: 1e9 if stage.num_layers >= 2 else 1e6
        checker = _make_checker(
            self.SOURCE, {0}, SMALL_DIMS, hbm_bytes_per_gpu=5e8, stage_memory_bytes=estimator
        )
        report = checker.check(target)
        assert report.violation_codes == {HBM_EXCEEDED}

    def test_no_estimator_skips_check(self):
        target = layout_from_spec(
            [
                (0, 2, [(0, 4, 4, [1, 2, 3, 5])]),
                (1, 2, [(0, 2, 1, [4]), (2, 4, 2, [6, 7])]),
            ]
        )
        checker = _make_checker(self.SOURCE, {0}, SMALL_DIMS)
        assert checker.check(target).ok


class TestExhaustiveSmallUniverse:
    """Checker accept-set == independently re-derived legal set.

    Universe: survivors {1,2,3,4} of a 5-rank world (rank 0 failed), L=3,
    dims with legal tp {1,2,4} (3 deliberately illegal), mbs=1, GBS=4 with
    microbatch sums enumerated over {3, 4} (3 deliberately wrong). The oracle
    legality rule is written out by hand here and shares no code with the
    checker. Every accepted layout must also yield an exact migration plan.
    """

    SOURCE = layout_from_spec(
        [(0, 2, [(0, 1, 2, [0, 1]), (1, 3, 2, [2, 3])]), (1, 2, [(0, 3, 1, [4])])]
    )
    SURVIVORS = (1, 2, 3, 4)
    NUM_LAYERS = 3
    LEGAL_SIZES = (1, 2, 4)
    CORRECT_MB_SUM = 4

    @staticmethod
    def _ordered_partitions(ranks, sizes):
        if not ranks:
            yield ()
            return
        for size in sorted({s for s in sizes if s <= len(ranks)} | {3}):
            if size > len(ranks):
                continue
            for first in itertools.combinations(ranks, size):
                rest = tuple(r for r in ranks if r not in first)
                for tail in TestExhaustiveSmallUniverse._ordered_partitions(rest, sizes):
                    yield (first,) + tail

    @staticmethod
    def _replica_splits(groups):
        n = len(groups)
        for mask in range(1 << (n - 1)):
            boundaries = [0] + [i + 1 for i in range(n - 1) if mask >> i & 1] + [n]
            yield tuple(
                tuple(groups[boundaries[k] : boundaries[k + 1]])
                for k in range(len(boundaries) - 1)
            )

    @staticmethod
    def _layer_cut_points(num_stages, num_layers):
        yield from itertools.combinations(range(1, num_layers), num_stages - 1)

    @staticmethod
    def _compositions(total, parts):
        if parts == 1:
            yield (total,)
            return
        for head in range(1, total - parts + 2):
            for tail in TestExhaustiveSmallUniverse._compositions(total - head, parts - 1):
                yield (head,) + tail

    def _enumerate_specs(self):
        for groups in self._ordered_partitions(self.SURVIVORS, self.LEGAL_SIZES):
            for replicas in self._replica_splits(groups):
                cut_options = [
                    list(self._layer_cut_points(len(run), self.NUM_LAYERS))
                    for run in replicas
                ]
                if any(not opts for opts in cut_options):
                    continue
                for cuts in itertools.product(*cut_options):
                    stage_spec_per_replica = []
                    for run, cut in zip(replicas, cuts):
                        bounds = (0,) + cut + (self.NUM_LAYERS,)
                        stage_spec_per_replica.append(
                            [
                                (bounds[i], bounds[i + 1], len(run[i]), tuple(run[i]))
                                for i in range(len(run))
                            ]
                        )
                    num_replicas = len(replicas)
                    for mb_sum in (3, self.CORRECT_MB_SUM):
                        if mb_sum < num_replicas:
                            continue
                        for mb in self._compositions(mb_sum, num_replicas):
                            yield (
                                [
                                    (idx, mb[idx], stage_spec_per_replica[idx])
                                    for idx in range(num_replicas)
                                ],
                                mb_sum,
                                {len(g) for g in groups},
                            )

    def test_checker_matches_oracle_on_whole_universe(self):
        checker = _make_checker(self.SOURCE, {0}, SMALL_DIMS, gbs=4, mbs=1)
        schema = param_schema_for_layers(self.NUM_LAYERS)
        accepted = rejected = 0
        illegal_tp_seen = illegal_mb_seen = False
        for spec, mb_sum, group_sizes in self._enumerate_specs():
            target = layout_from_spec(spec)
            report = checker.check(target)
            oracle_ok = (
                mb_sum == self.CORRECT_MB_SUM
                and group_sizes <= set(self.LEGAL_SIZES)
            )
            assert report.ok == oracle_ok, spec
            if oracle_ok:
                accepted += 1
                # Accepted targets must be exactly plannable (doc: the coverage
                # gate is *exactly* build_migration_plan's condition).
                build_migration_plan(self.SOURCE, target, schema, {0})
            else:
                rejected += 1
                illegal_tp_seen |= bool(group_sizes - set(self.LEGAL_SIZES))
                illegal_mb_seen |= mb_sum != self.CORRECT_MB_SUM
        # The universe must genuinely discriminate both violation flavors.
        assert illegal_tp_seen and illegal_mb_seen
        assert accepted > 50 and rejected > 50, (accepted, rejected)


class TestRecoveryHbmBudget:
    # At 64 GiB the TP2 PP2 layout fits. A TP1 shrink of the first stage
    # exceeds the same budget with weights and optimizer state alone.
    BUDGET = 64 * 2**30
    SOURCE = [
        (0, 4, [(0, 18, 2, [0, 1]), (18, 36, 2, [2, 3])]),
        (1, 4, [(0, 18, 2, [4, 5]), (18, 36, 2, [6, 7])]),
    ]

    def _checker(self, estimate, budget=BUDGET):
        return RecoveryConstraintChecker(
            source=layout_from_spec(self.SOURCE),
            failed_ranks=frozenset({1}),
            model_dims=QWEN3_8B_DIMS,
            global_batch_size=8,
            micro_batch_size=1,
            hbm_bytes_per_gpu=budget,
            stage_memory_bytes=estimate,
        )

    def test_tp1_shrink_of_a_37gb_stage_exceeds_the_budget(self):
        estimate = replica_stage_memory_estimator(QWEN3_8B_SHAPE, 36)
        source = layout_from_spec(self.SOURCE)
        replica = source.replicas[0]
        first = replica.stages[0]
        assert estimate(first) < estimate.for_replica_stage(first, replica) < self.BUDGET
        checker = self._checker(estimate)
        assert HBM_EXCEEDED not in checker.check(source).violation_codes
        assert HBM_EXCEEDED in self._checker(estimate, self.BUDGET * 0.7).check(source).violation_codes
        shrunk = layout_from_spec([
            (0, 4, [(0, 18, 1, [0]), (18, 36, 2, [2, 3])]),
            (1, 4, [(0, 18, 2, [4, 5]), (18, 36, 2, [6, 7])]),
        ])
        assert HBM_EXCEEDED in checker.check(shrunk).violation_codes

    def test_last_stage_carries_the_output_head(self):
        estimate = replica_stage_memory_estimator(QWEN3_8B_SHAPE, 36)
        first, last = layout_from_spec(self.SOURCE).replicas[0].stages
        # Same 18 layers either way; embedding vs output head + final norm.
        delta = (QWEN3_8B_SHAPE.final_norm_params * QWEN3_8B_SHAPE.bytes_factor
                 + 4 * 2048 * QWEN3_8B_SHAPE.padded_vocab_size) / 2
        assert estimate(last) - estimate(first) == pytest.approx(delta)
