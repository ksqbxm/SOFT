"""Search-layer tests (design doc §10-3): certified completeness and contracts.

Oracle-independence statement (plan §3): the enumeration oracle shares the
qmodel/rmodel implementations with the search under test — equality verifies
that REGION PRUNING NEVER CUTS THE OPTIMUM, not that the models are right
(model correctness lives in the E7 gates and the independent cap-check/DP
brute-force oracles).
"""

import dataclasses

import pytest
from megatron.core.recovery_decision.compiler import decide
from megatron.core.recovery_decision.constraints import \
    RecoveryConstraintChecker
from megatron.core.recovery_decision.legal_tp import legal_tp_sizes
from megatron.core.recovery_decision.objective import ExponentialHazard
from megatron.core.recovery_decision.qmodel import (PhysicalCore, QModel,
                                                    StageTau, WorkloadSpec)
from megatron.core.recovery_decision.rmodel import BwTrack, RModel
from megatron.core.recovery_decision.search import RecoverySearch, SearchConfig
from megatron.core.recovery_decision.templates import spec_of, surgical_candidates
from recovery_decision_test_utils import (QWEN3_8B_DIMS, layout_from_spec,
                                          param_schema_for_layers)

SHAPE_PAR = 4e6  # keeps synthetic tau admissible (see test_qmodel fixtures)


def make_stack(num_layers, gbs, mbs, dims, *, peak_tflops=1.0,
               theta_us_per_layer=None):
    from megatron.core.recovery_decision.model_shape import ModelShape

    workload = WorkloadSpec(
        seq_length=64,  # small: keeps FLOPs bounds tiny vs synthetic tau
        micro_batch_size=mbs,
        model_shape=ModelShape(
            decoder_params_per_layer=SHAPE_PAR,
            embedding_params=1e5,
            output_params=1e5,
            final_norm_params=64.0,
        ),
    )
    # Peak tuned so tau sits ~1.5-2x above the physical stage bound:
    # q_ub then tracks the evaluated q closely enough for region pruning to
    # engage (soundness holds at any ratio; efficacy needs a sane one).
    core = PhysicalCore(peak_tflops=peak_tflops, peak_source="spec")
    tau = StageTau(
        theta_us_per_layer=theta_us_per_layer
        or {1: 400.0, 2: 250.0, 4: 150.0, 5: 130.0},
        delta_us={1: 100.0, 2: 80.0, 4: 60.0, 5: 55.0},
        delta_F_us=30.0,
        delta_L_us=40.0,
    )
    qmodel = QModel(
        core=core, tau_fwd=tau, tau_bwd=tau, workload=workload, gbs=gbs,
        link_latency_us=5.0,
    )
    rmodel = RModel(w_const_s=0.05, rho_overlap=0.0, z_i_s=0.0)
    # Aggressive rate so h(r) separates candidates and the ladder's
    # region pruning genuinely engages (soundness is rate-independent).
    hazard = ExponentialHazard(rate=2.0)
    return qmodel, rmodel, hazard


def make_search(source, failed, num_layers, gbs=8, mbs=1, dims=QWEN3_8B_DIMS,
                *, peak_tflops=1.0, theta_us_per_layer=None):
    qmodel, rmodel, hazard = make_stack(
        num_layers, gbs, mbs, dims,
        peak_tflops=peak_tflops, theta_us_per_layer=theta_us_per_layer)
    checker = RecoveryConstraintChecker(
        source=source,
        failed_ranks=frozenset(failed),
        model_dims=dims,
        global_batch_size=gbs,
        micro_batch_size=mbs,
    )
    legal = legal_tp_sizes(
        hidden_size=dims.hidden_size,
        num_attention_heads=dims.num_attention_heads,
        ffn_hidden_size=dims.ffn_hidden_size,
    )
    return RecoverySearch(
        source=source,
        failed_ranks=failed,
        param_schema=param_schema_for_layers(num_layers),
        checker=checker,
        qmodel=qmodel,
        rmodel=rmodel,
        hazard=hazard,
        bw_lb=BwTrack(per_gpu_bytes_per_s=2e6, name="spec"),
        mode="certified",
        legal_tps=legal,
    )


# Small worlds (5-6 surviving ranks): the universe stays brute-forceable in
# CI while exercising templates, pruning, and the completeness property.
WORLDS = [
    # (num_layers, source_spec, failed)
    (4, [(0, 2, [(0, 2, 2, [0, 1]), (2, 4, 2, [2, 3])]),
         (1, 2, [(0, 4, 2, [4, 5])])], {0}),
    (3, [(0, 4, [(0, 1, 1, [0]), (1, 3, 2, [1, 2])]),
         (1, 4, [(0, 3, 4, [3, 4, 5, 6])])], {6}),
    (4, [(0, 4, [(0, 4, 4, [0, 1, 2, 3])]),
         (1, 4, [(0, 2, 1, [4]), (2, 4, 1, [5])])], {2}),
]


class TestCertifiedCompleteness:
    @pytest.mark.parametrize("num_layers,source_spec,failed", WORLDS)
    def test_search_matches_enumeration_ground_truth(self, num_layers, source_spec, failed):
        source = layout_from_spec(source_spec)
        search = make_search(source, failed, num_layers)
        universe = list(search.enumerate_all_layouts())
        assert len(universe) > 30  # the universe genuinely discriminates
        truth = search.brute_force_best(universe=universe)
        assert truth is not None
        outcome = search.search(SearchConfig(budget_ms=1e9), universe=universe)
        assert outcome.best is not None
        assert outcome.best.j == pytest.approx(truth.j), (
            outcome.best.j,
            truth.j,
            outcome.evaluated,
        )
        # Pruning must actually fire somewhere across the worlds (checked in
        # aggregate below) yet never change the optimum.

    def test_ladder_saves_work_without_changing_optimum(self):
        # Pruning's value: the search fully evaluates strictly fewer candidates
        # than the brute-force oracle while returning the same optimum.
        saved = 0
        for num_layers, source_spec, failed in WORLDS:
            source = layout_from_spec(source_spec)
            search = make_search(source, failed, num_layers)
            universe = list(search.enumerate_all_layouts())
            truth = search.brute_force_best(universe=universe)
            outcome = search.search(SearchConfig(budget_ms=1e9), universe=universe)
            assert outcome.best.j == pytest.approx(truth.j)
            saved += max(0, len(universe) - outcome.evaluated)
        assert saved > 0

    def test_anytime_budget_zero_still_returns_incumbent(self):
        num_layers, source_spec, failed = WORLDS[0]
        source = layout_from_spec(source_spec)
        search = make_search(source, failed, num_layers)
        universe = list(search.enumerate_all_layouts())
        outcome = search.search(SearchConfig(budget_ms=0.0), universe=universe)
        assert outcome.best is not None
        assert outcome.truncated and outcome.remaining_classes
        assert sum(outcome.counts_by_class.values()) == outcome.evaluated
        # A template-sourced incumbent must be a legal, plannable candidate.
        report = search.checker.check(outcome.best.layout)
        assert report.ok

    def test_coverage_gap_fault_returns_no_candidate(self):
        # Kill the only owners of layer 0-1's first TP slice in replica 0 AND
        # both owners of replica 1's stage over those layers: layer 0's
        # [0, 1/2) slice has no surviving owner.
        source = layout_from_spec(
            [
                (0, 4, [(0, 4, 2, [0, 1])]),
                (1, 4, [(0, 2, 2, [2, 3]), (2, 4, 2, [4, 5])]),
            ]
        )
        search = make_search(source, {0, 2}, 4)
        outcome = search.search(SearchConfig(budget_ms=10.0), universe=[])
        assert outcome.best is None


class TestAdmissiblePruning:
    # Order-breaking but ADMISSIBLE theta: every theta_tp sits above its
    # FLOPs lower bound (peak=1: lb = 512us/layer/tp), yet narrow TP is
    # tau-best while wide TP is FLOPs-best — q_ub orders candidates
    # differently than the evaluated q while q <= q_ub holds everywhere.
    # This is the calibrated regime the rung machinery must stay sound in.
    ORDER_BREAK_THETA = {1: 530.0, 2: 640.0, 4: 900.0, 5: 960.0}

    @pytest.mark.parametrize("num_layers,source_spec,failed", WORLDS)
    def test_q_ub_dominates_evaluated_q_when_order_breaks(self, num_layers,
                                                          source_spec, failed):
        # The ladder's rung membership and its two-branch upper bound are
        # keyed on q_ub DOMINATING the evaluated q. The retired fill-form
        # q_ub violated that (the 1F1B simulator overlaps the pipeline fill
        # the linear model charges for), so pruning could outrank the true
        # optimum; the zero-fill form must dominate for every candidate.
        source = layout_from_spec(source_spec)
        search = make_search(
            source, failed, num_layers,
            theta_us_per_layer=self.ORDER_BREAK_THETA,
        )
        universe = list(search.enumerate_all_layouts())
        checked = 0
        for spec in universe:
            ev = search.evaluate(spec)
            if ev is None:
                continue
            rec = search._lb_components(spec)
            assert rec is not None
            assert ev.q <= rec["q_ub"] * (1 + 1e-9), (
                spec, ev.q, rec["q_ub"])
            checked += 1
        assert checked > 0

    @pytest.mark.parametrize("num_layers,source_spec,failed", WORLDS)
    def test_completeness_when_q_ub_order_breaks(self, num_layers,
                                                 source_spec, failed):
        # With q <= q_ub sound, the two-branch rung supremum keeps the
        # certified-completeness contract even when the q_ub ordering and
        # the evaluated-q ordering disagree (the credit term B/q saturates
        # for slow-q members of high-q_ub rungs).
        source = layout_from_spec(source_spec)
        search = make_search(
            source, failed, num_layers,
            theta_us_per_layer=self.ORDER_BREAK_THETA,
        )
        universe = list(search.enumerate_all_layouts())
        truth = search.brute_force_best(universe=universe)
        assert truth is not None
        outcome = search.search(SearchConfig(budget_ms=1e9), universe=universe)
        assert outcome.best is not None
        assert outcome.best.j == pytest.approx(truth.j), (
            outcome.best.j,
            truth.j,
            outcome.evaluated,
            outcome.skipped_by_pruning,
        )

    def test_list_form_universe_flows_through_search_and_oracle(self):
        # a0d3f77 regression pin: spec_of yields the nested-LIST spec form
        # while the ladder keys specs by set membership. A FEASIBLE list-form
        # member (not one the cheap-bound filter happens to reject) must flow
        # through search and brute_force_best without TypeError, and a
        # mixed tuple+list universe must canonical-dedup to one evaluation.
        num_layers, source_spec, failed = WORLDS[0]
        source = layout_from_spec(source_spec)
        search = make_search(source, failed, num_layers)
        tuple_universe = list(search.enumerate_all_layouts())
        truth = search.brute_force_best(universe=tuple_universe)
        assert truth is not None
        list_form = spec_of(truth.layout)
        assert isinstance(list_form, list)  # the production adapter's form

        outcome = search.search(
            SearchConfig(budget_ms=1e9), universe=[list_form]
        )
        assert outcome.best is not None
        assert outcome.best.j == pytest.approx(truth.j)

        oracle = search.brute_force_best(universe=[list_form])
        assert oracle is not None
        assert oracle.j == pytest.approx(truth.j)

        mixed = search.search(
            SearchConfig(budget_ms=1e9),
            universe=[
                truth.spec,
                # the SAME candidate in spec_of's nested-list form (mb is
                # part of the canonical form, so listify truth.spec itself —
                # spec_of(layout) carries the cap-check re-split and is a
                # different candidate by construction)
                [
                    [rid, mb, [[l0, l1, tp, list(ranks)] for l0, l1, tp, ranks in stages]]
                    for rid, mb, stages in truth.spec
                ],
            ],
        )
        assert mixed.best is not None
        assert mixed.best.j == pytest.approx(truth.j)
        # canonical dedup: both forms are one candidate, evaluated at most
        # once in the ladder (0 when the warm start already covered it).
        # Warm-start evaluations count too; an empty universe measures them.
        warm = search.search(SearchConfig(budget_ms=1e9), universe=[]).evaluated
        assert mixed.evaluated <= warm + 1

    def test_max_evaluations_caps_the_ladder_deterministically(self):
        # The count cap must bind before wall-clock: capping at 3 evaluates
        # exactly 3 ladder members on any machine (every survivor decides
        # independently, so the incumbent must not depend on timing).
        num_layers, source_spec, failed = WORLDS[0]
        source = layout_from_spec(source_spec)
        search = make_search(source, failed, num_layers)
        universe = list(search.enumerate_all_layouts())
        outcome = search.search(
            SearchConfig(budget_ms=1e9, max_evaluations=3), universe=universe
        )
        assert outcome.evaluated <= 3
        assert outcome.best is not None  # warm-start incumbent survives
        replay = search.search(
            SearchConfig(budget_ms=1e9, max_evaluations=3), universe=universe
        )
        assert (replay.evaluated, replay.best.spec, replay.best.j) == (
            outcome.evaluated, outcome.best.spec, outcome.best.j)

    def test_z_i_counted_exactly_once(self):
        # z_i is applied at composition inside RModel.credited_r; evaluate()
        # must not pre-add it (the pre-fix double count inflated R by z_i for
        # every healthy candidate and no fixture ran z_i != 0).
        num_layers, source_spec, failed = WORLDS[0]
        source = layout_from_spec(source_spec)
        search = make_search(source, failed, num_layers)
        universe = list(search.enumerate_all_layouts())
        picked = None
        for spec in universe:
            ev = search.evaluate(spec)
            if ev is not None and ev.r > 0.0 and ev.healthy_ids:
                picked = spec
                ev_zero = ev
                break
        assert picked is not None, "fixture must contain an unclamped healthy candidate"
        delta = 0.5
        search.rmodel = dataclasses.replace(search.rmodel, z_i_s=delta)
        ev_z = search.evaluate(picked)
        assert ev_z.r == pytest.approx(ev_zero.r + delta)


class TestSurgicalTemplates:
    def test_all_template_candidates_pass_checker_or_are_filtered(self):
        num_layers, source_spec, failed = WORLDS[1]
        source = layout_from_spec(source_spec)
        search = make_search(source, failed, num_layers)
        legal = search.legal_tps
        kinds = set()
        produced = 0
        for kind, spec in surgical_candidates(source, failed, legal_tps=legal):
            kinds.add(kind)
            produced += 1
            ev = search.evaluate(spec)
            # evaluate() returns None for checker-rejected or unplannable
            # specs; when it succeeds the candidate is fully legal.
            if ev is not None:
                assert search.checker.check(ev.layout).ok
        assert produced > 0
        assert "replica_rearrange" in kinds

    def test_no_illegal_tp_ever_appears_for_qwen_dims(self):
        num_layers, source_spec, failed = WORLDS[0]
        source = layout_from_spec(source_spec)
        search = make_search(source, failed, num_layers)
        legal = set(search.legal_tps)
        for _kind, spec in surgical_candidates(
            source, failed, legal_tps=search.legal_tps
        ):
            for _rid, _mb, stages in spec:
                for _l0, _l1, tp, _ranks in stages:
                    assert tp in legal


class TestCompilerContract:
    def test_decision_output_contract(self):
        num_layers, source_spec, failed = WORLDS[0]
        source = layout_from_spec(source_spec)
        qmodel, rmodel, hazard = make_stack(num_layers, 8, 1, QWEN3_8B_DIMS)
        legal = legal_tp_sizes(
            hidden_size=QWEN3_8B_DIMS.hidden_size,
            num_attention_heads=QWEN3_8B_DIMS.num_attention_heads,
            ffn_hidden_size=QWEN3_8B_DIMS.ffn_hidden_size,
        )
        search_probe = make_search(source, failed, num_layers)
        universe = list(search_probe.enumerate_all_layouts())
        decision = decide(
            source=source,
            failed_ranks=failed,
            param_schema=param_schema_for_layers(num_layers),
            model_dims=QWEN3_8B_DIMS,
            gbs=8,
            mbs=1,
            qmodel=qmodel,
            rmodel=rmodel,
            hazard=hazard,
            bw_lb=BwTrack(per_gpu_bytes_per_s=2e6, name="spec"),
            legal_tps=legal,
            universe=universe,
        )
        assert decision.ok
        checker = search_probe.checker
        assert checker.check(decision.new_layout).ok
        # Same-global-window contract: every healthy replica's recovery plan
        # carries the full window (fact A).
        window = None
        for plan in decision.recovery_microbatch_plans.values():
            if window is None:
                window = plan.global_num_samples
            assert plan.global_num_samples == window
        assert window == 8
        plans = list(decision.recovery_microbatch_plans.values())
        assert tuple(p.local_num_microbatches for p in plans) == decision.outcome.best.recovery_microbatches
        offset = 0
        for plan in plans:
            assert plan.global_sample_offset == offset
            offset += plan.local_num_samples
        assert offset == window
        # Rebuild ids derive from the ownership diff.
        healthy = search_probe._healthy_ids(decision.new_layout)
        expected_rebuild = frozenset(
            r.replica_id for r in decision.new_layout.replicas
        ) - healthy
        assert decision.rebuild_target_replica_ids == expected_rebuild
        assert decision.mode_label == "certified"  # spec peak, delta_T = 0

    def test_no_floor_label_when_peak_is_measured(self):
        num_layers, source_spec, failed = WORLDS[0]
        source = layout_from_spec(source_spec)
        qmodel, rmodel, hazard = make_stack(num_layers, 8, 1, QWEN3_8B_DIMS)
        qmodel = QModel(
            core=PhysicalCore(peak_tflops=10.0, peak_source="measured-best"),
            tau_fwd=qmodel.tau_fwd,
            tau_bwd=qmodel.tau_bwd,
            workload=qmodel.workload,
            gbs=8,
        )
        legal = legal_tp_sizes(
            hidden_size=QWEN3_8B_DIMS.hidden_size,
            num_attention_heads=QWEN3_8B_DIMS.num_attention_heads,
            ffn_hidden_size=QWEN3_8B_DIMS.ffn_hidden_size,
        )
        decision = decide(
            source=source,
            failed_ranks=failed,
            param_schema=param_schema_for_layers(num_layers),
            model_dims=QWEN3_8B_DIMS,
            gbs=8,
            mbs=1,
            qmodel=qmodel,
            rmodel=rmodel,
            hazard=hazard,
            bw_lb=BwTrack(per_gpu_bytes_per_s=2e6, name="measured-best"),
            legal_tps=legal,
        )
        assert decision.mode_label == "no-floor"
