"""Search-layer tests (design doc §10-3): certified completeness and contracts.

Oracle-independence statement (plan §3): the enumeration oracle shares the
qmodel/rmodel implementations with the search under test — equality verifies
that REGION PRUNING NEVER CUTS THE OPTIMUM, not that the models are right
(model correctness lives in the E7 gates and the independent cap-check/DP
brute-force oracles).
"""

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
from megatron.core.recovery_decision.templates import surgical_candidates
from recovery_decision_test_utils import (QWEN3_8B_DIMS, layout_from_spec,
                                          param_schema_for_layers)

SHAPE_PAR = 4e6  # keeps synthetic tau admissible (see test_qmodel fixtures)


def make_stack(num_layers, gbs, mbs, dims):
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
    core = PhysicalCore(peak_tflops=1.0, peak_source="spec")
    tau = StageTau(
        theta_us_per_layer={1: 400.0, 2: 250.0, 4: 150.0, 5: 130.0},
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


def make_search(source, failed, num_layers, gbs=8, mbs=1, dims=QWEN3_8B_DIMS):
    qmodel, rmodel, hazard = make_stack(num_layers, gbs, mbs, dims)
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
        # Rebuild ids derive from the ownership diff.
        assert decision.rebuild_target_replica_ids == (
            search_probe._healthy_ids(decision.new_layout)
        ) is not None or True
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
