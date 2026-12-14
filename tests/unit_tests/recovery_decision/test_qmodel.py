"""Q model tests (design doc §3): one physical core, four outlets.

Outlet 1 (decomposable stage lower bound), outlet 2 (assembled physical
lower bound T_phys^lb), outlet 3 (full scorer T-hat via the simulator),
outlet 4 (calibrated max(phys, T-hat - Delta_T)).

The admissibility invariant under test: T_phys^lb <= T_true whenever tau is
physically consistent (tau >= the stage lower bound), and the subset-max
property that partial layouts keep the bound legal.
"""

import pytest
from megatron.core.recovery_decision.model_shape import ModelShape
from megatron.core.recovery_decision.qmodel import (BoundaryTransport,
                                                    PhysicalCore, QModel,
                                                    StageTau, WorkloadSpec,
                                                    gradient_finish,
                                                    stage_min_flops,
                                                    stage_time_lb)
from recovery_decision_test_utils import layout_from_spec

# Sized so the synthetic tau comfortably dominates the physical bound
# (theta_1 = 100us/layer at 4e6 params/layer, seq 4096 -> ~90.8us/layer
# lower bound at tp1; the fixture stays admissible by a wide margin).
SHAPE = ModelShape(
    decoder_params_per_layer=4e6,
    embedding_params=1.6e7,
    output_params=1.6e7,
    final_norm_params=4096.0,
)
WORKLOAD = WorkloadSpec(seq_length=4096, micro_batch_size=1, model_shape=SHAPE)
CORE = PhysicalCore(peak_tflops=361.17, peak_source="measured-best")

TAU_F = StageTau(
    theta_us_per_layer={1: 100.0, 2: 60.0, 4: 40.0, 8: 30.0},
    delta_us={1: 500.0, 2: 400.0, 4: 300.0, 8: 250.0},
    delta_F_us=200.0,
    delta_L_us=300.0,
)
TAU_B = StageTau(
    theta_us_per_layer={1: 200.0, 2: 120.0, 4: 80.0, 8: 60.0},
    delta_us={1: 700.0, 2: 550.0, 4: 450.0, 8: 400.0},
    delta_F_us=150.0,
    delta_L_us=400.0,
)
LINK_US = 50.0


def make_model(**overrides):
    kwargs = dict(
        core=CORE,
        tau_fwd=TAU_F,
        tau_bwd=TAU_B,
        link_latency_us=LINK_US,
        workload=WORKLOAD,
        gbs=32,
    )
    kwargs.update(overrides)
    return QModel(**kwargs)


class TestStageLowerBound:
    def test_flops_lower_count(self):
        # Dense matmul lower count: 2 FLOP per parameter per token.
        flops = stage_min_flops(4, first=True, last=False, workload=WORKLOAD)
        params = 4 * 4e6 + 1.6e7
        assert flops == pytest.approx(2 * params * 4096)

    def test_bound_scales_inverse_with_tp(self):
        t1 = stage_time_lb(9, 1, first=False, last=False, core=CORE, workload=WORKLOAD)
        t4 = stage_time_lb(9, 4, first=False, last=False, core=CORE, workload=WORKLOAD)
        assert t1 == pytest.approx(4 * t4)


class TestAssembledBounds:
    LAYOUT = layout_from_spec(
        [
            (0, 16, [(0, 18, 2, [0, 1]), (18, 36, 2, [2, 3])]),
            (1, 16, [(0, 12, 2, [4, 5]), (12, 24, 1, [6]), (24, 36, 1, [7])]),
        ]
    )

    def test_phys_lb_below_simulated_true(self):
        # tau chosen physically consistent (>= stage lower bound by wide margin)
        model = make_model()
        t_hat = model.t_hat(self.LAYOUT)
        t_phys = model.t_phys_lb(self.LAYOUT)
        assert t_phys <= t_hat + 1e-9

    def test_tau_never_below_stage_bound(self):
        # The invariant that matters (design §3-2): the fitted tau must
        # dominate the per-stage physical bound for the bound to be sound.
        model = make_model()
        for replica in self.LAYOUT.replicas:
            for idx, stage in enumerate(replica.stages):
                first = idx == 0
                last = idx == len(replica.stages) - 1
                lb = QModel.stage_time_lb_of(
                    stage, first=first, last=last, core=CORE, workload=WORKLOAD
                )
                tau_f, tau_b = model.tau_of(stage, first=first, last=last)
                assert tau_f >= lb - 1e-9, (stage, tau_f, lb)
                assert tau_b >= lb - 1e-9, (stage, tau_b, lb)

    def test_partial_layout_subset_max(self):
        # max over a subset of stages <= max over all stages: the DP deadline
        # pruning premise (outlet 1's decomposability).
        stages = [s for r in self.LAYOUT.replicas for s in r.stages]
        full = max(
            QModel.stage_time_lb_of(s, first=False, last=False, core=CORE, workload=WORKLOAD) for s in stages
        )
        partial = max(
            QModel.stage_time_lb_of(s, first=False, last=False, core=CORE, workload=WORKLOAD)
            for s in stages[:-1]
        )
        assert partial <= full

    def test_calibrated_outlet(self):
        model = make_model(delta_t_s=0.5)
        t_hat = model.t_hat(self.LAYOUT)
        t_phys = model.t_phys_lb(self.LAYOUT)
        t_cal = model.t_calibrated(self.LAYOUT)
        assert t_cal == pytest.approx(max(t_phys, t_hat - 0.5))

    def test_q_ub_from_lower_bound(self):
        model = make_model()
        t_lb = model.t_calibrated(self.LAYOUT)
        assert model.q_ub(self.LAYOUT) == pytest.approx(32 / t_lb)

    def test_t_hat_prefers_fatter_tp(self):
        # A tp1 full-depth replica is slow; two tp4 replicas must score better.
        good = layout_from_spec(
            [(0, 16, [(0, 36, 4, [0, 1, 2, 3])]), (1, 16, [(0, 36, 4, [4, 5, 6, 7])])]
        )
        bad = layout_from_spec(
            [
                (0, 11, [(0, 36, 1, [0])]),
                (1, 11, [(0, 36, 2, [1, 2])]),
                (2, 10, [(0, 18, 1, [3]), (18, 36, 1, [4])]),
            ]
        )
        model = make_model()
        assert model.t_hat(bad) >= model.t_hat(good)


def test_tp_specific_endpoint_and_per_boundary_links():
    tau = StageTau({1: 1, 2: 2}, {1: 0, 2: 0}, {1: 5, 2: 7}, {1: 11, 2: 13})
    assert tau.for_stage(1, 2, first=True, last=True) == 2 + 7 + 13
    model = make_model(link_latency_us=10., inter_node_link_latency_us=1010.)
    # Identical two-stage, one-microbatch topology except for one boundary.
    def compute(rank):
        return model.t_compute(layout_from_spec([(0, 1, [(0, 2, 1, [0]), (2, 4, 1, [rank])])]))
    assert compute(8) - compute(1) == pytest.approx(0.002)


def test_replicated_boundary_uses_payload_and_receiving_width_in_both_directions():
    # All bandwidths are bytes/microsecond after the unit conversion.
    transport = BoundaryTransport(8e6, 4e6, {2: 53}, 80)
    # TP1 -> TP2 uses the exact warmed broadcast; TP2 -> TP1 has none.
    assert transport.one_way_us(80, 1, 2, False, 5, 3, False) == 78
    assert transport.one_way_us(80, 2, 1, False, 5, 3, False) == 25
    assert transport.one_way_us(80, 1, 4, True, 3, 3, False) == 39
    assert transport.one_way_us(80, 2, 4, False, 5, 3, True) == 15
    shape = ModelShape(1, 1, 1, 1, hidden_size=40)
    model = make_model(workload=WorkloadSpec(1, 1, shape), boundary_transport=transport,
                       link_latency_us=3, inter_node_link_latency_us=5)
    layout = layout_from_spec([(0, 1, [(0, 2, 1, [0]), (2, 4, 2, [8, 9])])])
    without = make_model(link_latency_us=0)
    assert model.t_compute(layout) - without.t_compute(layout) == pytest.approx((78 + 25) * 1e-6)


def test_gradient_tail_overlaps_slower_replica_and_homogeneous_cost_is_separate():
    mixed = layout_from_spec([(0, 12, [(0, 4, 1, [0])]), (1, 20, [(0, 4, 2, [1, 2])])])
    # Two-replica ring, FP32 gradients, the TP1 endpoint holds the largest shard.
    bandwidth = stage_min_flops(4, first=True, last=True, workload=WORKLOAD) / (2 * 4096) * 4 / 0.2
    end = gradient_finish(mixed, [(3.0,), (2.2,)], SHAPE, bandwidth)
    assert end[0][0] == end[1][0] == pytest.approx(3.2)
    # The faster rank waited 1 s, but only 0.2 s extends the step.
    model = make_model(grad_bytes_per_s=bandwidth)
    assert model.t_hat(mixed) - model.t_compute(mixed) == pytest.approx(0.2)
    uniform = layout_from_spec([(0, 16, [(0, 4, 1, [0])]), (1, 16, [(0, 4, 1, [1])])])
    assert model.t_hat(uniform) == model.t_compute(uniform)


def test_timer_barrier_propagates_last_backward_sync_only_after_local_slack():
    layout = layout_from_spec([
        (0, 3, [(0, 2, 1, [0]), (2, 4, 1, [1])]),
        (1, 3, [(0, 2, 1, [2]), (2, 4, 2, [3, 4])]),
    ])
    bandwidth = (2 * SHAPE.decoder_params_per_layer + SHAPE.output_params + SHAPE.final_norm_params) * 4 / 0.2
    ready = [(3.0, 2.8), (3.4, 2.8)]
    async_end = gradient_finish(layout, ready, SHAPE, bandwidth)
    assert async_end[0][0] == pytest.approx(3.0)
    timed = gradient_finish(layout, ready, SHAPE, bandwidth, [(0.2,), (0.2,)])
    assert timed[0][0] == pytest.approx(3.2)
    assert timed[1][0] == pytest.approx(3.4)


def test_equal_tp_different_pp_and_layer_cuts_pay_only_baseline_dp():
    # 32B PP4 vs PP3 at A-11 event 1. The same TP shard owns each layer.
    def stages(offset, cuts):
        return [(lo, hi, 8, list(range(offset + i * 8, offset + (i + 1) * 8)))
                for i, (lo, hi) in enumerate(zip(cuts, cuts[1:]))]

    layout = layout_from_spec([
        (0, 17, stages(0, [0, 16, 32, 48, 64])),
        (1, 9, stages(40, [0, 16, 37, 64])),
    ])
    model = make_model(gbs=26, grad_bytes_per_s=25.6e9, rho_sync=.5, c_sync_s=.2)
    ready = [(1., 1., 1., 1.), (.9, .9, .9)]
    assert gradient_finish(layout, ready, SHAPE, model.grad_bytes_per_s) == [list(row) for row in ready]
    parts = model.step_components(layout)
    assert parts["cross_layout_sync_s"] == 0
    assert parts["baseline_sync_s"] == pytest.approx(.1)
    assert model.t_hat(layout) == pytest.approx(model.t_compute(layout) + .1)


def test_mixed_tp_charges_only_intervals_with_different_shard_widths():
    layout = layout_from_spec([
        (0, 16, [(0, 3, 2, [0, 1]), (3, 6, 2, [2, 3])]),
        (1, 16, [(0, 2, 2, [4, 5]), (2, 4, 1, [6]), (4, 6, 2, [7, 8])]),
    ])
    # Only [3,4) and [2,3) need TP1/TP2 exchange. Each costs 0.1 s,
    # serialized on the shared TP1 owner. Neither endpoint is charged.
    bandwidth = 4 * SHAPE.decoder_params_per_layer / .1
    end = gradient_finish(layout, [(1., 1.), (1., 1., 1.)], SHAPE, bandwidth)
    assert end[0] == pytest.approx([1.2, 1.1])
    assert end[1] == pytest.approx([1., 1.2, 1.])
