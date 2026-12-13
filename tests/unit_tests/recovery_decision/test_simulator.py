"""Scheduling simulator tests (design doc §3-1 / §12).

Golden timelines hand-derived from the non-interleaved 1F1B contract this
fork's schedules.py implements (warmup = P - s - 1 clamped to b; steady
state pairs one forward with one backward; cooldown drains the warmup
backwards). The simulator is the *definition* of T_step, so these timelines
pin its semantics op by op.
"""

import pytest
from megatron.core.recovery_decision.simulator import (ReplicaSimSpec,
                                                       simulate_replica)


def spec(per_forward, per_backward, *, num_stages, num_microbatches, link=0.0):
    return ReplicaSimSpec(
        per_stage_forward=tuple(per_forward for _ in range(num_stages)),
        per_stage_backward=tuple(per_backward for _ in range(num_stages)),
        num_microbatches=num_microbatches,
        link_latency=link,
    )


class TestGoldenTimelines:
    def test_uniform_pipeline_classic_formula(self):
        # T = (b + P - 1) * (tau_f + tau_b) for uniform stages, zero latency.
        for num_stages, num_microbatches in ((2, 2), (3, 4), (4, 3), (2, 5)):
            result = simulate_replica(
                spec(1.0, 1.0, num_stages=num_stages, num_microbatches=num_microbatches)
            )
            expected = (num_microbatches + num_stages - 1) * 2.0
            assert result.makespan == pytest.approx(expected), (
                num_stages,
                num_microbatches,
                result.makespan,
            )

    def test_hand_derived_two_stage_timeline(self):
        # P=2, b=2, tau_f = tau_b = 1, link = 0. Stage 0 ops (start, end):
        #   f0 [0,1], f1 [1,2], b0 [3,4], b1 [5,6]  -> makespan 6
        # Stage 1 ops: f0 [1,2], b0 [2,3], f1 [3,4], b1 [4,5]
        result = simulate_replica(spec(1.0, 1.0, num_stages=2, num_microbatches=2))
        ops0 = {(op.kind, op.microbatch): (op.start, op.end) for op in result.ops[0]}
        ops1 = {(op.kind, op.microbatch): (op.start, op.end) for op in result.ops[1]}
        assert ops0[("fwd", 0)] == (0.0, 1.0)
        assert ops0[("fwd", 1)] == (1.0, 2.0)
        assert ops0[("bwd", 0)] == (3.0, 4.0)
        assert ops0[("bwd", 1)] == (5.0, 6.0)
        assert ops1[("fwd", 0)] == (1.0, 2.0)
        assert ops1[("bwd", 0)] == (2.0, 3.0)
        assert ops1[("fwd", 1)] == (3.0, 4.0)
        assert ops1[("bwd", 1)] == (4.0, 5.0)
        assert result.makespan == pytest.approx(6.0)

    def test_link_latency_shifts_downstream_forward(self):
        # Same world with link = 0.5: stage 1 f0 starts at 1.5.
        result = simulate_replica(
            spec(1.0, 1.0, num_stages=2, num_microbatches=2, link=0.5)
        )
        ops1 = {(op.kind, op.microbatch): (op.start, op.end) for op in result.ops[1]}
        assert ops1[("fwd", 0)][0] == pytest.approx(1.5)
        assert result.makespan > 6.0

    def test_slow_middle_stage_bottleneck(self):
        # P=3, b large, bottleneck (10 per microbatch) in the MIDDLE stage.
        # Hand-derived: makespan(b) = 2 + 10*b (b=3 -> 32; each extra
        # microbatch adds exactly one bottleneck period).
        result = simulate_replica(
            ReplicaSimSpec(
                per_stage_forward=(1.0, 5.0, 1.0),
                per_stage_backward=(1.0, 5.0, 1.0),
                num_microbatches=16,
                link_latency=0.0,
            )
        )
        assert result.makespan == pytest.approx(2 + 10 * 16)

    def test_warmup_clamped_when_fewer_microbatches(self):
        # b=1: pure fill-and-drain through all 4 stages: 4 forwards + 4
        # backwards = 4*2 + 4*3.
        result = simulate_replica(spec(2.0, 3.0, num_stages=4, num_microbatches=1))
        assert result.makespan == pytest.approx(4 * 2.0 + 4 * 3.0)

    def test_ops_are_sequential_per_stage(self):
        result = simulate_replica(
            spec(1.0, 2.0, num_stages=3, num_microbatches=4)
        )
        for stage_ops in result.ops:
            ordered = sorted(stage_ops, key=lambda op: op.start)
            for earlier, later in zip(ordered, ordered[1:]):
                assert earlier.end <= later.start + 1e-9

    def test_forward_dependencies_respected(self):
        result = simulate_replica(
            spec(1.0, 1.0, num_stages=3, num_microbatches=5, link=0.2)
        )
        for stage_idx in (1, 2):
            for microbatch in range(5):
                upstream_end = next(
                    op.end
                    for op in result.ops[stage_idx - 1]
                    if op.kind == "fwd" and op.microbatch == microbatch
                )
                own_start = next(
                    op.start
                    for op in result.ops[stage_idx]
                    if op.kind == "fwd" and op.microbatch == microbatch
                )
                assert own_start >= upstream_end + 0.2 - 1e-9

    def test_backward_dependencies_respected(self):
        result = simulate_replica(
            spec(1.0, 1.0, num_stages=3, num_microbatches=5, link=0.2)
        )
        for stage_idx in (0, 1):
            for microbatch in range(5):
                downstream_end = next(
                    op.end
                    for op in result.ops[stage_idx + 1]
                    if op.kind == "bwd" and op.microbatch == microbatch
                )
                own_start = next(
                    op.start
                    for op in result.ops[stage_idx]
                    if op.kind == "bwd" and op.microbatch == microbatch
                )
                assert own_start >= downstream_end + 0.2 - 1e-9

    def test_blocking_duplex_waits_for_both_endpoints(self):
        # f1 on stage 0 ends at 2.5 but b0 on stage 1 ends at 3.5.
        # Both receivers resume at 4.0 after the paired half-second transfer.
        result = simulate_replica(spec(1.0, 1.0, num_stages=2, num_microbatches=2, link=0.5))
        assert result.ops[1][2].start == pytest.approx(4.0)
        assert result.ops[0][2].start == pytest.approx(4.0)
        assert result.makespan == pytest.approx(7.5)

    def test_warmup_sender_does_not_wait_for_local_fanout(self):
        result = simulate_replica(ReplicaSimSpec((1., 1.), (1., 1.), 2, (0.75,), (0.5,), (0.2,)))
        assert result.ops[0][1].start == pytest.approx(1.2)
        assert result.ops[1][0].start == pytest.approx(1.75)
        assert result.ops[1][2].start == pytest.approx(4.5)
        assert result.ops[0][2].start == pytest.approx(4.25)
