"""8b B7 first ordinary step peaks (iteration 5 in the rank 13 fault run)."""

import pytest
from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout
from megatron.core.recovery_decision.constraints import (
    HBM_EXCEEDED, RecoveryConstraintChecker)
from megatron.core.recovery_decision.layout_gen import layout_from_spec
from megatron.core.recovery_decision.model_shape import (
    QWEN3_8B_SHAPE, replica_stage_memory_estimator)
from megatron.core.recovery_decision.templates import _cost_split
from recovery_decision_test_utils import QWEN3_8B_DIMS

from experiments.e2e_eval.config import MODELS, layout

# peak_allocated bytes in recovery_memory_rank, by original rank. Rank 13 failed.
PEAKS = (
    56083362816, 56083362816, 46076817920, 46076817920, 39344074752, 39344074752,
    35903843840, 35903843840, 32463612928, 32463612928, 29023382016, 29023382016,
    25444185600, None, 25444185600, 29911311872,
    29819757056, 29819757056, 28322406912, 28322406912, 22306734080, 22306734080,
    21249769472, 21249769472, 18426019328, 18426019328, 17369054720, 17369054720,
    15616618496, 15139316736, 12051493888, 12051493888,
)


def b7(microbatches=15):
    source = NonuniformParallelLayout.from_dict(layout(MODELS["8b"], 32))
    ranks = [r for r in range(16) if r != 13]
    stages = [(5*i, 5*i + 5, 2, ranks[2*i:2*i+2]) for i in range(7)]
    stages.append((35, 36, 1, [15]))
    healthy = [(s.layer_start, s.layer_end, s.tp_size, s.tp_ranks) for s in source.replicas[1].stages]
    target = layout_from_spec([(0, microbatches, stages), (1, 32 - microbatches, healthy)])
    estimator = replica_stage_memory_estimator(QWEN3_8B_SHAPE, 36, source=source)
    return source, target, estimator


def test_b7_replay_every_survivor_and_reject_over_budget():
    source, target, estimator = b7()
    predicted = {rank: estimator.for_replica_stage(stage, replica)
                 for replica in target.replicas for stage in replica.stages for rank in stage.tp_ranks}
    assert set(predicted) == set(range(32)) - {13}
    for rank, value in predicted.items():
        assert value == pytest.approx(PEAKS[rank], rel=0.15), rank
    checker = RecoveryConstraintChecker(
        source=source, failed_ranks=frozenset({13}), model_dims=QWEN3_8B_DIMS,
        global_batch_size=32, micro_batch_size=1, stage_memory_bytes=estimator,
        hbm_bytes_per_gpu=36 * 2**30,
    )
    assert checker.hbm_bytes_per_gpu == pytest.approx(30.6 * 2**30)
    assert HBM_EXCEEDED in checker.check(target).violation_codes


def test_inflight_bound_and_memory_constrained_split():
    _, target, estimator = b7()
    full = target.replicas[0]
    _, short_target, _ = b7(2)
    short = short_target.replicas[0]
    for stage in full.stages:
        # TP2 stages save 656 MiB per layer and additional microbatch.
        diff = estimator.for_replica_stage(stage, full) - estimator.for_replica_stage(stage, short)
        assert diff == max(0, 8 - stage.local_stage_id - 2) * stage.num_layers * 656 * 2**20
    groups = [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 14)]
    caps = estimator.layer_caps(groups, 30.6 * 2**30)
    assert caps == (6, 11, 13, 6)

    def cost(layers, tp, first, last):
        return layers / tp

    assert _cost_split(groups, 36, cost, caps)[1] == list(caps)
    assert _cost_split(groups, 36, cost, (5, 11, 13, 6)) is None
