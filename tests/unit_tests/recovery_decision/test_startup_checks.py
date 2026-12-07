"""Startup fail-fast checks for the elastic recovery experiment (pure CPU).

Each check refuses one launch configuration that would otherwise fail
mid-run (or hang); every test builds one violating input and expects a raise.
"""

import math

import pytest
from megatron.core.nonuniform_parallel_recovery_policy import (
    NonuniformParallelPrototypeFaultEvent, validate_fault_schedule,
    validate_first_fault_fits_hbm, validate_launch_backend,
    validate_vocab_padding)
from megatron.core.recovery_decision.model_shape import (
    QWEN3_8B_SHAPE, replica_stage_memory_estimator)
from recovery_decision_test_utils import layout_from_spec

RECOVERY_HBM_BUDGET = 64 * 2**30 * 0.7


def _faults(*events):
    return tuple(
        NonuniformParallelPrototypeFaultEvent(iteration=it, kill_ranks=tuple(kill))
        for it, kill in events
    )


def _schedule(faults, *, skip=(), eval_iters=0, eval_interval=None):
    validate_fault_schedule(
        faults, iterations_to_skip=skip, eval_iters=eval_iters, eval_interval=eval_interval
    )


@pytest.fixture
def no_torchrun(monkeypatch):
    monkeypatch.delenv("TORCHELASTIC_RUN_ID", raising=False)


@pytest.fixture
def torchrun(monkeypatch):
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "job")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")


class TestKillSet:
    def test_rank0_is_refused(self, no_torchrun):
        with pytest.raises(ValueError, match="rank 0"):
            _schedule(_faults((5, [0, 9])))

    def test_node0_is_refused_under_torchrun(self, torchrun):
        with pytest.raises(ValueError, match="node0"):
            _schedule(_faults((5, [5])))

    def test_other_nodes_pass_under_torchrun(self, torchrun):
        _schedule(_faults((5, [9]), (8, [10, 11])))

    def test_node0_non_zero_rank_passes_without_torchrun(self, no_torchrun):
        _schedule(_faults((5, [5])))


class TestFaultIteration:
    def test_iteration_zero_is_refused(self, no_torchrun):
        with pytest.raises(ValueError, match=">= 1"):
            _schedule(_faults((0, [9])))

    @pytest.mark.parametrize("skipped", [5, 6])  # the last step and the recovery step
    def test_skipped_neighbour_steps_are_refused(self, no_torchrun, skipped):
        with pytest.raises(ValueError, match="iterations_to_skip"):
            _schedule(_faults((5, [9])), skip=[skipped])

    def test_unrelated_skips_pass(self, no_torchrun):
        _schedule(_faults((5, [9])), skip=[4, 7])


class TestEval:
    def test_eval_with_faults_is_refused(self, no_torchrun):
        with pytest.raises(ValueError, match="eval"):
            _schedule(_faults((5, [9])), eval_iters=10, eval_interval=100)

    @pytest.mark.parametrize("eval_iters,eval_interval", [(0, 100), (10, None)])
    def test_eval_disabled_passes(self, no_torchrun, eval_iters, eval_interval):
        _schedule(_faults((5, [9])), eval_iters=eval_iters, eval_interval=eval_interval)


class TestLaunchBackend:
    def test_torchrun_without_launch_backend_is_refused(self, torchrun, monkeypatch):
        monkeypatch.delenv("LAUNCH_BACKEND", raising=False)
        with pytest.raises(RuntimeError, match="LAUNCH_BACKEND"):
            validate_launch_backend()

    def test_torchrun_with_launch_backend_passes(self, torchrun, monkeypatch):
        monkeypatch.setenv("LAUNCH_BACKEND", "torchrun")
        validate_launch_backend()

    def test_non_torchrun_launch_passes(self, no_torchrun, monkeypatch):
        monkeypatch.delenv("LAUNCH_BACKEND", raising=False)
        validate_launch_backend()


def _local_tp_padding(orig_vocab_size):
    # hcu tokenizer wrapper's formula: 128 x the rank's local TP
    return lambda tp: math.ceil(orig_vocab_size / (128 * tp)) * 128 * tp


class TestVocabPadding:
    def test_mixed_boundary_tp_that_pads_differently_is_refused(self):
        layout = layout_from_spec([
            (0, 1, [(0, 4, 8, list(range(8)))]),
            (1, 1, [(0, 2, 2, [8, 9]), (2, 4, 2, [10, 11])]),
        ])
        # 151936 pads to 152064 at TP2 but 152576 at TP8
        with pytest.raises(ValueError, match="padded vocab"):
            validate_vocab_padding(layout, _local_tp_padding(151936))

    def test_boundary_tps_that_pad_alike_pass(self):
        layout = layout_from_spec([
            (0, 1, [(0, 4, 4, [0, 1, 2, 3])]),
            (1, 1, [(0, 2, 2, [4, 5]), (2, 4, 2, [6, 7])]),
        ])
        validate_vocab_padding(layout, _local_tp_padding(151936))


def _grid(tp, pp, replicas=2, num_layers=36):
    per = num_layers // pp
    return layout_from_spec([
        (r, 1, [
            (s * per, (s + 1) * per, tp,
             list(range(r * tp * pp + s * tp, r * tp * pp + (s + 1) * tp)))
            for s in range(pp)
        ])
        for r in range(replicas)
    ])


class TestFirstFaultFitsHbm:
    def _check(self, layout, kill):
        validate_first_fault_fits_hbm(
            layout, _faults((5, kill)),
            stage_memory_bytes=replica_stage_memory_estimator(QWEN3_8B_SHAPE, 36), hbm_bytes_per_gpu=RECOVERY_HBM_BUDGET,
        )

    def test_tp2pp2_single_card_loss_is_refused(self):
        # 3 survivors must hold ~147 GB of replica state: > 48 GB each.
        with pytest.raises(ValueError, match="HBM"):
            self._check(_grid(2, 2), [1])

    def test_whole_replica_loss_passes(self):
        self._check(_grid(2, 2), [0, 1, 2, 3])

    def test_tp4pp4_single_card_loss_passes(self):
        self._check(_grid(4, 4), [1])
