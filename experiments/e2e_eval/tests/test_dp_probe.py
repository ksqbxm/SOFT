"""Exercise t0 gradient and placement evidence without a device or a process group."""
import sys
from types import SimpleNamespace as NS

import pytest


def test_dp_probe_observes_stream_without_extra_wait(monkeypatch):
    import entrypoint
    import torch

    class Runtime:
        def _finish_ready_sync_plans(self):
            pass

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self):
            self.t = next(stream)

        def query(self):
            return True

        def elapsed_time(self, end):
            return end.t - self.t

    stream = iter((50., 12050., 12350.))
    cfg = NS(global_batch_size=1024, micro_batch_size=1, train_iters=20, consumed_train_samples=0,
             overlap_grad_reduce=False, timing_log_level=0, padded_vocab_size=152576,
             nonuniform_parallel_rank=NS(replica_id=0, stage_id=0, tp_rank=1))
    runtime = Runtime()
    config = NS(finalize_model_grads_func=lambda: runtime._finish_ready_sync_plans())
    original = config.finalize_model_grads_func
    monkeypatch.setitem(sys.modules, "megatron.training", NS(get_args=lambda: cfg))
    monkeypatch.setitem(sys.modules, "megatron.core.nonuniform_parallel", NS(NonuniformParallelRuntime=Runtime))
    resets = []
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: resets.append(True))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 123)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 234)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: pytest.fail("unexpected device wait"))
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(entrypoint, "observe_forward", lambda fn, samples: fn)
    parameter = torch.nn.Parameter(torch.empty(5, dtype=torch.bfloat16))
    parameter.main_grad = torch.empty(5, dtype=torch.float32)
    chunk = NS(parameters=lambda: [parameter])

    def train_step(forward_step_func, iteration, model, config):
        config.finalize_model_grads_func()
        return {}, False

    space = dict(train_step=train_step, training_log=lambda iteration: None)
    for name in ("_maybe_setup_nonuniform_parallel_prototype_fault_injection",
                 "reconfigure_nonuniform_parallel_process_groups", "get_or_create_nonuniform_parallel_group",
                 "launch_async_segments", "_run_nonuniform_parallel_prototype_elastic_recovery"):
        space[name] = lambda: None
    spec = dict(method="soft", mode="t0-14b", gbs=1024, faults=[], overlap_grad_reduce=False,
                contract=dict(recompute=None, padded_vocab_size=152576, rank_mapping=[[0, 0, 0], [0, 0, 1]]))
    commits = []
    recorder = NS(rank=1, emit=lambda event, **kw: commits.append(kw) if event == "commit" else None)
    entrypoint.install_hooks(dict(train=NS(__globals__=space)), spec,
                             dict(physical_ranks=[0, 1], next_event=0), recorder)
    space["train_step"](None, 0, [chunk, chunk], config)
    cfg.consumed_train_samples += 1024
    space["training_log"](1)
    assert config.finalize_model_grads_func is original
    assert commits[0]["rank_location"] == [0, 0, 1] and commits[0]["padded_vocab_size"] == 152576
    assert commits[0]["dp_sync"] == dict(ready_s=12., done_s=12.3, grad_bytes=20)
    assert len(resets) == 2 and commits[0]["peak_reserved_bytes"] == 234
    cfg.padded_vocab_size = 152064
    with pytest.raises(ValueError, match="152576"):
        space["train_step"](None, 1, [chunk], config)
