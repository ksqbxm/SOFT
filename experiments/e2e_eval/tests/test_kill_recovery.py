"""Exercise the interrupted prefix with CPU tensors and a simulated RCCL registry."""
import random
import sys
from contextlib import contextmanager, nullcontext
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from experiments.e2e_eval import kill_recovery as kr
from experiments.e2e_eval.chain_observer import ChainObserver


@pytest.fixture
def prefix(monkeypatch):
    calls = []
    old = Mock()
    old.shutdown.side_effect = lambda: calls.append("shutdown")
    registry = NS(pg_names={old: 1})
    monkeypatch.setattr(torch.distributed.distributed_c10d, "_world", registry)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(torch.cuda, "set_device", lambda i: calls.append(("device", i)))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr(kr, "Path", lambda _: NS(read_text=lambda: "12 (python) " + "1 " * 20))
    nu = NS(_retire_process_groups=lambda groups, abort_only: calls.append(("abort", groups[0], abort_only)),
            _detach_all_process_groups_from_registry=lambda: [old],
            _NONUNIFORM_PARALLEL_PROCESS_GROUP_CACHE={"old": old})
    core = ModuleType("megatron.core")
    core.nonuniform_parallel = nu
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    tracker = NS(_get_all_rng_states=lambda: (torch.get_rng_state(),), _set_all_rng_states=torch.set_rng_state)
    monkeypatch.setitem(sys.modules, "megatron.core.tensor_parallel.random", tracker)
    control = Mock()
    control.seal.return_value = "hit"
    control.sample_peer_work.side_effect = lambda: calls.append("probe")
    monkeypatch.setitem(sys.modules, "kill_supervisor", control)
    monkeypatch.setitem(sys.modules, "kill_windows", NS(watch=lambda *a: nullcontext()))
    killer = kr.KillRecovery(dict(events=[dict(index=1, step=21, domain="dp", target=1)]), 0)
    param = torch.nn.Parameter(torch.ones(1))
    bucket = NS(grad_reduce_handle=None, param_gather_handle=None)

    @contextmanager
    def discarded(step):
        assert step == 20
        yield
        assert bucket.grad_reduce_handle is None and param.grad is None
        calls.append("discarded")

    chunk = NS(ddp_config=NS(overlap_grad_reduce=False), parameters=lambda: [param], recovery_prefix=discarded,
               zero_grad_buffer=lambda: calls.append("reset"), bucket_groups=[bucket], expert_parallel_bucket_groups=[])
    optimizer = NS(zero_grad=Mock(), step=Mock(), state={param: dict(exp_avg=torch.zeros(1))}, param_groups=[])
    args = NS(consumed_train_samples=5120, global_batch_size=256, overlap_grad_reduce=False, seq_length=2048, decoder_seq_length=None)
    cfg = NS(no_sync_func=None, grad_sync_func=None, finalize_model_grads_func=Mock())
    class State:
        pass
    State.NOT_RUNNING_YET = State()
    machine = NS(state=State.NOT_RUNNING_YET, get_mode=lambda: 1, set_mode=Mock(), large_value_counts={}, max_values={})
    runtime = NS(_defer_grad_sync_until_finalize=False, complete_grad_sync_epoch=Mock(),
                 assert_grad_sync_idle=Mock(), advance_membership_epoch=Mock())
    obs = ChainObserver.__new__(ChainObserver)
    obs.space = dict(get_active_nonuniform_parallel_runtime=lambda: runtime, get_rerun_state_machine=lambda: machine,
                     RerunMode=NS(DISABLED=0), get_num_microbatches=lambda: 128)
    obs.table, obs.events, obs.number = {}, [dict(active_victims=[1], offset=.2)], 0
    obs.rec, obs.next_iteration, obs.reference = Mock(), 20, 15.
    obs.done, obs.killer, obs.durations = False, killer, []
    def run(fn):
        return obs.before_iteration(20, "recover", [chunk], optimizer, cfg, None, None, fn, None, None, args)
    return NS(**locals())


@pytest.mark.parametrize("verdict", ["hit", "uncertain"])
def test_interrupt_before_update(prefix, verdict):
    p = prefix
    p.control.seal.return_value = verdict
    rng, py_rng = torch.get_rng_state(), random.getstate()
    original = torch.distributed.all_reduce

    def interrupted(**kwargs):
        assert kwargs["num_microbatches"] == 128
        p.cfg.finalize_model_grads_func()
        p.param.grad = torch.rand(1)
        random.random()
        p.bucket.grad_reduce_handle = object()
        p.killer._abort(1, kr.time.perf_counter())
        torch.distributed.all_reduce(p.param)

    assert p.run(interrupted) == "recover"
    assert torch.distributed.all_reduce is original
    assert torch.equal(rng, torch.get_rng_state()) and random.getstate() == py_rng
    assert p.calls == [("device", 2), "probe", ("abort", p.old, True), "shutdown",
                       "sync", "reset", "sync", "discarded"]
    p.optimizer.step.assert_not_called()
    assert p.obs.rec.emit.call_args.kwargs["kill_drain"]["state_verified"]
    assert p.killer.verdict == verdict


def test_collective_returning_after_abort_never_feeds_loss(prefix, monkeypatch):
    def aborted_reduce(tensor):
        prefix.killer._abort(1, kr.time.perf_counter())
        tensor.fill_(-torch.inf)

    monkeypatch.setattr(torch.distributed, "all_reduce", aborted_reduce)

    def schedule(**kwargs):
        torch.distributed.all_reduce(torch.ones(1))
        pytest.fail("consumed the aborted collective's output")

    assert prefix.run(schedule) == "recover"
    assert torch.distributed.all_reduce is aborted_reduce
    assert prefix.killer.drain["state_verified"]


_INF_LOSS = ("Rank 13, node a12r1n14, device 5, iteration 21: "
             "Unexpected result -inf (message='found Inf in local forward loss calculation')")


@pytest.mark.parametrize("error", [
    RuntimeError(_INF_LOSS),
    RuntimeError("Unexpected result nan (message='found NaN in local forward loss calculation')"),
    RuntimeError("Unexpected result inf (message='found Inf in local grad norm for bucket #0 "
                 "in backward pass before data-parallel communication collective')"),
    torch.distributed.DistBackendError("communicator was aborted"),
    torch.distributed.DistNetworkError("connection closed by peer"),
    ConnectionResetError("connection reset by peer"),
    RuntimeError("connection closed by peer"),
])
def test_secondary_failure_discards_interrupted_step(prefix, error):
    def schedule(**kwargs):
        prefix.param.grad = torch.ones(1)
        prefix.bucket.grad_reduce_handle = object()
        prefix.killer._abort(1, kr.time.perf_counter())
        raise error

    assert prefix.run(schedule) == "recover"
    prefix.control.seal.assert_called_once_with(1)
    prefix.optimizer.step.assert_not_called()
    drain = prefix.obs.rec.emit.call_args.kwargs["kill_drain"]
    assert drain["interruption"] == repr(error)
    assert drain["state_verified"] and prefix.calls[-1] == "discarded"


def test_nonfinite_loss_before_notification_is_fatal(prefix):
    with pytest.raises(RuntimeError, match="Unexpected result -inf"):
        prefix.run(Mock(side_effect=RuntimeError(_INF_LOSS)))
    prefix.control.seal.assert_not_called()
    prefix.obs.rec.emit.assert_not_called()


def test_notification_without_completed_abort_cannot_recover(prefix):
    def schedule(**kwargs):
        prefix.killer.drain["notified_s"] = kr.time.perf_counter()
        raise RuntimeError(_INF_LOSS)

    with pytest.raises(RuntimeError, match="incomplete abort evidence"):
        prefix.run(schedule)
    prefix.control.seal.assert_called_once_with(1)
    prefix.old.shutdown.assert_not_called()
    prefix.obs.rec.emit.assert_not_called()


def test_miss_does_not_trigger_safe_point_fault(prefix):
    prefix.control.seal.return_value = "miss"
    assert prefix.run(lambda **kw: None) is None
    assert prefix.obs.done
    prefix.control.done.assert_called_once()
    prefix.old.shutdown.assert_not_called()


@pytest.mark.parametrize("invalid", ["parameter", "moment", "cursor", "oom", "backend_oom", "other", "no_abort"])
def test_never_advance_on_incomplete_rollback(prefix, invalid):
    def schedule(**kwargs):
        if invalid != "no_abort":
            prefix.killer._abort(1, kr.time.perf_counter())
        if invalid == "parameter":
            prefix.param.detach().add_(1)
        elif invalid == "moment":
            prefix.optimizer.state[prefix.param]["exp_avg"].add_(1)
        elif invalid == "cursor":
            prefix.args.consumed_train_samples += 256
        elif invalid == "oom":
            raise torch.OutOfMemoryError("RCCL out of memory")
        elif invalid == "backend_oom":
            raise RuntimeError("RCCL HIP out of memory")
        elif invalid == "other":
            raise RuntimeError("broken training code")

    with pytest.raises(RuntimeError):
        prefix.run(schedule)
    prefix.obs.rec.emit.assert_not_called()
