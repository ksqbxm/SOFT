"""CPU tests for opt-in, nonblocking observation of gradient stream waits."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import entrypoint
from donor_observer import DonorObserver


@pytest.fixture
def runtime(monkeypatch):
    stream = SimpleNamespace(cuda_stream=1, ready=False, events=0, now=0)

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing
            stream.events += 1

        def record(self, current):
            assert current is stream
            self.when = current.now

        def query(self):
            return stream.ready

        def elapsed_time(self, end):
            assert self.query() and end.query()
            return end.when - self.when

    class Bucket:
        _done = False

        def __init__(self, *events):
            self._post_done_events = events

        def wait(self):
            if not self._done:
                self._done = True
                stream.now += 7
            return "original"

    class Runtime:
        def _finish_ready_sync_plans(self):
            stream.now += 3
            return "finish"

    cuda = SimpleNamespace(Event=Event, current_stream=lambda: stream, max_memory_allocated=lambda: 42)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setitem(sys.modules, "megatron.core.nonuniform_parallel", SimpleNamespace(
        NonuniformParallelRuntime=Runtime, _NonuniformParallelBucketWorkHandle=Bucket))
    return stream, Bucket, Runtime


@pytest.mark.parametrize("late", [False, True])
def test_same_stream_wait_excludes_repeated_joins(runtime, late):
    stream, Bucket, Runtime = runtime
    observer = DonorObserver()
    rows = []
    recorder = SimpleNamespace(emit=lambda event, **kw: rows.append(dict(event=event, **kw)))
    bucket_event = object()
    bucket = Bucket(bucket_event)
    rt = Runtime()
    rt._plan_dispatch = {0: SimpleNamespace(post_done_event=bucket_event),
                         1: SimpleNamespace(post_done_event=object() if late else bucket_event)}
    with observer.observe(3):
        assert bucket.wait() == bucket.wait() == "original"
        assert rt._finish_ready_sync_plans() == rt._finish_ready_sync_plans() == "finish"
    assert stream.events == 6
    observer.publish_ready(recorder)
    assert not rows
    stream.ready = True
    observer.publish_ready(recorder)
    row, = rows
    assert row["gpu_wait_ms"] == (10 if late else 7)
    assert row["bucket_wait_count"] == 1 and row["finish_count"] == 2
    assert row["gpu_finish_ms"] == 6 and row["finish_new_dependencies"] == int(late)
    assert row["host_wait_ms"] >= 0 and row["start_ns"] <= row["end_ns"]


def test_hooks_restored_on_error(runtime):
    _, Bucket, Runtime = runtime
    old = Bucket.wait, Runtime._finish_ready_sync_plans
    with pytest.raises(RuntimeError, match="training stopped"), DonorObserver().observe(7):
        raise RuntimeError("training stopped")
    assert old == (Bucket.wait, Runtime._finish_ready_sync_plans)


@pytest.mark.parametrize("enabled", [True, False])
def test_donor_observer_steps_and_scope(runtime, monkeypatch, enabled):
    stream, Bucket, Runtime = runtime
    stream.ready = True
    args = SimpleNamespace(consumed_train_samples=0)
    monkeypatch.setitem(sys.modules, "megatron.training", SimpleNamespace(get_args=lambda: args))
    monkeypatch.setattr(entrypoint, "observe_forward", lambda fn, samples: fn)
    group = Runtime()
    space = dict(bucket=Bucket, group=group, state=SimpleNamespace(post_done_event=object()))
    exec("""
def train(): pass
def train_step(forward_step_func, iteration, recovery_step_state):
    bucket(state.post_done_event).wait()
    group._plan_dispatch = {0: state}
    group._finish_ready_sync_plans()
    return (None, False)
def training_log(iteration): pass
def _maybe_setup_nonuniform_parallel_prototype_fault_injection(event): pass
def reconfigure_nonuniform_parallel_process_groups(): pass
def get_or_create_nonuniform_parallel_group(): pass
def launch_async_segments(): pass
def _run_nonuniform_parallel_prototype_elastic_recovery(): pass
""", space)
    rows = []
    recorder = SimpleNamespace(rank=1, emit=lambda event, **kw: rows.append(dict(event=event, **kw)))
    attempt = dict(physical_ranks=[0, 1], next_event=0, attempt=0)
    spec = dict(method="soft", mode="formal", faults=[], donor_report=enabled, gbs=32, contract={"recompute": None})
    donor = entrypoint.install_hooks(space, spec, attempt, recorder)
    for i in range(7):
        space["train_step"](None, i, i == 2)
        space["training_log"](i+1)
    assert not any(r["event"] in ("recovery_diagnostic_span", "recovery_install") for r in rows)
    assert [r["peak_allocated_bytes"] for r in rows if r["event"] == "commit"] == [42] * 7
    if enabled:
        donor.publish_ready(recorder)
        assert [r["iteration"] for r in rows if r.get("name") == "donor_grad_sync"] == [3, 5, 6, 7]
    else:
        assert donor is None and stream.events == 0
