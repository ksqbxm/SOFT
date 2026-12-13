"""Observe existing SOFT gradient waits without an extra device or rank fence."""
import os
import time
from contextlib import contextmanager


class DonorObserver:
    """Collect same-stream wait intervals and defer all reads and I/O to teardown."""

    def __init__(self):
        self.steps = []

    @contextmanager
    def observe(self, iteration):
        import torch
        from megatron.core.nonuniform_parallel import (
            NonuniformParallelRuntime, _NonuniformParallelBucketWorkHandle)

        spans = []
        joined = set()
        streams = set()
        bucket = _NonuniformParallelBucketWorkHandle
        runtime = NonuniformParallelRuntime
        wait = bucket.wait
        finish = runtime._finish_ready_sync_plans

        def timed(fn, obj, is_finish):
            stream = torch.cuda.current_stream()
            streams.add(stream.cuda_stream)
            before = torch.cuda.Event(enable_timing=True)
            after = torch.cuda.Event(enable_timing=True)
            before.record(stream)
            start = time.perf_counter_ns()
            result = fn(obj)
            end = time.perf_counter_ns()
            after.record(stream)
            # The finalizer can enqueue additional windows, then rejoins every
            # post event, possibly twice. Do not charge previously joined work.
            if is_finish:
                events = (state.post_done_event for state in obj._plan_dispatch.values())
            else:
                events = obj._post_done_events
            dependencies = {id(event) for event in events if event is not None}
            new = len(dependencies - joined)
            joined.update(dependencies)
            spans.append((is_finish, new, start, end, before, after))
            return result

        def bucket_wait(handle):
            if handle._done or not handle._post_done_events:
                return wait(handle)
            return timed(wait, handle, False)

        def finish_plans(instance):
            return timed(finish, instance, True)

        bucket.wait = bucket_wait
        runtime._finish_ready_sync_plans = finish_plans
        try:
            yield
        finally:
            bucket.wait = wait
            runtime._finish_ready_sync_plans = finish
        # Different streams may overlap; do not add durations across them.
        if spans and len(streams) == 1:
            self.steps.append((iteration, spans))

    def publish_ready(self, recorder):
        for iteration, spans in self.steps:
            if not all(a.query() and b.query() for _, _, _, _, a, b in spans):
                continue
            wait_ms = host_ms = finish_ms = 0.0
            buckets = finishes = finish_new = 0
            for is_finish, new, start, end, before, after in spans:
                elapsed = before.elapsed_time(after)
                if is_finish:
                    finishes += 1
                    finish_ms += elapsed
                    finish_new += new
                elif new:
                    buckets += 1
                if new:
                    wait_ms += elapsed
                    host_ms += (end - start) / 1e6
            if finishes and (buckets or finish_new):
                recorder.emit(
                    "recovery_diagnostic_span", name="donor_grad_sync", iteration=iteration,
                    pid=os.getpid(), start_ns=spans[0][2], end_ns=spans[-1][3],
                    gpu_wait_ms=wait_ms, host_wait_ms=host_ms, bucket_wait_count=buckets,
                    gpu_finish_ms=finish_ms, finish_count=finishes, finish_new_dependencies=finish_new)
