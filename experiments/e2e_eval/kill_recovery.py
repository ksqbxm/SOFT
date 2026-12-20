"""Uncommitted communication probe. Never update parameters in the interrupted schedule."""
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path


class _Interrupted(RuntimeError):
    """The old generation is closing. No further submissions on its groups."""


def _interruption_error(exc, torch, notified):
    message = str(exc).lower()
    if isinstance(exc, torch.OutOfMemoryError) or "out of memory" in message or "outofmemory" in message:
        return False
    # A backend error can race ahead of the listener. seal() must still
    # confirm the kill and a completed abort for this generation.
    dist = torch.distributed
    if isinstance(exc, (dist.DistBackendError, dist.DistNetworkError)):
        return True
    if any(s in message for s in ("nccl", "rccl", "communicator was aborted")):
        return True
    if not notified:
        return False
    if (isinstance(exc, ConnectionError) or "connection reset by peer" in message
            or "connection closed by peer" in message):
        return True
    # Work may have returned before notification. Only accept Megatron's
    # nonfinite loss/gradient checks on this already discarded schedule.
    return "unexpected result" in message and any(
        f"found {value} in local {field}" in message
        for value in ("inf", "nan") for field in ("forward loss calculation", "grad norm for bucket")
    )


@contextmanager
def _stop_submissions(torch, drain):
    # Install below the target/peer observation hooks. A peer which reaches its
    # matching send after notification can testify without issuing more work.
    dist = torch.distributed
    saved = {}

    def check_generation():
        if "notified_s" in drain:
            raise _Interrupted("old communication generation interrupted")

    def guarded(fn):
        def call(*args, **kwargs):
            check_generation()
            result = fn(*args, **kwargs)
            check_generation()  # Never consume outputs returned across an abort.
            return result

        return call

    try:
        for name in ("all_reduce", "all_gather", "all_gather_into_tensor", "reduce_scatter_tensor",
                     "all_to_all_single", "broadcast", "batch_isend_irecv", "barrier"):
            saved[name] = getattr(dist, name)
            setattr(dist, name, guarded(saved[name]))
        yield
    except (RuntimeError, ConnectionError) as exc:
        if not _interruption_error(exc, torch, "notified_s" in drain):
            raise
        raise _Interrupted("old communication generation interrupted") from exc
    finally:
        for name, original in saved.items():
            setattr(dist, name, original)


def _versions(model, optimizer):
    """Track parameters, FP32 master weights and Adam tensors without cloning state."""
    tensors = [p for chunk in model for p in chunk.parameters()]
    for opt in getattr(optimizer, "chained_optimizers", [optimizer]):
        base = getattr(opt, "optimizer", opt)
        for group in base.param_groups:
            tensors.extend(group["params"])
        for state in base.state.values():
            tensors.extend(v for v in state.values() if hasattr(v, "_version"))
    return [(id(t), t._version) for t in tensors]


def _discard(runtime, model, optimizer):
    # Only after all aborts joined and the device drained. Finishing pending
    # plans here would issue fresh collectives to the failed generation.
    runtime._bucket_sync_started = False
    runtime.complete_grad_sync_epoch()
    if runtime._defer_grad_sync_until_finalize:
        runtime.end_deferred_grad_sync()
    runtime.assert_grad_sync_idle()
    for chunk in model:
        for bucket in chunk.bucket_groups + chunk.expert_parallel_bucket_groups:
            if bucket.param_gather_handle is not None:
                raise RuntimeError("unexpected parameter work in interrupted step")
            bucket.grad_reduce_handle = None
        for param in chunk.parameters():
            param.grad = None
        chunk.zero_grad_buffer()
    optimizer.zero_grad()


class KillRecovery:
    def __init__(self, plan, rank):
        import kill_supervisor

        self.events = plan["events"]
        self.rank = rank
        self.control = kill_supervisor
        self.control.start(self._abort)

    def _abort(self, index, notified):
        # Dedicated listener, never waiting for the possibly blocked training
        # thread. Keep every PG registered until no caller can touch it.
        import torch

        if index != self.event["index"]:
            raise RuntimeError("notification from wrong generation")
        self.drain["notified_s"] = notified
        torch.cuda.set_device(self.device)
        self.control.sample_peer_work()
        self.drain["abort_start_s"] = time.perf_counter()
        self.nu._retire_process_groups(self.registered, abort_only=True)
        self.drain["abort_end_s"] = time.perf_counter()

    @contextmanager
    def observe(self, index, iteration, runtime, optimizer, model, args, n):
        import kill_windows
        import numpy as np
        import torch
        from megatron.core import nonuniform_parallel as nu

        self.nu = nu
        self.event = event = self.events[index - 1]
        consumed = args.consumed_train_samples
        if (event["step"] != iteration + 1 or consumed != iteration * args.global_batch_size
                or args.overlap_grad_reduce or any(m.ddp_config.overlap_grad_reduce for m in model)):
            raise RuntimeError("unexpected fault step, sample cursor or gradient overlap")
        versions = _versions(model, optimizer)
        py_rng, np_rng = random.getstate(), np.random.get_state()
        self.device = torch.cuda.current_device()
        dist = torch.distributed
        world = dist.distributed_c10d._world
        self.registered = list(world.pg_names)
        self.drain = d = dict(domain=event["domain"], pre_step=iteration, consumed_samples=consumed,
                              planned_microbatches=n, pid=os.getpid(),
                              start_ticks=int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]))
        self.control.arm(index)
        try:
            with _stop_submissions(torch, d), kill_windows.watch(event, self.rank):
                yield
        except _Interrupted as exc:
            d.update(interruption=repr(exc.__cause__ or exc), interruption_s=time.perf_counter())
        self.verdict = self.control.seal(index)  # joins the abort listener
        if self.verdict == "miss":
            if "interruption" in d or "notified_s" in d:
                raise RuntimeError(f"unexpected interruption during a miss: {d}")
        elif self.verdict in ("hit", "uncertain") and "abort_end_s" in d:
            if set(self.registered) != set(world.pg_names):
                raise RuntimeError("process group registry changed during interruption")
            d["shutdown_start_s"] = time.perf_counter()
            # WORLD remains registered for the persistent store and the normal
            # destroy_process_group call. Subgroups must not be aborted twice.
            for pg in reversed(nu._detach_all_process_groups_from_registry()):
                pg.shutdown()
            nu._NONUNIFORM_PARALLEL_PROCESS_GROUP_CACHE.clear()
            d["shutdown_end_s"] = time.perf_counter()
        else:
            raise RuntimeError(f"incomplete abort evidence: {d}")
        self.registered.clear()
        torch.cuda.synchronize()
        _discard(runtime, model, optimizer)
        torch.cuda.synchronize()
        d["drained_s"] = time.perf_counter()
        random.setstate(py_rng)
        np.random.set_state(np_rng)
        if args.consumed_train_samples != consumed or versions != _versions(model, optimizer):
            raise RuntimeError("uncommitted schedule changed model, optimizer or data cursor")
        d["state_verified"] = True

    def done(self):
        self.control.done()
