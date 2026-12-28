"""One process group generation at a time. All elapsed times are rank-local."""
import json
import statistics
import threading
import time
from contextlib import ExitStack
from pathlib import Path

from config import digest, read_json
from faults.gen_sequences import map_fault, registered_burst
from shared_samples import GBS, verify_batch


def next_window(durations, final):
    """Return None to keep sampling or the reference median at a closed window."""
    if len(durations) < 3:
        return None
    if len(durations) < 6 and statistics.pstdev(durations) > .03 * statistics.mean(durations):
        return None
    return -1.0 if final else statistics.median(durations)


def check_initial(rows, hashes, gbs=GBS, prefix=20):
    """Fail before the first fault on missing, duplicated, shuffled or corrupted input."""
    if len(hashes) < prefix * gbs // GBS:
        raise ValueError("missing shared cache hashes")
    for i in range(prefix):
        batch = [s for rank in rows for s in rank[i]]
        try:
            verify_batch(batch, i + 1, gbs, hashes)
        except ValueError as exc:
            raise ValueError(f"shared t0 sample mismatch at step {i+1}: {exc}") from exc


def observe_sync(config, grad):
    """Enclose the actual exposed gradient exchange, as in sync14 with overlap off."""
    import torch
    from megatron.core.nonuniform_parallel import NonuniformParallelRuntime

    finalize = config.finalize_model_grads_func
    finish = NonuniformParallelRuntime._finish_ready_sync_plans
    begin = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)

    def enter(*a, **kw):
        grad.extend((time.perf_counter_ns(), begin))
        begin.record()
        return finalize(*a, **kw)

    def leave(runtime):
        result = finish(runtime)
        if grad and len(grad) == 2:
            stop.record()
            grad.extend((time.perf_counter_ns(), stop))
        return result

    config.finalize_model_grads_func = enter
    NonuniformParallelRuntime._finish_ready_sync_plans = leave

    def restore():
        config.finalize_model_grads_func = finalize
        NonuniformParallelRuntime._finish_ready_sync_plans = finish

    return restore

class ChainObserver:
    """Schedule frozen offsets and select common window boundaries using the surviving store."""

    def __init__(self, spec, recorder, space):
        self.table = read_json(spec["env"]["SOFT_CHAIN_TABLE"])
        if digest(self.table) != spec["table_digest"]:
            raise ValueError("decision table changed after validation")
        self.events = self.table["events"]
        self.kill_plan = json.loads(spec["env"]["SOFT_KILL_PLAN"]) if self.table.get("kill_windows") else None
        self.killer = None
        self.gbs = spec.get("gbs", GBS)
        self.train_iters = spec.get("train_iters")
        self.leader = min(self.events[-1]["active_ranks"])
        self.rec = recorder
        self.space = space
        self.hashes = read_json(Path(spec["output_dir"]) / "shared_samples.json")["batch_sha256"]
        self.initial, self.durations = [], []
        self.number = 0
        self.interval_s = self.table.get("interval_s")
        self.deadline = None
        self.prefix = 6 if spec.get("model_name") in ("m7b", "m12b", "m24b") else 20
        self.next_iteration = None if self.interval_s else self.prefix
        self.last_injected = None
        self.done = False
        self.idle = False
        self.grad = None
        margin = self.table.get("recovery_margin_bytes", 0)
        peak = max(e["predicted_recovery_peak_bytes"] for e in self.events)
        external = self.table.get("recovery_external_bytes", 0)
        if margin < 0 or external < 0 or peak + margin + external > recorder.runtime_identity["memory_bytes"]:
            raise ValueError("transient recovery prediction plus safety margin exceeds device capacity")

    def setup(self, args):
        """Capture the agent's live store before the first membership transition."""
        import torch

        if (args.timing_log_level or args.overlap_grad_reduce or args.global_batch_size != self.gbs
                or args.micro_batch_size != 1 or args.padded_vocab_size != self.table.get("padded_vocab_size", 152576)
                or getattr(args, "nonuniform_parallel_profile_timers", False)
                or args.sequence_parallel or args.recovery_mtti_seconds != self.table["mtti_s"]):
            raise ValueError("effective chain settings differ from the measured workload")
        if self.table.get("calibration_digest") and digest(args.recovery_calibration_data) != self.table["calibration_digest"]:
            raise ValueError("runtime calibration does not match the path")
        if self.kill_plan:
            from kill_recovery import KillRecovery

            self.killer = KillRecovery(self.kill_plan, self.rec.rank)
        self.store = torch.distributed.PrefixStore(
            "chain-window", torch.distributed.distributed_c10d._get_default_store())
        torch.cuda.reset_peak_memory_stats()

    def _boundary(self, iteration, value):
        key = f"window-{iteration}"
        if self.rec.rank == self.leader:
            self.store.set(key, str(value or 0.))
        answer = float(self.store.get(key))
        if answer < 0:
            self.done = True
        elif answer > 0:
            self.reference = answer
            if self.interval_s:
                self.deadline = self.origin + (self.number + 1) * self.interval_s
            else:
                self.next_iteration = iteration

    def _schedule_timed_step(self, iteration):
        # All ranks must interrupt the same batch. Share only a decision, never a
        # timestamp across clocks. Keep training until the target is one step away.
        key = f"timed-{iteration}"
        if self.rec.rank == self.leader:
            due = self.deadline - time.perf_counter() <= self.reference
            self.store.set(key, str(int(due)))
        if int(self.store.get(key)):
            self.next_iteration = iteration

    def _check_initial(self):
        inputs = [r["stages"][0]["ranks"][0] for r in self.table["initial_layout"]["replicas"]]
        if self.rec.rank in inputs:
            self.store.set(f"input-{self.rec.rank}", json.dumps(self.initial))
        if self.rec.rank == self.leader:
            rows = [json.loads(self.store.get(f"input-{r}")) for r in inputs]
            check_initial(rows, self.hashes, self.gbs, self.prefix)
            self.rec.emit("chain_t0_verified", steps=self.prefix, samples=self.prefix * self.gbs)
        self.initial.clear()

    def _signal(self):
        self.injection = time.perf_counter()

    def _start_timer(self):
        self.started = time.perf_counter()
        self.injection = None
        delay = (self.current["offset"] * self.reference if self.deadline is None
                 else max(0., self.deadline - self.started))
        self.timer = threading.Timer(delay, self._signal)
        self.timer.start()

    def _publish_signal(self, prefix):
        self.timer.join()
        self.rec.emit("chain_fault", iteration=self.last_injected, fault_index=self.number,
                      reference_step_s=self.reference, injection_s=self.injection,
                      actual_offset_s=self.injection-self.started, prefix_microbatches=prefix,
                      exit_ready_s=time.perf_counter(), requested_offset=self.current["offset"],
                      **({"scheduled_injection_s": self.deadline} if self.interval_s else {}))
        self.deadline = None

    def before_iteration(self, iteration, scheduled, model, optimizer, config, forward, iterator,
                         schedule, groups, p2p, args):
        """Run real uncommitted work up to the cooperative fault cut, never a partial optimizer update."""
        import torch
        from megatron.core.tensor_parallel.random import (_get_all_rng_states,
                                                          _set_all_rng_states)

        if iteration != self.next_iteration:
            return None
        self.current = self.events[self.number]
        if self.table.get("fault_stream_version") in (2, 3, 4):
            runtime = self.space["get_active_nonuniform_parallel_runtime"]()
            active = set(runtime.topology.layout.active_ranks)
            expected = (self.events[self.number - 1]["active_ranks"] if self.number
                        else range(self.table["world_size"]))
            if self.table["fault_stream_version"] in (3, 4):
                event, = registered_burst(self.table)["events"]
                targets = event["target_ranks"]
            else:
                targets = map_fault(active, self.current["kind"], self.current["u"])
            if (active != set(expected) or targets != self.current["target_ranks"]
                    or sorted(active.intersection(targets)) != self.current["active_victims"]):
                raise RuntimeError(f"training membership or fault mapping changed at event {self.number + 1}")
        self.number += 1
        self.last_injected = iteration + 1
        self.next_iteration = None
        self.durations.clear()
        self.idle = not self.current["active_victims"]
        if self.killer:
            self.started = time.perf_counter()
        else:
            self._start_timer()
        if self.idle:
            # No training process owns a failed device. Time the signal in the ordinary step.
            return None
        # The default chain drains a bounded 1F1B prefix. In the opt-in
        # experiment run the real schedule until the supervisor intervenes.
        rng = _get_all_rng_states()
        n = self.space["get_num_microbatches"]()
        if not self.killer:
            n = max(1, int(n * self.current["offset"]))
        runtime = self.space["get_active_nonuniform_parallel_runtime"]()
        runtime.assert_grad_sync_idle()
        runtime.advance_membership_epoch(step=iteration)
        finalize = config.finalize_model_grads_func
        no_sync, grad_sync = config.no_sync_func, config.grad_sync_func
        machine = self.space["get_rerun_state_machine"]()
        if machine.state is not type(machine.state).NOT_RUNNING_YET:
            raise RuntimeError("fault prefix must start between training iterations")
        mode = machine.get_mode()
        counts, maxima = machine.large_value_counts, machine.max_values
        try:
            # This schedule bypasses train_step. Use Megatron's validate-without-rerun
            # path (fatal NaN/Inf still raise), without counting the replayed batch twice.
            machine.set_mode(self.space["RerunMode"].DISABLED)
            machine.large_value_counts, machine.max_values = counts.copy(), maxima.copy()
            # Hold DDP.no_sync across *all* microbatches. A nested schedule-level
            # no_sync would re-enable the overlap hooks on its last backward.
            config.no_sync_func = config.grad_sync_func = None
            if not self.killer:
                config.finalize_model_grads_func = None
            with ExitStack() as prefix:
                for chunk in model:
                    prefix.enter_context(chunk.recovery_prefix(iteration))
                optimizer.zero_grad()
                if self.killer:
                    prefix.enter_context(self.killer.observe(
                        self.number, iteration, runtime, optimizer, model, args, n))
                schedule(forward_step_func=forward, data_iterator=iterator, model=model, num_microbatches=n,
                         seq_length=args.seq_length, micro_batch_size=1, decoder_seq_length=args.decoder_seq_length,
                         forward_only=False, adjust_tensor_shapes_fn=None, force_all_reduce=False,
                         p2p_communicator=p2p, pg_collection=groups)
                if not self.killer:
                    torch.cuda.synchronize()
                    runtime.assert_grad_sync_idle()
        finally:
            machine.large_value_counts, machine.max_values = counts, maxima
            machine.set_mode(mode)
            config.no_sync_func, config.grad_sync_func = no_sync, grad_sync
            config.finalize_model_grads_func = finalize
            _set_all_rng_states(*rng)
        if self.killer:
            if self.killer.verdict == "miss":
                self.done = True
                self.killer.done()
                return None
            self.injection = self.killer.drain["notified_s"]
            self.rec.emit("chain_fault", iteration=self.last_injected, fault_index=self.number,
                          reference_step_s=self.reference, injection_s=self.injection,
                          actual_offset_s=self.injection-self.started, prefix_microbatches=0,
                          exit_ready_s=time.perf_counter(), requested_offset=None, kill_drain=self.killer.drain)
            return scheduled
        self.timer.join()
        torch.distributed.barrier(device_ids=[torch.cuda.current_device()])
        self._publish_signal(n)
        return scheduled

    def recovery(self, state, start, end):
        """Retirement, WORLD, and training group construction are sequential. All timestamps are local."""
        t = state.timings_ns
        if t["donor"]:
            if not self.grad or len(self.grad) != 4:
                raise RuntimeError("missing donor gradient exchange")
            a, begin, b, stop = self.grad
            stop.synchronize()
            self.rec.emit("recovery_diagnostic_span", iteration=self.last_injected, name="donor_grad_sync",
                          start_ns=a, end_ns=b, gpu_wait_ms=begin.elapsed_time(stop), host_wait_ms=(b-a)/1e6)
            self.grad = None
        abort = (t["abort_end_ns"] - t["abort_start_ns"]) / 1e9
        self.rec.emit("chain_recovery", fault_index=self.number, detect_s=t["decision_start_ns"]/1e9-self.injection,
                      abort_s=abort, decide_s=(t["decision_end_ns"]-t["decision_start_ns"])/1e9,
                      world_rebuild_s=(t["world_end_ns"]-t["world_start_ns"])/1e9,
                      group_build_s=(t["groups_end_ns"]-t["world_end_ns"])/1e9,
                      state_transfer_s=t["transfer_ns"]/1e9, barrier_s=t["barrier_ns"]/1e9,
                      recovery_step_wall_s=end-start, recovery_start_s=start, recovery_end_s=end,
                      timings_ns=t)

    def commit(self, step, state, start, end):
        """Update the synchronized schedule after the commit timestamp."""
        import torch

        i = step["iteration"]
        if step["skipped"]:
            raise RuntimeError(f"skipped chain step {i}")
        verdict = self.killer.control.commit(i) if self.killer else None
        if i <= self.prefix:
            self.initial.append(step["samples"])
            self.durations.append(end-start)
            if i == self.prefix:
                self.origin = end
                self._check_initial()
                self._boundary(i, statistics.median(self.durations[3:]))
        elif i == self.last_injected:
            if self.idle:
                from hcu_megatron.features_manager.nonuniform.chain_table import \
                    record_chain_idle

                self._publish_signal(0)
                record_chain_idle(self.number)
            else:
                self.recovery(state, step["compute_start_s"], end)
        elif self.deadline is None and i >= self.last_injected + 3:
            self.durations.append(end-start)
            if len(self.durations) >= 3:
                final = self.number == len(self.events)
                if self.killer:
                    self._boundary(i, -1. if final else statistics.median(self.durations))
                else:
                    self._boundary(i, next_window(self.durations, final))
        if self.killer and (self.done or verdict == "uncertain"):
            self.done = True
            self.killer.done()
        if self.deadline is not None:
            self._schedule_timed_step(i)
        if self.interval_s and not self.done and self.train_iters and i >= self.train_iters:
            raise RuntimeError("T5 reached the iteration limit before completing the last window")
        torch.cuda.reset_peak_memory_stats()
