"""Experiment-only observation hooks. No production source is modified."""
from __future__ import annotations

import argparse
import functools
import hashlib
import inspect
import json
import os
import runpy
import signal
import socket
import sys
import time
from pathlib import Path

from config import (
    ATOMIC,
    CHAIN_NO_FAULT,
    DATA,
    DENSE_GPT,
    P3_MODES,
    ROOT,
    SPLIT_T0,
    T0_MODELS,
    TOKENIZER,
    chain_hbm_profile,
    cyclic_samples,
    read_json,
    validate_train_argv,
    vocabulary,
    write_json,
)
from nfs import publish_marker


def fingerprint_inputs() -> dict:
    """Hash actual data and tokenizer files once outside measured training steps."""
    paths = [Path(DATA + suffix) for suffix in (".bin", ".idx")]
    paths += sorted(p for p in Path(TOKENIZER).iterdir()
                    if p.name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                                  "vocab.json", "merges.txt", "added_tokens.json"))
    result = {}
    for path in paths:
        with path.open("rb") as stream:
            result[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def tag_training_samples(dataset_class, shared=None):
    """Carry the dataset index through collation. Prefetch itself proves nothing."""
    original = dataset_class.__getitem__
    @functools.wraps(original)
    def get_sample(dataset, idx):
        train = dataset.index_split.name == "train"
        if train and shared is not None:
            idx = shared.physical_id(idx)
            sample = shared.get(dataset, idx)
        else:
            sample = original(dataset, idx)
        if train:
            sample["_e2e_sample_id"] = idx
        return sample
    dataset_class.__getitem__ = get_sample


def consumed_batches(iterator, samples):
    """Hide the index from training. Record content on the input stage only."""
    while True:
        try:
            batch = next(iterator)
        except StopIteration:
            return
        # The paper contract fixes micro-batch-size=1. Hash CPU tensors before
        # get_batch transfers them. Do not modify a cached rerun iterator entry.
        if samples is not None:
            index = int(batch["_e2e_sample_id"].item())
            h = hashlib.sha256()
            for key in ("tokens", "labels", "loss_mask"):
                h.update(batch[key].numpy().tobytes())
            samples.append([index, int(batch["loss_mask"].sum()), h.hexdigest()])
        yield {k: v for k, v in batch.items() if k != "_e2e_sample_id"}


def observe_forward(forward, samples):
    from megatron.core.utils import get_attr_wrapped_model

    @functools.wraps(forward)
    def wrapped(data_iterator, model, *args, **kwargs):
        if data_iterator is not None:
            is_input_stage = get_attr_wrapped_model(model, "pre_process")
            data_iterator = consumed_batches(data_iterator, samples if is_input_stage else None)
        return forward(data_iterator, model, *args, **kwargs)
    return wrapped


class Recorder:
    """Write per-process evidence with explicit clock identity."""

    def __init__(self, directory: Path, rank: int, attempt: int):
        self.directory, self.rank, self.attempt = directory, rank, attempt
        self.sequence = 0
        directory.mkdir(parents=True, exist_ok=True)
        self.handle = (directory / f"rank-{rank}.jsonl").open("a", encoding="utf-8")

    def emit(self, event: str, **fields: object) -> None:
        """Append one event; no GPU operations or collectives."""
        self.sequence += 1
        row = dict(event=event, rank=self.rank, attempt=self.attempt, sequence=self.sequence,
                   monotonic_ns=time.perf_counter_ns(), wall_ns=time.time_ns(),
                   clock_id=f"{socket.gethostname()}:{os.getpid()}", **fields)
        self.handle.write(json.dumps(row, allow_nan=False) + "\n")
        self.handle.flush()


def observe(function, recorder: Recorder, event: str):
    """Wrap a function once, preserving its result and exceptions."""
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        start = time.perf_counter()
        iteration = kwargs.get("iteration", args[0] if args and isinstance(args[0], int) else None)
        fields = {"iteration": iteration} if iteration is not None else {}
        recorder.emit(event + "_start", **fields)
        result = function(*args, **kwargs)
        recorder.emit(event + "_end", duration_s=time.perf_counter() - start, **fields)
        return result
    return wrapped


def gradient_bytes(model):
    """Actual trainable gradients on this rank, counting shared parameters once."""
    params = {p for chunk in model for p in chunk.parameters() if p.requires_grad}
    return sum(p.main_grad.numel() * p.main_grad.element_size() for p in params)


def record_hbm(recorder, phase, iteration, **extra):
    """Pair driver and allocator readings without synchronizing or clearing caches."""
    import torch

    fields = dict(phase=phase, iteration=iteration, pid=os.getpid(), **extra)
    try:
        if phase != "recovery_error" and not torch.cuda.is_available():
            return
        fields["allocated_bytes"] = torch.cuda.memory_allocated()
        fields["reserved_bytes"] = torch.cuda.memory_reserved()
        free, total = torch.cuda.mem_get_info()
        outside = total - free - fields["reserved_bytes"]
        fields.update(free_bytes=free, capacity_bytes=total, outside_allocator_bytes=outside)
    except Exception as error:
        # A failed HIP context may reject mem_get_info. Still retain the native counters.
        fields["hbm_error"] = repr(error)
    native = getattr(recorder, "native", None)
    if native is not None:
        fields.update(native.sample())
    budget = getattr(recorder, "external_budget", None)
    if budget is not None and phase in ("training_ready", "groups_ready") and "hbm_error" not in fields:
        fields.update(external_budget_bytes=budget, external_budget_exceeded=outside > budget)
        if outside > budget:
            print(f"WARNING external_budget_exceeded rank={recorder.rank} phase={phase} "
                  f"iteration={iteration} outside={outside} budget={budget}", file=sys.stderr, flush=True)
    recorder.emit("recovery_hbm_error" if "hbm_error" in fields else "recovery_hbm", **fields)


class GroupProgress:
    """Global registration order and rank-local lazy RCCL initialization are distinct."""

    def __init__(self, recorder, iteration):
        self.recorder = recorder
        self.iteration = iteration
        self.context = dict(created_groups=0, warmup_index=0, operation="before_registration")
        record_hbm(recorder, "groups_begin", iteration, **self.context)

    def __call__(self, operation, ranks, namespace=None):
        ctx = self.context
        ctx.update(operation=operation, logical_members=ranks, namespace=namespace)
        if operation == "creating":
            return
        if operation == "created":
            ctx["created_groups"] += 1
            if ctx["created_groups"] % 8:
                return
        if operation == "warming":
            ctx["warmup_index"] += 1
        record_hbm(self.recorder, "groups_" + operation, self.iteration, **ctx)


def capture_failure(recorder, error, iteration, progress=None):
    """Never let a secondary diagnostic exception replace the original NCCL failure."""
    try:
        record_hbm(recorder, "recovery_error", iteration, failure=str(error)[:2048],
                   **(progress.context if progress else {}))
    except Exception as secondary:
        print(f"recovery_error sampling failed: {secondary!r}", file=sys.stderr, flush=True)


def install_hooks(namespace: dict, spec: dict, attempt: dict, recorder: Recorder):
    """Install hooks in the actual training function globals, after HCU patching."""
    train = namespace["train"]
    space = train.__globals__
    original = space["train_step"]
    signature = inspect.signature(original)
    rank = recorder.rank
    physical = attempt["physical_ranks"][rank]
    pending = {"fault": False, "step": None, "previous_commit": None, "saved_s": 0.0}
    faults = {e["iteration"]: e for e in spec["faults"] if e["event_id"] >= attempt["next_event"]}
    first = True
    cyclic = cyclic_samples(spec)
    mode = spec.get("mode")
    t0 = mode in T0_MODELS or mode in SPLIT_T0
    initial_steps = 6 if mode == "chain" and spec.get("model_name") in DENSE_GPT else 20
    measure_dp = cyclic and (t0 or spec["case_id"].startswith("T4-"))
    if mode in SPLIT_T0:
        import torch.distributed as c10d

        split_calls = 0
        original_split = c10d.split_group

        @functools.wraps(original_split)
        def count_split(*args, **kwargs):
            nonlocal split_calls
            group = original_split(*args, **kwargs)
            split_calls += 1
            return group

        c10d.split_group = count_split
    diagnostics = None
    donor = None
    chain = None
    if spec.get("mode") == "chain":
        from chain_observer import ChainObserver

        if spec.get("supplement_case"):
            from experiments.e2e_eval.supplement_soft import observe_weighting, transfer_payload

        chain = ChainObserver(spec, recorder, space)
        recorder.external_budget = chain.table.get("recovery_external_bytes")
    elif t0 and "world_size" in spec:
        recorder.external_budget = chain_hbm_profile(spec["world_size"])["reserve_bytes"]
    if spec.get("donor_report") is True:
        from donor_observer import DonorObserver

        donor = DonorObserver()
    if "comparison_overlap" in spec and spec["faults"]:
        restore = space["_restore_nonuniform_parallel_data_path_after_recovery_step"]

        @functools.wraps(restore)
        def observe_restore(**kwargs):
            start = time.perf_counter_ns()
            result = restore(**kwargs)
            end = time.perf_counter_ns()
            previous = kwargs["train_data_iterator"]
            pending["data_path"] = dict(start_ns=start, end_ns=end,
                                        role=kwargs["recovery_step_state"].role.value,
                                        iterator_present=previous is not None,
                                        iterator_reused=result is previous)
            return result

        space["_restore_nonuniform_parallel_data_path_after_recovery_step"] = observe_restore
    if "pin_resihp" in spec:
        from pin_resihp import check_pin_memory, install_pin

        install_pin(spec)
    if os.getenv("NU_B7_REPLAY_RANK13") == "1":
        from recovery_diagnostics import install_b7_replay

        install_b7_replay(spec)
    if spec.get("diagnostic") and spec["method"] == "soft":
        from recovery_diagnostics import RecoveryDiagnostics

        diagnostics = RecoveryDiagnostics(recorder)
        diagnostics.install(space)
        if spec["env"].get("NU_B7_REPLAY_RANK13") == "1":
            diagnostics.install_build_memory(space)

    @functools.wraps(original)
    def step(*args, **kwargs):
        nonlocal first
        bound = signature.bind(*args, **kwargs)
        iteration = int(bound.arguments["iteration"])
        recorder.current_iteration = iteration + 1
        if first or cyclic:
            from megatron.training import get_args
            effective = get_args()
        if cyclic:
            position = effective.nonuniform_parallel_rank
            location = [position.replica_id, position.stage_id, position.tp_rank]
            if effective.padded_vocab_size != spec["contract"]["padded_vocab_size"] or effective.padded_vocab_size != vocabulary(spec.get("model_name")):
                raise ValueError(f"padded vocabulary must be {vocabulary(spec.get('model_name'))}")
            if (not chain or iteration < initial_steps) and location != spec["contract"]["rank_mapping"][physical]:
                raise ValueError(f"wrong initial placement on rank {physical}: {location}")
        if first:
            first = False
            if measure_dp:
                pending["grad_bytes"] = gradient_bytes(bound.arguments["model"])
            if "overlap_grad_reduce" in spec and effective.overlap_grad_reduce is not False:
                raise ValueError("formal evaluation requires effective overlap_grad_reduce=False")
            if cyclic and "lr_decay_iters" in spec["contract"] and effective.lr_decay_iters != spec["contract"]["lr_decay_iters"]:
                raise ValueError("effective learning rate horizon differs from the scale contract")
            if spec.get("mode") in P3_MODES:
                if (effective.timing_log_level != 0 or effective.global_batch_size != spec["gbs"]
                        or effective.micro_batch_size != 1 or effective.train_iters != spec.get("train_iters", 20)
                        or getattr(effective, "nonuniform_parallel_profile_timers", False)):
                    raise ValueError("no-fault run requires contracted steps and GBS, MBS1, timers and profiling off")
            if "comparison_overlap" in spec:
                if (effective.overlap_grad_reduce != (spec["comparison_overlap"] == "on")
                        or effective.timing_log_level != 0
                        or getattr(effective, "nonuniform_parallel_profile_timers", False)
                        or not getattr(effective, "recovery_calibration_data", None)):
                    raise ValueError("ResiHP comparison requires timers off, the specified overlap and a loaded library")
                if "pin_resihp" in spec:
                    check_pin_memory(spec, effective)
            if int(effective.consumed_train_samples) != iteration * spec["gbs"]:
                raise ValueError("loaded iteration and consumed samples disagree")
            policy = {k: getattr(effective,"recompute_"+k,None) for k in ("granularity","method","num_layers")}
            if (policy if policy["granularity"] is not None else None) != spec["contract"]["recompute"]:
                raise ValueError(f"actual recompute policy differs from workload: {policy}")
            if rank == 0 and attempt["attempt"] == 0:
                fields = ("num_layers", "hidden_size", "ffn_hidden_size", "num_attention_heads",
                          "num_query_groups", "kv_channels", "padded_vocab_size", "layernorm_epsilon",
                          "attention_dropout", "hidden_dropout", "global_batch_size", "seed",
                          "recompute_granularity", "recompute_method", "recompute_num_layers",
                          "eod_mask_loss", "reset_position_ids", "reset_attention_mask",
                          "init_method_std", "fp16", "bf16", "accumulate_allreduce_grads_in_fp32",
                          "main_params_dtype", "main_grads_dtype", "exp_avg_dtype", "exp_avg_sq_dtype")
                if spec.get("model_name") in DENSE_GPT:
                    fields += ("group_query_attention", "qk_layernorm", "normalization", "add_bias_linear",
                               "swiglu", "position_embedding_type", "untie_embeddings_and_output_weights")
                if "comparison_overlap" in spec or spec.get("mode") in P3_MODES:
                    fields += ("overlap_grad_reduce", "timing_log_level", "nonuniform_parallel_profile_timers")
                evidence = dict(input_sha256=(read_json(Path(DENSE_GPT[spec["model_name"]]["cache"]) / "cache.json")
                                              ["evidence_identity"]["input_sha256"]
                                              if spec.get("model_name") in DENSE_GPT else fingerprint_inputs()), runtime=recorder.runtime_identity,
                                effective_model={k: str(getattr(effective, k, None)) for k in fields})
                if cyclic:
                    evidence.update(padded_vocab_size=effective.padded_vocab_size, lr_decay_iters=effective.lr_decay_iters,
                                    rank_mapping=spec["contract"]["rank_mapping"],
                                    execution_contract_digest=spec["execution_contract_digest"])
                if "overlap_grad_reduce" in spec:
                    evidence["overlap_grad_reduce"] = effective.overlap_grad_reduce
                receipt = Path(spec["output_dir"]) / "shared_samples.json"
                if receipt.is_file():
                    evidence["shared_samples"] = read_json(receipt)
                    evidence["shared_samples"].pop("batch_sha256")
                    info = read_json(Path(evidence["shared_samples"]["directory"]) / "cache.json")
                    if (evidence["input_sha256"] != info["evidence_identity"]["input_sha256"]
                            or effective.padded_vocab_size != info["reference_contract"]["padded_vocab_size"]):
                        raise ValueError("training source or padded vocabulary differs from shared cache")
                write_json(Path(spec["output_dir"]) / "evidence.json", evidence)
            if chain:
                chain.setup(effective)
            if chain or t0:
                record_hbm(recorder, "training_ready", iteration)
            if mode in SPLIT_T0:
                c10d.split_group = original_split
                world_bound = c10d.group.WORLD.bound_device_id is not None
                actual = os.environ["NU_DISABLE_SPLIT_GROUP"]
                recorder.emit("split_policy", disabled=actual, world_bound=world_bound, split_calls=split_calls)
                if (actual != SPLIT_T0[mode] or world_bound != (actual == "0")
                        or bool(split_calls) != (actual == "0")):
                    raise ValueError("split policy or observed group creation differs from paired t0")
            pending["previous_commit"] = time.perf_counter()
            ready_metrics = {}
            if spec.get("mode") in P3_MODES:
                import torch
                ready_metrics.update(setup_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                     setup_peak_reserved_bytes=torch.cuda.max_memory_reserved())
                torch.cuda.reset_peak_memory_stats()
            if spec.get("mode") == ATOMIC and attempt["attempt"]:
                if any(getattr(effective, flag, False) for flag in ("no_load_optim", "no_load_rng", "finetune")):
                    raise ValueError("restart must restore optimizer, scheduler and RNG")
                import torch
                ready_metrics["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            if "s15_overlap" in spec and bool(effective.overlap_grad_reduce) != (spec["s15_overlap"] == "on"):
                raise ValueError("effective overlap_grad_reduce differs from S15 spec")
            recorder.emit("train_ready", iteration=iteration, consumed_samples=int(effective.consumed_train_samples),
                          **ready_metrics)
            if rank == 0:
                publish_marker(Path(attempt["directory"]) / "ready.json", {"iteration": iteration,
                           "consumed_train_samples": int(effective.consumed_train_samples)})
        if spec["method"] == "ckpt_restart" and iteration in faults:
            event = faults[iteration]
            active_targets = set(event["kill_ranks"]) & set(attempt["physical_ranks"])
            if active_targets:
                recorder.emit("fault_start", iteration=iteration, event_id=event["event_id"])
                if rank == 0:
                    publish_marker(Path(attempt["directory"]) / "fault_request.json", event)
                # Deliberate checkpoint-baseline injection gate: ensure every worker
                # has reached the boundary and the supervisor marker is durable.
                # SOFT observation adds no collective.
                import torch.distributed as dist
                dist.barrier()
                if physical in active_targets:
                    recorder.emit("victim_exit", physical_rank=physical, event_id=event["event_id"])
                    os.kill(os.getpid(), signal.SIGKILL)
            elif rank == 0:
                recorder.emit("no_active_target", iteration=iteration, event_id=event["event_id"])
        recovery = bool(bound.arguments.get("recovery_step_state")) or pending["fault"]
        if chain and recovery:
            record_hbm(recorder, "training_ready", iteration + 1)
        if diagnostics:
            diagnostics.iteration = iteration + 1
            if recovery or iteration + 1 in (5, 6, 7):
                diagnostics.start_profile()
        recorder.emit("step_start", iteration=iteration + 1)
        start = time.perf_counter()
        samples = []
        bound.arguments["forward_step_func"] = observe_forward(bound.arguments["forward_step_func"], samples)
        dp_step = measure_dp and iteration < 20
        weighting = None
        if chain or dp_step:
            state = bound.arguments.get("recovery_step_state")
            if chain:
                pending["chain_state"] = state
            watch = state is not None and state.timings_ns["donor"]
            restore_sync = None
            if watch or dp_step:
                import torch
                from chain_observer import observe_sync

                grad = []
                restore_sync = observe_sync(bound.arguments["config"], grad)
                if watch:
                    chain.grad = grad
                if dp_step:
                    origin = torch.cuda.Event(enable_timing=True)
                    origin.record()
            try:
                if chain and spec.get("supplement_case") and iteration in (0, 20):
                    model = bound.arguments["model"]
                    with observe_weighting(model, space["get_model_config"](model[0]), spec["gbs"]) as weighting:
                        result = original(*bound.args, **bound.kwargs)
                else:
                    result = original(*bound.args, **bound.kwargs)
            finally:
                if restore_sync:
                    restore_sync()
        elif donor and (recovery or iteration + 1 in (5, 6, 7)):
            with donor.observe(iteration + 1):
                result = original(*bound.args, **bound.kwargs)
        else:
            result = original(*bound.args, **bound.kwargs)
        if diagnostics or "s15_overlap" in spec:
            import torch

            if diagnostics:
                diagnostics.span("device_tail_before_step_end", torch.cuda.synchronize)
            else:
                torch.cuda.synchronize()
        pending["step"] = dict(iteration=iteration + 1, duration_s=time.perf_counter() - start,
                               recovery=recovery, skipped=bool(result[1]))
        recorder.emit("step_end", **pending["step"])
        pending["step"]["samples"] = samples
        if weighting is not None:
            pending["step"]["gradient_weighting"] = weighting
        if cyclic:
            pending["step"].update(padded_vocab_size=effective.padded_vocab_size, rank_location=location)
        if dp_step:
            # The optimizer already reads back its update flag on the current stream.
            # Do not add a device sync or a collective to t0 or T4.
            if len(grad) != 4 or not grad[3].query():
                raise RuntimeError(f"missing completed DP sync at step {iteration + 1}")
            pending["step"]["dp_sync"] = dict(ready_s=origin.elapsed_time(grad[1]) / 1000,
                                              done_s=origin.elapsed_time(grad[3]) / 1000,
                                              grad_bytes=pending["grad_bytes"])
        if cyclic:
            loss = result[0].get("lm loss")
            pending["step"]["loss"] = float(loss.detach().item()) if loss is not None else None
        if chain:
            pending["step"].update(donor=bool(watch), compute_start_s=start)
        return result
    if chain:
        step.chain = chain
    space["train_step"] = step

    log = space["training_log"]
    log_signature = inspect.signature(log)

    @functools.wraps(log)
    def training_log(*args, **kwargs):
        data_path = pending.pop("data_path", None)
        if data_path is not None:
            log_start = time.perf_counter_ns()
        result = diagnostics.span("training_log", diagnostics.training_log, log, *args, **kwargs) if diagnostics else log(*args, **kwargs)
        if data_path is not None:
            log_end = time.perf_counter_ns()
        bound = log_signature.bind(*args, **kwargs)
        iteration = int(bound.arguments["iteration"])
        state = pending["step"]
        if state is not None:
            import torch
            from megatron.training import get_args
            if chain and chain.idle and chain.last_injected == iteration:
                chain.timer.join()
            now = time.perf_counter()
            # Commit-to-commit includes data, host and optimizer overhead. Synchronous
            # save following the previous commit is timed independently.
            wall = now - pending["previous_commit"]
            if cyclic:
                state.update(interval_start_s=pending["previous_commit"], interval_end_s=now,
                             learning_rate=bound.arguments.get("learning_rate"))
            recorder.emit("commit", **dict(state, duration_s=wall - pending["saved_s"]), commit_interval_s=wall,
                          train_step_s=state["duration_s"], consumed_samples=int(get_args().consumed_train_samples),
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          **({"peak_reserved_bytes": torch.cuda.max_memory_reserved()}
                             if spec.get("mode") in P3_MODES or chain else {}))
            if (chain and pending["fault"]) or ((chain or t0) and iteration == initial_steps):
                record_hbm(recorder, "commit", iteration)
            if chain:
                chain.commit(state, pending.pop("chain_state"), pending["previous_commit"], now)
            elif cyclic:
                torch.cuda.reset_peak_memory_stats()
            pending.update(previous_commit=now, saved_s=0.0, step=None)
            if spec.get("mode") == ATOMIC and rank == 0 and iteration == spec["train_iters"]:
                publish_marker(Path(attempt["directory"]) / "terminal_commit.json", {"iteration": iteration})
            if pending["fault"]:
                recorder.emit("recovery_commit", iteration=iteration, valid=not state["skipped"])
                pending["fault"] = False
                if data_path is not None:
                    # Publish the original C5 spans only after the credited commit.
                    recorder.emit("recovery_diagnostic_span", iteration=iteration, name="restore_data_path",
                                  pid=os.getpid(), **data_path)
                    recorder.emit("recovery_diagnostic_span", iteration=iteration, name="training_log",
                                  pid=os.getpid(), start_ns=log_start, end_ns=log_end)
            if diagnostics:
                if diagnostics.rebuild_step == iteration:
                    diagnostics.memory_mark("recovery_commit")
                if diagnostics.rebuild_step == iteration - 1:
                    diagnostics.memory_mark("first_ordinary_step")
                    diagnostics.rebuild_step = None
                    diagnostics.gradient_storage.clear()
                diagnostics.finish_profile()
        return result
    space["training_log"] = training_log

    if spec["method"] == "soft":
        inject = space["_maybe_setup_nonuniform_parallel_prototype_fault_injection"]

        @functools.wraps(inject)
        def injection(event):
            pending["fault"] = True
            pending["fault_iteration"] = event.iteration
            recorder.current_iteration = event.iteration + 1
            event_id = chain.number - 1 if chain else next(
                e["event_id"] for e in spec["faults"] if e["iteration"] == event.iteration)
            if spec.get("mode") == ATOMIC:
                print(f"atomic256 recovery event {event_id}", flush=True)
            recorder.emit("fault_start", iteration=event.iteration, event_id=event_id)
            if physical in event.kill_ranks:
                recorder.emit("victim_exit", physical_rank=physical, event_id=event_id)
            if diagnostics and physical not in event.kill_ranks:
                diagnostics.iteration = event.iteration + 1
                diagnostics.log_steps = (diagnostics.iteration, diagnostics.iteration + 1)
                if spec["env"].get("NU_B7_REPLAY_RANK13") == "1":
                    diagnostics.rebuild_step = diagnostics.iteration
                diagnostics.gradient_storage.clear()
                diagnostics.start_profile()
            return inject(event)
        space["_maybe_setup_nonuniform_parallel_prototype_fault_injection"] = injection
        rebuild = space["reconfigure_nonuniform_parallel_process_groups"]
        active_group = space["get_or_create_nonuniform_parallel_group"]

        @functools.wraps(rebuild)
        def rebuild_groups(*args, **kwargs):
            pending["groups_start"] = time.perf_counter()
            if chain:
                pending["progress"] = GroupProgress(recorder, pending["fault_iteration"] + 1)
                kwargs["progress"] = pending["progress"]
            return rebuild(*args, **kwargs)

        @functools.wraps(active_group)
        def finish_groups(*args, **kwargs):
            group = active_group(*args, **kwargs)
            # The recovery path installs the active group immediately after the training groups.
            if "groups_start" in pending:
                recorder.emit("training_groups_end", iteration=pending["fault_iteration"],
                              duration_s=time.perf_counter() - pending.pop("groups_start"))
                if chain:
                    progress = pending.pop("progress")
                    record_hbm(recorder, "groups_ready", progress.iteration,
                               created_groups=progress.context["created_groups"],
                               warmed_groups=progress.context["warmup_index"])
            return group

        space["reconfigure_nonuniform_parallel_process_groups"] = rebuild_groups
        space["get_or_create_nonuniform_parallel_group"] = finish_groups
        launch = space["launch_async_segments"]

        @functools.wraps(launch)
        def transfer(handle, *args, **kwargs):
            launch_wall_ns = time.time_ns()
            start = time.perf_counter()
            if spec.get("supplement_case"):
                previous_classes = set(handle.launched_source_classes)
            if chain:
                phase = "intra" if handle.launched_source_classes else "donor"
                record_hbm(recorder, phase + "_begin", pending["fault_iteration"] + 1)
            result = launch(handle, *args, **kwargs)
            if chain:
                record_hbm(recorder, phase + "_launched", pending["fault_iteration"] + 1)
            wait = handle.wait

            def measured_wait():
                del handle.wait
                completed = wait()
                if chain:
                    record_hbm(recorder, phase + "_drained", pending["fault_iteration"] + 1)
                    if getattr(handle, "bounded_waves", False):
                        payload = {}
                        if spec.get("supplement_case"):
                            observed = time.perf_counter()
                            payload = transfer_payload(handle, handle.launched_source_classes - previous_classes)
                            payload["observation_s"] = time.perf_counter() - observed
                        recorder.emit("recovery_waves", phase=phase, iteration=pending["fault_iteration"] + 1,
                                      drained_waves=handle.drained_waves, max_staging_bytes=handle.max_staging_bytes,
                                      reused_self_bytes=handle.reused_self_bytes, retire_source=handle.retire_source,
                                      remaining_source_keys=len(handle.local_source_tensors), **payload)
                recorder.emit(
                    "transfer_end", iteration=pending["fault_iteration"], duration_s=time.perf_counter() - start,
                    local_work=getattr(handle, "phase_has_local_work", True), launch_wall_ns=launch_wall_ns,
                )
                return completed

            handle.wait = measured_wait
            return result

        space["launch_async_segments"] = transfer
        key = "_run_nonuniform_parallel_prototype_elastic_recovery"
        recovery = space[key]
        if chain:
            @functools.wraps(recovery)
            def traced_recovery(*args, **kwargs):
                iteration = pending["fault_iteration"] + 1
                record_hbm(recorder, "recovery_begin", iteration)
                try:
                    return recovery(*args, **kwargs)
                except Exception as error:
                    capture_failure(recorder, error, iteration, pending.get("progress"))
                    recorder.captured_error_id = id(error)
                    raise

        space[key] = observe(traced_recovery if chain else recovery, recorder, "recovery_setup")
    else:
        # Native save helper is looked up by checkpoint_and_decide_exit's globals.
        check_space = space["checkpoint_and_decide_exit"].__globals__
        measured_save = observe(
            check_space["save_checkpoint_and_time"], recorder, "checkpoint")
        @functools.wraps(measured_save)
        def save(*args, **kwargs):
            if spec.get("mode") == ATOMIC:
                iteration = kwargs.get("iteration", args[0] if args else None)
                if iteration != 2 or attempt["attempt"] or spec["case_id"] != "no_fault":
                    return None
            start = time.perf_counter()
            result = measured_save(*args, **kwargs)
            pending["saved_s"] += time.perf_counter() - start
            return result
        check_space["save_checkpoint_and_time"] = save
        setup_space = space["setup_model_and_optimizer"].__globals__
        setup_space["load_checkpoint"] = observe(setup_space["load_checkpoint"], recorder, "load")
    return donor


def main() -> None:
    """Bootstrap the real training entry point under experiment observation."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True)
    parser.add_argument("--attempt", required=True)
    opts, train_args = parser.parse_known_args()
    spec, attempt = read_json(opts.spec), read_json(opts.attempt)
    rank = int(os.environ["RANK"])
    directory = Path(attempt["directory"])
    validate_train_argv(spec, train_args)
    if "index_cache_policy" in spec:
        os.environ["SOFT_INDEX_CACHE_POLICY"] = spec["index_cache_policy"]
    effective_env = {k: os.environ.get(k) for k in spec["env"]}
    if effective_env != spec["env"]:
        raise ValueError("worker environment differs from spec")
    if spec["mode"] in (ATOMIC, "chain", *CHAIN_NO_FAULT):
        if (os.getenv("NCCL_SHM_DISABLE") == "1"
                or any(os.getenv(key) == "32" for key in ("NCCL_MIN_NCHANNELS", "NCCL_MIN_P2P_NCHANNELS"))
                or any("expandable_segments:true" in os.getenv(k, "").replace(" ", "").lower()
                       for k in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_ALLOC_CONF"))):
            raise ValueError("worker environment conflicts with DCU evaluation settings")
    if spec["mode"] == ATOMIC:
        cache = Path("/tmp") / f"e2e_{spec['config_id'][:16]}_a{attempt['attempt']}_r{rank}"
        for key, name in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                          ("TORCH_EXTENSIONS_DIR", "extensions"), ("TORCH_HOME", "torch"),
                          ("XDG_CACHE_HOME", "xdg"), ("HF_HOME", "hf")):
            os.environ[key] = str(cache / name)
    (directory / "ranks").mkdir(parents=True, exist_ok=True)
    stream = (directory / "ranks" / f"rank-{rank}.log").open("a", buffering=1)
    os.dup2(stream.fileno(), 1)
    os.dup2(stream.fileno(), 2)
    if rank == 0:
        print("evaluation environment", json.dumps(effective_env, sort_keys=True), flush=True)
        print("evaluation argv", json.dumps(train_args), flush=True)
    recorder = Recorder(directory / "events", rank, attempt["attempt"])
    if spec["mode"] == "chain":
        from group_lifecycle import NativeLifetimes

        os.environ.pop("NCCL_DEBUG_FILE", None)
        recorder.native = NativeLifetimes(Path(stream.name), stream.tell())
    sys.path.insert(0, str(ROOT / "Megatron-LM"))
    sys.path.insert(0, str(ROOT))
    script = ROOT / ("pretrain_gpt_nu.py" if spec["method"] == "soft" else "pretrain_gpt.py")
    sys.argv = [str(script), *train_args]
    try:
        if cyclic_samples(spec) and spec["method"] == "soft":
            from hbm_preflight import before_training

            if not before_training(recorder, attempt):
                # Let every agent exit cleanly so the controller can preserve all rank logs.
                recorder.emit("error", error_type="HBMPreflight", status="blocked",
                              message="HBM preflight blocked before model initialization")
                return
        # Load normal imports/adaptors before choosing the actual training globals.
        namespace = runpy.run_path(str(script), run_name="e2e_bootstrap")
        from shared_samples import SharedRows, applies, cache_for

        shared = None
        if applies(spec):
            receipt = read_json(Path(spec["output_dir"]) / "shared_samples.json")
            CACHE = cache_for(spec)
            if receipt["directory"] != str(CACHE):
                raise ValueError("unexpected shared 14B sample path")
            shared = SharedRows(CACHE, receipt["cache_sha256"])
        tag_training_samples(namespace["GPTDataset"], shared)
        import megatron.training.training as vanilla
        import torch
        if spec["mode"] == ATOMIC:
            original_counts = vanilla.get_train_valid_test_num_samples
            def fixed_sample_counts():
                _, valid, test = original_counts()
                return [spec["contract"]["dataset_iters"] * spec["gbs"], valid, test]
            vanilla.get_train_valid_test_num_samples = fixed_sample_counts
        if spec["method"] == "soft":
            import hcu_megatron.training.training_nu as training
        else:
            training = vanilla
        device = torch.cuda.get_device_properties(int(os.environ["LOCAL_RANK"]))
        recorder.runtime_identity = dict(torch=str(torch.__version__), hip=torch.version.hip,
                                         device_name=device.name, image=spec["image"], memory_bytes=device.total_memory)
        recorder.emit("runtime", **recorder.runtime_identity,
                      hostname=socket.gethostname(), local_device=int(os.environ["LOCAL_RANK"]),
                      physical_rank=attempt["physical_ranks"][rank])
        donor = install_hooks(vars(training), spec, attempt, recorder)
        try:
            runpy.run_path(str(script), run_name="__main__")
        except Exception as error:
            if (spec["mode"] == "chain" and getattr(recorder, "captured_error_id", None) != id(error)
                    and any(word in str(error).lower() for word in ("nccl", "rccl", "cuda error"))):
                capture_failure(recorder, error, getattr(recorder, "current_iteration", 0))
            raise
        finally:
            if spec["mode"] == "chain":
                from hcu_megatron.features_manager.nonuniform.chain_table import finish_chain_shadow

                primary = sys.exc_info()[1]
                try:
                    finish_chain_shadow()
                except Exception as secondary:
                    if not isinstance(primary, Exception):
                        raise
                    recorder.emit("error", error_type=type(secondary).__name__,
                                  message=f"finish_chain_shadow after {primary!r}: {secondary}", status="failed")
            if donor:
                donor.publish_ready(recorder)
        recorder.emit("process_complete")
    except BaseException as error:
        if isinstance(error, SystemExit) and error.code in (None, 0):
            recorder.emit("process_complete")
            raise
        recorder.emit("error", error_type=type(error).__name__, message=str(error),
                      status="oom" if "out of memory" in str(error).lower() else "failed")
        raise


if __name__ == "__main__":
    main()
