"""torchrun worker for the native paired checkpoint measurement."""

import inspect
import os
import runpy
import sys
import threading
import time
from datetime import timedelta
from pathlib import Path
from statistics import median


def worker_rank(phase, slot):
    # torchrun launches 8 processes per node. The first four slots of the
    # 28-card branch are helpers only and never join Megatron's WORLD.
    rank = slot - phase["skip_slots"]
    if rank < 0:
        return None
    if phase["physical_ranks"][rank] != phase["first_node"] * 8 + slot:
        raise ValueError("invalid physical rank remap")
    return rank


def _control_store():
    from torch.distributed import PrefixStore, TCPStore

    client = TCPStore(os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]), world_size=None,
                      is_master=False, timeout=timedelta(minutes=88), wait_for_workers=False)
    return PrefixStore("paired-native", client)


class _Finished(BaseException):
    """A measured cut before the step-21 update or after the last needed commit."""


class _Rows:
    """Use Megatron's native strided single-pass sampler, bypass GPT index generation."""

    def __init__(self, builder, cache, n):
        self.config, self.cache, self.n = builder.config, cache, n

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        idx = self.cache.physical_id(idx)
        return dict(self.cache.get(self, idx), _e2e_sample_id=idx)


def _effective(args, model, plan, rank, first):
    from megatron.core import mpu
    from megatron.core.utils import get_attr_wrapped_model

    rid, stage, slot = (mpu.get_data_parallel_rank(), mpu.get_pipeline_model_parallel_rank(),
                        mpu.get_tensor_model_parallel_rank())
    expected = dict(padded_vocab_size=152576, global_batch_size=plan["gbs"], micro_batch_size=1,
                    attention_dropout=.1, hidden_dropout=.1, seed=1234, seq_length=2048,
                    lr_decay_iters=plan["lr_decay_iters"], recompute_granularity="full",
                    recompute_method="uniform", recompute_num_layers=1,
                    consumed_train_samples=first * plan["gbs"], ckpt_format="torch", bf16=True)
    if ([rid, stage, slot] != plan["rank_mapping"][rank]
            or any(getattr(args, k) != v for k, v in expected.items())
            or any(getattr(args, k, False) for k in (
                "timing_log_level", "overlap_grad_reduce", "sequence_parallel", "use_distributed_optimizer",
                "async_save", "no_save_optim", "no_save_rng", "no_load_optim", "no_load_rng", "finetune"))):
        raise ValueError("native execution differs from paired training contract")
    lo, hi = plan["initial_layout"]["replicas"][rid]["stages"][stage]["layers"]
    layers = [layer.layer_number for layer in get_attr_wrapped_model(model[0], "decoder").layers]
    if layers != list(range(lo + 1, hi + 1)):
        raise ValueError(f"unexpected native layer partition {layers} for [{lo}, {hi})")
    return dict(rank_location=[rid, stage, slot], layers=layers, **expected)


def _witness(fields, gbs):
    """Small exact sample from the first materialized Adam state on each model shard."""
    import hashlib

    started = time.perf_counter()
    scheduler = fields["opt_param_scheduler"]
    if scheduler.num_steps != 20 * gbs:
        raise ValueError("learning rate scheduler did not resume at the checkpoint sample")
    optimizer = fields["optimizer"]
    for child in getattr(optimizer, "chained_optimizers", [optimizer]):
        opt = child.optimizer
        for group in opt.param_groups:
            for param in group["params"]:
                state = opt.state.get(param, {})
                if "exp_avg" not in state or "exp_avg_sq" not in state:
                    continue
                h = hashlib.sha256()
                for v in (param, state["exp_avg"], state["exp_avg_sq"]):
                    h.update(v.detach().flatten()[:32].float().cpu().numpy().tobytes())
                return dict(scheduler_samples=scheduler.num_steps, lr=float(group["lr"]),
                            sampled_main_m_v_sha256=h.hexdigest(),
                            duration_s=time.perf_counter()-started)
    raise RuntimeError("no materialized Adam moments on native training rank")


def _install(training, plan, phase, rec, store):
    import torch
    from chain_observer import next_window
    from entrypoint import observe, observe_forward, record_hbm
    from megatron.core import mpu
    from megatron.training import get_args

    # HCU replaces some functions and leaves others in the vanilla module.
    space = training.train.__globals__
    torch.distributed.init_process_group = observe(torch.distributed.init_process_group, rec, "world")
    mpu.initialize_model_parallel = observe(mpu.initialize_model_parallel, rec, "training_groups")
    setup = space["setup_model_and_optimizer"].__globals__
    check = space["checkpoint_and_decide_exit"].__globals__
    original_load, original_save = setup["load_checkpoint"], check["save_checkpoint_and_time"]
    original_step, original_log = space["train_step"], space["training_log"]
    signature = inspect.signature(original_step)
    start = 0 if phase == "prefix" else 20
    clock = rec.rank == plan["phases"][phase]["clock"]
    durations = []
    pending = {}
    previous = None

    def save(*a, **kw):
        iteration = kw.get("iteration", a[0] if a else None)
        if iteration != 20 or phase != "prefix":
            raise RuntimeError("unexpected checkpoint write")
        begin = time.perf_counter()
        result = original_save(*a, **kw)
        rec.emit("save", iteration=iteration, duration_s=time.perf_counter() - begin)
        return result

    def load(*a, **kw):
        if phase == "prefix" or a[1] is None or a[2] is None or kw.get("skip_load_to_model_and_opt"):
            raise RuntimeError("native restart needs model, optimizer and LR scheduler")
        begin = time.perf_counter()
        result = original_load(*a, **kw)
        rec.emit("load", iteration=result[0], duration_s=time.perf_counter() - begin)
        if result[0] != 20:
            raise RuntimeError("native restart missed step 20")
        return result

    def step(*a, **kw):
        nonlocal previous
        entry = time.perf_counter()
        args = get_args()
        bound = signature.bind(*a, **kw)
        fields = bound.arguments
        i = fields["iteration"] + 1
        if previous is None:
            if i != start + 1:
                raise ValueError("wrong first step")
            rec.emit("training_ready", **_effective(args, fields["model"], plan, rec.rank, start))
            record_hbm(rec, "training_ready", start)
            previous = time.perf_counter()
        if i == 21:
            rec.emit("state", **_witness(fields, plan["gbs"]))
        samples = []
        fields["forward_step_func"] = observe_forward(fields["forward_step_func"], samples)
        if phase == "prefix" and i == 21:
            schedule = fields["forward_backward_func"]
            reference = float(store.get("reference"))
            fields["config"].finalize_model_grads_func = None

            def cut(**schedule_args):
                # Same timer and drained, discarded 1F1B prefix as the SOFT chain.
                n = max(1, int(schedule_args["num_microbatches"] * plan["offset"]))
                schedule_args["num_microbatches"] = n
                signal = []
                begin = time.perf_counter()
                timer = threading.Timer(reference * plan["offset"], lambda: signal.append(time.perf_counter()))
                timer.start()
                schedule(**schedule_args)
                torch.cuda.synchronize()
                timer.join()
                torch.distributed.barrier(device_ids=[torch.cuda.current_device()])
                rec.emit("fault", iteration=i, start_s=entry, timer_start_s=begin, injection_s=signal[0],
                         actual_offset_s=signal[0]-begin, prefix_microbatches=n,
                         reference_step_s=reference, victim=rec.rank in plan["victims"],
                         safe_point_s=time.perf_counter(), partial_samples=samples)
                raise _Finished

            fields["forward_backward_func"] = cut
        result = original_step(*bound.args, **bound.kwargs)
        if result[1] or (phase == "prefix" and i > 20):
            raise RuntimeError("skipped or unexpected native optimizer update")
        loss = result[0].get("lm loss")
        pending.update(iteration=i, samples=samples, loss=None if loss is None else float(loss.detach().item()))
        return result

    def log(*a, **kw):
        nonlocal previous
        result = original_log(*a, **kw)
        end = time.perf_counter()
        i = pending["iteration"]
        dur = end - previous
        lr = kw["learning_rate"] if "learning_rate" in kw else a[2]
        rec.emit("commit", **pending, start_s=previous, end_s=end, duration_s=dur, learning_rate=float(lr),
                 consumed=int(get_args().consumed_train_samples), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                 peak_reserved_bytes=torch.cuda.max_memory_reserved())
        previous = end
        if i in (20, 21):
            record_hbm(rec, "commit", i)
        torch.cuda.reset_peak_memory_stats()
        if i <= 20:
            durations.append(dur)
            if i == 20 and clock:
                store.set("reference", str(median(durations[3:])))
        elif i >= 24:
            durations.append(dur)
            if i >= 26:
                key = f"cut-{i}"
                if clock:
                    store.set(key, str(int(next_window(durations, True) is not None)))
                if int(store.get(key)):
                    raise _Finished
        return result

    setup["load_checkpoint"], check["save_checkpoint_and_time"] = load, save
    space["train_step"], space["training_log"] = step, log


def main(plan_path, phase, fingerprint):
    from config import ENV, ROOT, digest, read_json
    from entrypoint import Recorder
    from nfs import wait_files
    from shared_samples import SharedRows

    if not wait_files([plan_path]):
        raise FileNotFoundError(plan_path)
    plan = read_json(plan_path)
    if fingerprint != digest(plan) or any(os.getenv(k) != v for k, v in ENV.items()):
        raise ValueError("plan or container environment drift")
    if (os.getenv("NCCL_MAX_NCHANNELS") or os.getenv("NCCL_SHM_DISABLE") == "1"
            or any(os.getenv(k) == "32" for k in ("NCCL_MIN_NCHANNELS", "NCCL_MIN_P2P_NCHANNELS"))
            or any("expandable_segments:true" in os.getenv(k, "").replace(" ", "").lower()
                   for k in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_ALLOC_CONF"))):
        raise ValueError("unexpected communication or memory tuning")
    branch = plan["phases"][phase]
    rank = worker_rank(branch, int(os.environ["RANK"]))
    store = _control_store()
    if rank is None:
        store.get("finished")
        return
    world = len(branch["physical_ranks"])
    physical = branch["physical_ranks"][rank]
    device = int(os.environ["LOCAL_RANK"])
    host = os.environ["SLURMD_NODENAME"]
    if [host, device] != [plan["nodes"][physical // 8], physical % 8]:
        raise ValueError("native physical placement mismatch")
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world))
    folder = plan_path.parent / phase
    root = Path("/tmp") / f"native-{fingerprint[:12]}-{rank}"
    for var, name in (("TORCH_HOME", "torch"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                      ("TORCH_EXTENSIONS_DIR", "extensions"), ("TRITON_CACHE_DIR", "triton"),
                      ("HF_HOME", "hf"), ("XDG_CACHE_HOME", "xdg")):
        os.environ[var] = str(root / name)
    stream = (folder / "ranks" / f"rank-{rank}.log").open("x", buffering=1)
    os.dup2(stream.fileno(), 1)
    os.dup2(stream.fileno(), 2)
    rec = Recorder(folder / "events", rank, 0)
    rec.external_budget = 10 * 2**30
    rec.emit("identity", plan_sha256=fingerprint, physical_rank=physical, node=host,
             boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(), device=device)
    try:
        import torch
        from hbm_preflight import inspect_card

        probe = inspect_card(torch.cuda, device, 10 * 2**30)
        rec.emit("hbm_preflight", **probe)
        store.set(f"probe-{rank}", str(int(probe["blocked"])))
        if rank == 0:
            store.set("blocked", str(max(map(int, store.multi_get([f"probe-{r}" for r in range(world)])))))
        if int(store.get("blocked")):
            raise RuntimeError("native HBM admission failed")
        if phase != "prefix":
            base = Path(plan["checkpoint_path"])
            _, pp, tp = plan["rank_mapping"][rank]
            shard = base / f"iter_0000020/mp_rank_{tp:02d}_{pp:03d}/model_optim_rng.pt"
            if not wait_files([shard, base / "latest_checkpointed_iteration.txt"], readonly=True):
                raise FileNotFoundError(shard)
        script = str(ROOT / "pretrain_gpt.py")
        sys.argv = [script, *branch["argv"]]
        ns = runpy.run_path(script, run_name="native_ckpt_bootstrap")
        import megatron.training.training as training

        def build(builder):
            if not builder.is_built_on_rank():
                return None, None, None
            rows = SharedRows(Path(plan["samples"]), plan["cache_sha256"])
            return _Rows(builder, rows, plan["training"]["train_iters"] * plan["gbs"]), None, None

        ns["BlendedMegatronDatasetBuilder"].build = build
        _install(training, plan, phase, rec, store)
        try:
            runpy.run_path(script, run_name="__main__")
        except _Finished:
            torch.distributed.barrier(device_ids=[device])
            torch.distributed.destroy_process_group()
            if rank == 0:
                store.set("finished", "1")
            rec.emit("process_complete")
        else:
            raise RuntimeError("native training missed the registered cut")
    except BaseException as exc:
        rec.emit("error", message=repr(exc))
        raise


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
