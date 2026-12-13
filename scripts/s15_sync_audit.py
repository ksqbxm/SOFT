"""Replay the 73e562e 32-card no-fault S15 capture on CPU without extracting it."""
import argparse
import json
import re
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "Megatron-LM")]

from megatron.core.nonuniform_parallel import (IntervalShardPlan,
                                               NonuniformParallelRuntime)
from megatron.core.nonuniform_parallel_layout import (
    NonuniformParallelLayout, semantic_id_for_dense_gpt_parameter_name)

from experiments.e2e_eval.config import MODELS, layout

# Logical 8b element counts, before TP4 slicing. All captured main gradients are FP32.
ELEMENTS = {
    "input_layernorm.weight": 4096,
    "pre_mlp_layernorm.weight": 4096,
    "self_attention.k_layernorm.weight": 128,
    "self_attention.q_layernorm.weight": 128,
    "self_attention.linear_proj.weight": 4096 * 4096,
    "self_attention.linear_qkv.weight": 4096 * (4096 + 2 * 8 * 128),
    "mlp.linear_fc1.weight": 4096 * 2 * 12288,
    "mlp.linear_fc2.weight": 12288 * 4096,
}


def replay(topology, rank, log, cap):
    """Recreate FP32 operands from each leader's DDP listing, then run the real packer."""
    metadata = topology.metadata_for_rank(rank)
    runtime = NonuniformParallelRuntime(topology, metadata, None, None, None)
    runtime._exchange_window_cap_bytes = cap * 2**20
    runtime._exchange_ring_depth = 2
    tp_rank = metadata.stage_rank.tp_rank
    buckets = []
    for line in log.splitlines():
        match = re.search(r"Params for bucket (\d+) \((\d+) elements", line)
        if match:
            buckets.append(int(match[2]))
        if "(param.main_grad.dtype=" not in line:
            continue
        if "param.main_grad.dtype=torch.float32)" not in line:
            raise ValueError("expected FP32 gradients")
        sid = semantic_id_for_dense_gpt_parameter_name(
            line.split()[0], decoder_layer_offset=metadata.layer_start)
        n = ELEMENTS[sid.parameter_path] if sid.component == "decoder" else (
            4096 if sid.component == "final_norm" else 152064 * 4096)
        replicated = n <= 4096
        local = n if replicated else n // 4
        buckets[-1] -= local
        plan = IntervalShardPlan(
            sid, runtime._sync_interval_idx_for_semantic_id(sid), (n,), torch.float32,
            None if replicated else 0, 1, 4, 4, tp_rank, bucket_id=len(buckets)-1)
        # Only element counts and partitioned vs replicated matter for this
        # uniform layout. No tensor reshaping or collective is executed.
        runtime._plan_to_param[plan] = torch.empty(local, device="meta")
    if not buckets or any(buckets):
        raise ValueError(f"rank {rank}: shape reconstruction differs from DDP bucket sizes")
    runtime._ordered_sync_plans = tuple(sorted(runtime._plan_to_param, key=runtime._collective_order_key))
    runtime._build_grad_exchange_schedule()
    windows = []
    for w in runtime._grad_exchange_windows:
        if w.aux_numel:
            raise ValueError("unexpected sequence-parallel operand")
        broadcasts = [p.logical_shape[0]*4 for p in w.plans if p.partition_dim is None]
        windows.append(dict(window_id=w.window_id, plans=len(w.plans), local_bytes=w.slot_numel*4,
                            ar_bytes=[r.numel*4 for r in w.ar_runs if r.numel],
                            broadcast_bytes=broadcasts, buckets=sorted({p.bucket_id for p in w.plans})))
    slots = sum(max(w["local_bytes"] for w in windows[i::2]) for i in range(2))
    return dict(ddp_buckets=len(buckets), slots_bytes=slots, windows=windows)


def sync_union_ms(windows):
    """Only for one DDP bucket, where all windows have the same ready event."""
    intervals = sorted((w["exposed_tail_us"] - w["duration_us"], w["exposed_tail_us"])
                       for w in windows)
    end = total = 0
    for start, stop in intervals:
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total / 1000


def step(rows, schedule):
    expected = schedule["windows"]
    services = [r for r in rows if r["kind"] == "stage_service"]
    def phase(name):
        ordered = sorted((r for r in services if r["phase"] == name), key=lambda r: r["microbatch"])
        if [r["microbatch"] for r in ordered] != list(range(16)):
            raise ValueError("missing or duplicate microbatch")
        return [r["duration_us"]/1000 for r in ordered]
    fwd, bwd = phase("fwd"), phase("bwd")
    sync = [r for r in rows if r["kind"] == "sync_window"]
    if [(r["window_id"], r["plan_count"]) for r in sync] != [(w["window_id"], w["plans"]) for w in expected]:
        raise ValueError("observed gradient windows differ from replay")
    record, = (r for r in rows if r["kind"] == "step")
    p2p = [r for r in rows if r["kind"] == "reshard_window"]
    # The sink counts opened reshard windows, including those without an end event.
    if (len(services), len(sync), len(p2p) + record["dropped_incomplete"]) != (
            record["stage_pairs"], record["sync_windows"], record["reshard_windows"]):
        raise ValueError("step counters differ from records")
    extra = dict(sync_union_ms=sync_union_ms(sync)) if schedule["ddp_buckets"] == 1 else {}
    return dict(**extra, fwd_mean_ms=mean(fwd), bwd_first15_ms=mean(bwd[:-1]), bwd_last_ms=bwd[-1],
                bwd_extra_ms=bwd[-1]-mean(bwd[:-1]), bwd_sum_ms=sum(bwd),
                sync_sum_ms=sum(r["duration_us"] for r in sync)/1000,
                max_tail_ms=max(r["exposed_tail_us"] for r in sync)/1000,
                tail_sum_ms=sum(r["exposed_tail_us"] for r in sync)/1000,
                profile_wall_ms=record["wall_us"]/1000,
                reshard_complete=len(p2p), dropped=record["dropped_incomplete"])


def totals(plans):
    ar = bcast = 0
    for roles in plans.values():
        for name, n in (("leader", 1), ("peer", 3)):
            ar += n * sum(len(w["ar_bytes"]) for w in roles[name]["windows"])
        bcast += 2 * sum(len(w["broadcast_bytes"]) for w in roles["leader"]["windows"])
    return dict(two_rank_ar=ar, four_rank_broadcast=bcast, unique_collectives=ar+bcast)


def audit(path):
    logs, profiles = {}, {}
    with tarfile.open(path) as bundle:
        for item in bundle:
            match = re.search(r"/(nu_profile_rank(\d+)\.jsonl|rank-(\d+)\.log)$", item.name)
            if not match or not item.isfile():
                continue
            rank = int(match[2] or match[3])
            dest = profiles if match[2] else logs
            if rank in dest:
                raise ValueError("mixed or duplicate rank files")
            dest[rank] = bundle.extractfile(item).read().decode("utf8", errors="replace")
    if set(logs) != set(range(32)) or set(profiles) != set(logs):
        raise ValueError("expected 32 profiles and 32 logs")
    for flag, value in (("sequence_parallel", "False"), ("nonuniform_parallel_exchange_window_cap_mb", 512),
                        ("nonuniform_parallel_exchange_ring_depth", 2), ("timing_log_level", 2)):
        if not re.search(rf"(?m)^\s*{flag}\s+\.+ {value}\s*$", logs[0]):
            raise ValueError(f"unexpected capture setting: {flag}")
    raw = layout(MODELS["8b"], 32, ranges=[[9*i, 9*(i+1)] for i in range(4)])
    topology = NonuniformParallelLayout.from_dict(raw).build_topology(untied_embeddings=True)
    result = {}
    for cap in (512, 768, 1024):
        plans = {}
        for rank in range(32):
            stage = rank // 4 % 4
            role = "peer" if rank % 4 else "leader"
            model = replay(topology, rank, logs[rank - rank % 4], cap)
            if plans.setdefault(stage, {}).setdefault(role, model) != model:
                raise ValueError("inconsistent schedules for equivalent ranks")
        result[cap] = dict(stages=plans, **totals(plans))
    samples = defaultdict(list)
    for rank, text in sorted(profiles.items()):
        by_step = defaultdict(list)
        stage = rank // 4 % 4
        for line in text.splitlines():
            row = json.loads(line)
            if (row["rank"], row["stage_id"], row["tp"], row["layer_start"], row["layer_end"],
                row["num_microbatches"]) != (rank, stage, 4, 9*stage, 9*(stage+1), 16):
                raise ValueError("unexpected profile context")
            by_step[row["iter"]].append(row)
        if set(by_step) != {2, 3, 4}:
            raise ValueError("expected profile iterations 2 to 4")
        schedule = result[512]["stages"][stage]["peer" if rank % 4 else "leader"]
        for iteration, rows in by_step.items():
            samples[stage].append(dict(rank=rank, iteration=iteration, **step(rows, schedule)))
    means = {stage: {k: mean(row[k] for row in group) for k in group[0] if k.endswith("_ms")}
             for stage, group in samples.items()}
    return dict(stage_means=means, observations=samples, replay_by_logical_cap_mib=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(audit(parser.parse_args().archive), indent=2, allow_nan=False))
