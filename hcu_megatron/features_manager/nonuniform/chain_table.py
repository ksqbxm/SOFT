"""Install the exact T3 path once, separately observing the bounded online choice."""
import json
import os
import subprocess
import sys
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import torch.distributed as dist
from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout, migration_is_feasible
from megatron.core.nonuniform_parallel_migration import param_schema_digest
from megatron.core.nonuniform_parallel_recovery_policy import RecoveryAction, RecoveryDecision
from megatron.core.recovery_decision.stack import _model_fingerprint

from experiments.e2e_eval.config import DENSE_GPT, chain_hbm_profile, digest, read_json, write_json

# The subprocess owns no device or process group. Keep the logical training
# ranks fixed even when c10d WORLD compacts the backend ranks after each fault.
_worker = None
_control = None
_timed_coordinator = False
_parking = None
_last_fault = 0


def validate_table(table, initial, args, faults, capacity):
    """Reject a stale calibration, source, schedule or unsafe path before t0."""
    library = getattr(args, "recovery_calibration_data", None)
    if (table["initial_layout"] != initial.to_dict() or table["mtti_s"] != args.recovery_mtti_seconds
            or table.get("recovery_margin_bytes") != 2**30 or not table.get("recovery_limit_bytes")
            or table["budget_gib"] != 30.6 or table["gbs"] != args.global_batch_size
            or table["model_fingerprint"] != _model_fingerprint(args)
            or table["calibration_digest"] != (digest(library) if library else None)
            or not table["events"] or len(table["events"]) != len(faults)):
        raise ValueError("T3 table and live model, calibration or schedule disagree")
    external = table.get("recovery_external_bytes", 0)
    profile = chain_hbm_profile(table["world_size"]) if table.get("tp") == 4 or table.get("fault_stream_version") == 5 else None
    if profile and (table.get("recovery_profile") != profile or external != profile["reserve_bytes"]
            or table["recovery_limit_bytes"] != table["hardware_bytes"] - table["recovery_margin_bytes"] - external):
        raise ValueError("stale T3 recovery memory budget")
    limit = min(capacity - table["recovery_margin_bytes"] - external, table["recovery_limit_bytes"])
    source = initial
    choices = {}
    for i, (row, fault) in enumerate(zip(table["events"], faults), 1):
        failed = frozenset(fault.kill_ranks)
        previous = frozenset(source.active_ranks)
        victims = previous & failed
        if (not row["feasible"] or row["fault_index"] != i or set(row["failed_ranks"]) != failed
                or sorted(victims) != row["active_victims"] or 0 in failed
                or not row["headroom_gib"] >= 1 or not 0 < row["predicted_recovery_peak_bytes"] <= limit):
            raise ValueError(f"invalid or unsafe T3 event {i}")
        target = NonuniformParallelLayout.from_dict(row["layout"])
        active = frozenset(target.active_ranks)
        if (target.to_dict() != row["layout"] or target.num_layers != source.num_layers
                or target.total_num_microbatches != source.total_num_microbatches
                or not active <= (previous - victims) or sorted(active) != row["active_ranks"]
                or (not victims and source.to_dict() != row["layout"])
                or not migration_is_feasible(source, previous - active)):
            raise ValueError(f"invalid T3 physical target or missing donor at fault {i}")
        if victims:
            choices[victims] = (i, source, target)
        source = target
    return choices, min(source.active_ranks)


def install(args, layout, faults, schema, capacity, hbm):
    """Initialize the observer on a rank that remains live to the end of this path."""
    global _control, _worker, _timed_coordinator, _parking, _last_fault
    path = Path(os.environ["SOFT_CHAIN_TABLE"])
    table = read_json(path)
    if table.get("model") in DENSE_GPT and table["param_schema_digest"] != param_schema_digest(schema):
        raise ValueError("Dense GPT live parameter schema differs from the offline T3 migration plan")
    args._chain_targets, coordinator = validate_table(table, layout, args, faults, capacity)
    _control = dist.PrefixStore("nu-chain/", dist.distributed_c10d._get_default_store())
    _parking, _last_fault = None, 0
    if table.get("allow_node0_idle") and coordinator != 0:
        index = next(row["fault_index"] for row in table["events"] if 0 not in row["active_ranks"])
        _parking = (path.parent / "measurements/control_plane.json", index, coordinator, len(faults))
    if args.rank != coordinator:
        return
    # T5 replays a verified table with no online prediction. The coordinator
    # still owns the completion signal if the rank-zero controller is parked.
    _timed_coordinator = bool(table.get("interval_s"))
    if _timed_coordinator:
        return
    fields = ("num_layers hidden_size num_attention_heads num_query_groups ffn_hidden_size kv_channels "
              "padded_vocab_size qk_layernorm normalization position_embedding_type max_position_embeddings swiglu "
              "seq_length decoder_seq_length global_batch_size micro_batch_size "
              "recompute_granularity sequence_parallel use_flash_attn fp32_residual_connection bf16 fp16 "
              "timing_log_level overlap_grad_reduce recovery_mtti_seconds").split()
    job = dict(table=table, args={k: getattr(args, k) for k in fields if hasattr(args, k)}, hbm=hbm,
               library=getattr(args, "recovery_calibration_data", None) or {},
               schema=[[asdict(k), asdict(v)] for k, v in schema.items()], out=str(path.parent / "online"))
    _worker = subprocess.Popen(
        [sys.executable, "-B", "-m", "experiments.e2e_eval.planner_cpu.recovery_decision.online"],
        env=dict(os.environ, ROCR_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="",
                 OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
        close_fds=True, stdin=subprocess.PIPE, text=True, encoding="utf-8")
    _worker.stdin.write(json.dumps(job) + "\n")
    _worker.stdin.flush()


def _notify(index):
    global _last_fault
    if index:
        _last_fault = index
    if _worker is not None:
        _worker.stdin.write(f"{index}\n")
        _worker.stdin.flush()


def record_chain_idle(fault_index):
    """Record the no-op for an event whose positions are already inactive."""
    _notify(fault_index)


def park_chain_controller():
    """Keep the node-zero agent alive even if all its training workers retire."""
    # Keep a long blocking wait off the old communicators' store connection.
    store = _control.clone()
    if _parking:
        if _last_fault != _parking[1]:
            raise RuntimeError("rank zero left training at an unexpected fault")
        store.set("parked", str(os.getpid()))
    store.wait(["complete"], timedelta(hours=8))
    if _parking:
        store.set("released", str(os.getpid()))


def _release_controller():
    """Request a final response from the parked worker, outside all measurement windows."""
    _control.set("complete", "1")
    if not _parking or sys.exc_info()[0] is not None:
        return
    path, index, coordinator, expected = _parking
    if os.environ.get("SOFT_KILL_PLAN"):
        # A certified miss may stop before parking, or after a checked prefix.
        # A successful chain still validates all events in the host report.
        if _last_fault < index:
            return
        expected = _last_fault
    _control.wait(["parked", "released"], timedelta(seconds=20))
    pid = int(_control.get("parked"))
    if int(_control.get("released")) != pid or _last_fault != expected:
        raise RuntimeError("incomplete rank-zero control-plane handshake")
    write_json(path, dict(status="ok", rank=0, pid=pid, parked_after_fault=index,
                          coordinator=coordinator, completed_faults=_last_fault), fsync=True)


def finish_chain_shadow():
    """Drain remaining CPU comparisons outside the measured chain, then release rank zero."""
    global _worker
    if _timed_coordinator:
        _release_controller()
        return
    if _worker is not None:
        try:
            _notify(0)
            _worker.stdin.close()
            if _worker.wait(timeout=60):
                raise RuntimeError("CPU chain observer failed")
        finally:
            if _worker.poll() is None:
                _worker.kill()
                _worker.wait()
            _worker = None
            _release_controller()


def lookup(source, failed, args, store):
    """Check live membership and unanimous table selection before old WORLD teardown."""
    failed = frozenset(failed)
    index, expected, target = args._chain_targets[failed]
    members = sorted(set(source.active_ranks) - failed)
    # PrefixStore is scoped to this epoch. Include retiring ranks in agreement.
    value = digest([index, source.to_dict(), target.to_dict()])
    store.set(f"choice/{args.rank}", value if source.to_dict() == expected.to_dict() else "invalid")
    if args.rank == members[0]:
        ok = all(store.get(f"choice/{rank}").decode() == value for rank in members)
        store.set("confirmed", "1" if ok else "0")
    if store.get("confirmed") != b"1":
        raise RuntimeError(f"T3 decision/source disagreement at fault {index}")
    _notify(index)
    retired = tuple(sorted({r.replica_id for r in source.replicas} - {r.replica_id for r in target.replicas}))
    # RECONFIGURE already includes the no-rebuild retirement path and handles mixed node failures.
    return RecoveryDecision(RecoveryAction.RECONFIGURE, source, target, failed, retired, f"T3 table event {index}")
