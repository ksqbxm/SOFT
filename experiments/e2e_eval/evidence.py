"""Validation at the experiment evidence boundary. Times are in seconds unless named ns."""

from __future__ import annotations

import math
import re

from config import digest, fault_ranks, weak_trace


def uint(value):
    return type(value) is int and value >= 0


def seconds(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def rank_list(value):
    return isinstance(value, list) and all(map(uint, value)) and len(set(value)) == len(value)


def active_after(previous, killed, active, *, aborted=False):
    if not rank_list(active) or not set(active) <= set(previous) - set(killed) or (not active) != aborted:
        raise ValueError("invalid active_ranks after physical fault")
    return set(active)


def validate_continuous_policies(m):
    """Bind each exported rank sequence to its physical trajectory before indexing it."""
    by_fingerprint = m.get("continuous_policies", {})
    if not isinstance(by_fingerprint, dict):
        raise ValueError("continuous_policies must map trajectory fingerprints to policies")
    policies = list(by_fingerprint.items())
    if "continuous_policy" in m:
        policies.append((None, m["continuous_policy"]))
    if not policies:
        return
    world = m["world_size"]
    traces = [m["contract"]["continuous_trace"]]
    if m["model_name"] == "8b":
        traces.append(weak_trace(fault_ranks(world)))
    by_hash = {digest(trace): trace for trace in traces}
    for key, policy in policies:
        if not isinstance(policy, dict) or policy.get("rule") not in ("rank_trace", "all_survivors"):
            raise ValueError("unknown continuous policy rule")
        fingerprint = policy.get("trace_hash", key)
        if key is not None and (key not in by_hash or key != fingerprint):
            raise ValueError("continuous policy map key differs from trajectory fingerprint")
        if policy["rule"] == "all_survivors":
            if m["case_id"] == "single_gpu" and m["status"] in ("ok", "aborted"):
                if not m.get("recoveries"):
                    raise ValueError("missing single fault for all-survivors rule")
                first = m["recoveries"][0]
                if not rank_list(first["active_ranks"]) or set(first["active_ranks"]) != set(range(world)) - set(first["failed_ranks"]):
                    raise ValueError("single fault contradicts all-survivors rule")
            continue
        trace = by_hash.get(fingerprint) if isinstance(fingerprint, str) else None
        after = policy.get("active_after")
        if trace is None or not isinstance(after, list) or len(after) != len(trace):
            raise ValueError("rank_trace fingerprint or active_after length differs from trajectory")
        active = set(range(world))
        for i, (event, ranks) in enumerate(zip(trace, after)):
            killed = event["kill_ranks"]
            previous = active
            active = active_after(previous, killed, ranks, aborted=not ranks)
            if previous.isdisjoint(killed) and active != previous:
                raise ValueError("rank_trace changes active ranks on an idle target")
            if i == 0 and m["case_id"] == "single_gpu" and m["status"] in ("ok", "aborted") and m.get("recoveries"):
                observed = m["recoveries"][0]
                if killed == observed["failed_ranks"] and (not rank_list(observed["active_ranks"])
                                                          or active != set(observed["active_ranks"])):
                    raise ValueError("rank_trace active_after contradicts the observed first fault")


def witnesses(value):
    return isinstance(value, list) and all(
        isinstance(s, list)
        and len(s) == 3
        and uint(s[0])
        and uint(s[1])
        and s[1] <= 2048
        and isinstance(s[2], str)
        and re.fullmatch("[0-9a-f]{64}", s[2])
        for s in value
    )


def boolean(value):
    return type(value) is bool


def string(value):
    return isinstance(value, str) and bool(value)


def workload_evidence(identity):
    """Comparable input/model witnesses. Runtime provenance can differ by method."""
    keys = ("input_sha256", "effective_model", "sample_anchors")
    fields(identity, {k: lambda x: isinstance(x, dict) and bool(x) for k in keys})
    return {k: identity[k] for k in keys}


def formal_window(rows, policy):
    """Return the ordinary steps selected by the formal workload contract."""
    sample = rows[policy["skip"]:][-policy["take_last"]:]
    return sample if len(sample) >= policy["minimum"] else []


BASE = dict(attempt=uint, rank=uint, sequence=uint, clock_id=string, monotonic_ns=uint, wall_ns=uint)
STEP = dict(iteration=uint, duration_s=seconds, skipped=boolean, recovery=boolean)
EVENTS = {
    "runtime": dict(physical_rank=uint, local_device=uint, memory_bytes=uint),
    "train_ready": dict(iteration=uint, consumed_samples=uint),
    "step_start": dict(iteration=uint),
    "step_end": STEP,
    "commit": dict(**STEP, commit_interval_s=seconds, consumed_samples=uint, peak_allocated_bytes=uint, samples=witnesses),
    "fault_start": dict(iteration=uint, event_id=uint),
    "victim_exit": dict(event_id=uint, physical_rank=uint),
    "no_active_target": dict(iteration=uint, event_id=uint),
    "recovery_commit": dict(iteration=uint, valid=boolean),
    "checkpoint_start": dict(iteration=uint),
    "checkpoint_end": dict(iteration=uint, duration_s=seconds),
    "load_start": {},
    "load_end": dict(duration_s=seconds),
    "recovery_setup_start": dict(iteration=uint),
    "recovery_group_identity": dict(iteration=uint, namespace=string, logical_members=rank_list, backend_members=rank_list,
                                    pg_name=string, group_rank=uint, origin=string, pid=uint),
    "recovery_ddp_memory": dict(iteration=uint, phase=string, allocated=uint, reserved=uint, ddp1_grad_bytes=uint),
    "recovery_hbm": dict(iteration=uint, phase=string, pid=uint, allocated_bytes=uint, reserved_bytes=uint,
                         free_bytes=uint, capacity_bytes=uint, outside_allocator_bytes=uint),
    "split_policy": dict(disabled=lambda x: x in ("0", "1"), world_bound=boolean, split_calls=uint),
    "recovery_install": dict(iteration=uint, prebound=boolean, num_params=lambda n: uint(n) and n > 0,
                             pre_peak_allocated_bytes=uint, pre_peak_reserved_bytes=uint,
                             peak_allocated_bytes=uint, peak_reserved_bytes=uint,
                             post_peak_allocated_bytes=uint, post_peak_reserved_bytes=uint),
    "recovery_waves": dict(iteration=uint, phase=lambda x: x in ("donor", "intra"), drained_waves=uint,
                           max_staging_bytes=uint, reused_self_bytes=uint, retire_source=boolean,
                           remaining_source_keys=uint),
    "preconnect_plan": dict(iteration=uint, edge_count=uint),
    "preconnect_edge": dict(iteration=uint, round=uint, source=uint, target=uint,
                            start_ns=uint, end_ns=uint, start_wall_ns=uint),
    "recovery_diagnostic_span": dict(iteration=uint, name=string, start_ns=uint, end_ns=uint, pid=uint),
    "transfer_end": dict(iteration=uint, duration_s=seconds),
    "training_groups_end": dict(iteration=uint, duration_s=seconds),
    "recovery_setup_end": dict(iteration=uint, duration_s=seconds),
    "process_complete": {},
    "error": dict(status=string, message=lambda x: isinstance(x, str)),
}


def fields(row, rules):
    if not isinstance(row, dict):
        raise ValueError("expected an evidence object")
    for name, valid in rules.items():
        if not valid(row.get(name)):
            raise ValueError(f"missing or invalid {name}")


def validate_event(row, attempt, rank):
    if not isinstance(row, dict) or not isinstance(row.get("event"), str) or row["event"] not in EVENTS:
        raise ValueError("unknown event")
    fields(row, BASE)
    fields(row, EVENTS[row["event"]])
    if (row["attempt"], row["rank"]) != (attempt, rank):
        raise ValueError("attempt/rank differ from log path")


def net_pause(wall, credit, step_time):
    """Net recovery loss for the cost table; wall time controls actual credits."""
    return max(0.0, wall - credit * step_time)
