"""Validation at the experiment evidence boundary. Times are in seconds unless named ns."""

from __future__ import annotations

import math
import re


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
