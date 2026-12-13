"""Compare timer-free SOFT production and pinned runs without changing commit clocks."""
import json
from pathlib import Path

from experiments.e2e_eval.config import read_json


def _one(items, event, rank):
    rows = [row for row in items if row["event"] == event and row["observer_rank"] == rank]
    if len(rows) != 1:
        raise ValueError(f"expected one {event} on rank {rank}")
    return rows[0]


def phases(rec, native, trace):
    """Partition the original timing rank's fault-to-credit interval. Never sum concurrent spans."""
    rank = rec["timing_rank"]
    timing = _one(native, "recovery_decision_timing", rank)
    abort = _one(native, "recovery_abort_join", rank)
    rows = [r for r in trace if r["attempt"] == 0 and r["rank"] == rank]

    def stamp(name, step):
        row, = [r for r in rows if r["event"] == name and r.get("iteration") == step]
        return row["monotonic_ns"]

    i = rec["iteration"]
    start = stamp("fault_start", i)
    end = stamp("recovery_commit", i + 1)
    group, = [r for r in rows if r["event"] == "training_groups_end" and r["iteration"] == i]
    group_end = group["monotonic_ns"]
    group_start = group_end - round(group["duration_s"] * 1e9)
    spans = [
        ("detect", start, stamp("recovery_setup_start", i)),
        ("decision", timing["decision_start_ns"], timing["decision_end_ns"]),
        ("world", timing["world_start_ns"], timing["world_end_ns"]),
        ("groups", group_start, abort["start_ns"]),
        ("abort_join", abort["start_ns"], abort["end_ns"]),
        ("groups", abort["end_ns"], group_end),
    ]
    for r in rows:
        if r["event"] == "transfer_end" and r["iteration"] == i and r.get("local_work", True):
            right = r["monotonic_ns"]
            spans.append(("transfer", right - round(r["duration_s"] * 1e9), right))
    step_start = stamp("step_start", i + 1)
    step_end = stamp("step_end", i + 1)
    spans.extend([("step", step_start, step_end), ("step_to_commit", step_end, end)])
    totals = dict(transfer=0, other=0)
    cursor = start
    for key, left, right in sorted(spans, key=lambda item: item[1]):
        if not start <= left <= right <= end:
            raise ValueError(f"invalid {key} clock")
        # Transfer handles can overlap one another. Only count time outside earlier work.
        if key != "transfer" and left < cursor:
            raise ValueError(f"unexpected overlap at {key}")
        totals["other"] += max(left - cursor, 0)
        totals[key] = totals.get(key, 0) + max(0, right - max(left, cursor))
        cursor = max(cursor, right)
    if sum(totals.values()) != end - start or abs((end - start) / 1e9 - rec["wall_s"]) > 1e-9:
        raise ValueError("recovery phase sum differs from measured wall")
    return {k: v / 1e9 for k, v in totals.items()}


def summarize(run: Path, baseline_s=None):
    spec = read_json(run / "spec.json")
    measured = read_json(run / "measurements/measurements.json")
    if (measured["status"] != "ok" or measured["config_id"] != spec["config_id"]
            or measured["kind"] != "resihp_comparison"):
        raise ValueError("incomplete or mismatched comparison")
    stage = measured["stages"][-1]
    step = stage["t_s"]
    pin = spec.get("pin_resihp")
    world = spec["world_size"]
    result = dict(config_id=spec["config_id"], workload_id=spec["workload_id"], world=world,
                  overlap=spec["comparison_overlap"], pin=pin, holdout=bool(pin),
                  window=stage["window_iterations"], step_s=step, samples_per_s=spec["gbs"] / step,
                  stage_peak_bytes=stage["peak_allocated_bytes"])
    if spec["case_id"] == "no_fault":
        return result
    rec, = measured["recoveries"]
    native = measured["native"]["events"]
    if pin:
        pred = _one(native, "diagnostic_layout_pin", 0)
        if pred["pin_resihp"] != pin:
            raise ValueError("wrong pin selected")
        split = {"equal": [16, 16], "optimal": pred["optimal_microbatches"], "top1": [15, 17]}[pin]
        if pred["microbatches"] != split or rec["idle_ranks"] != ([] if pin == "top1" else [15]):
            raise ValueError("pin split or idle rank mismatch")
    else:
        pred = _one(native, "recovery_search", 0)["selected"]
    replicas = pred["target"]["replicas"]
    ranks = sorted(r for rep in replicas for s in rep["stages"] for r in s["ranks"])
    if (rec["recovery_credit_steps"] != 1 or sorted(rec["active_ranks"]) != ranks
            or [r["num_microbatches"] for r in replicas] != pred["microbatches"]
            or abs(pred["MTTI"] - spec["recovery_mtti_seconds"]) > 1e-8):
        raise ValueError("prediction and verified recovery disagree")
    with (run / "measurements/events.jsonl").open(encoding="utf-8") as stream:
        breakdown = phases(rec, native, map(json.loads, stream))
    rebuilt = {r["observer_rank"] for r in native if r["event"] == "damaged_state_ready"}
    released = [r for r in native if r["event"] == "recovery_state_release"]
    if (sorted(r["observer_rank"] for r in released) != sorted(rebuilt)
            or (pin and rebuilt != {r for r in ranks if r < 16})
            or any(r["rank"] != r["observer_rank"] or r["iteration"] != rec["iteration"] + 1
                   for r in released)):
        raise ValueError("missing or contradictory release evidence for rebuilt ranks")
    old = {r["rank"]: sum(r["live_old_only_storage_bytes"].values()) for r in released}
    peak = rec["recovery_peak_bytes"]
    if not peak:
        raise ValueError("missing cross-rank recovery peak through the first ordinary step")
    result.update(
        prediction=pred, idle_ranks=rec["idle_ranks"], timing_rank=rec["timing_rank"],
        live_old_only_bytes_by_rank=old, released_all=not any(old.values()) if old else None,
        recovery_credit_steps=rec["recovery_credit_steps"], first_ordinary_step_s=rec.get("first_ordinary_step_s"),
        wall_s=rec["wall_s"], net_s=rec["net_s"], phases_s=breakdown, peak_bytes=peak,
        step_error_pct=100 * (pred["predicted_step_s"] / step - 1),
        q_error_pct=100 * (pred["Q"] / result["samples_per_s"] - 1),
        peak_error_pct=100 * (pred["predicted_peak_bytes"] / peak - 1),
        r_error_pct=100 * (pred["R"] / rec["net_s"] - 1) if rec["net_s"] else None,
    )
    if world == 32:
        ratio = step / baseline_s if baseline_s else None
        result.update(baseline_s=baseline_s, slowdown=ratio, wall_pass=rec["wall_s"] <= 19.3,
                      net_pass=rec["net_s"] <= 15.89 if rec["net_s"] is not None else None,
                      slowdown_pass=ratio <= 1.20 if ratio is not None else None)
    return result
