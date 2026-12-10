"""Measured-cost semi-simulation, retaining unavailable results and causal timelines."""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict

from config import INTERVALS, SCHEMA_VERSION


def simulate(measurement: dict, interval_s: float, include_saves: bool = True) -> dict:
    """Project one repeat; never extrapolate an overlapping unmeasured recovery."""
    if not math.isfinite(interval_s) or interval_s <= 0:
        raise ValueError("interval must be finite and positive")
    m = measurement
    continuous = m["case_id"] == "continuous4"
    count = len(m["recoveries"])
    window = 5 * interval_s if continuous else interval_s
    result = dict(
        method=m["method"],
        model_name=m["model_name"],
        world_size=m["world_size"],
        case_id=m["case_id"],
        mode=m["mode"],
        repeat_id=m["repeat_id"],
        config_id=m["config_id"],
        interval_s=interval_s,
        window_s=window,
        accounting="with_checkpoint_saves" if include_saves else "document_formula",
        status=m["status"],
        samples_per_s=None,
        sequence_tokens_per_s=None,
        effective_tokens_per_s=None,
        parallel_identity=m.get("parallel_identity"),
        timeline=[],
    )
    if m["method"] == "chameleon" and interval_s not in m["applicable_intervals_s"]:
        result.update(status="missing_D_measurement", config_id=None)
        return result
    if m["mode"] != "formal" or m["status"] not in ("ok", "aborted"):
        result["status"] = "smoke_excluded" if m["mode"] != "formal" else m["status"]
        return result
    batch, seq = m["contract"]["gbs"], m["contract"]["seq_length"]
    total = 0
    tokens = 0.0
    indices = range(count + 1) if continuous or count == 0 else [1]
    for slot, stage_index in enumerate(indices):
        start = slot * interval_s
        recovery = m["recoveries"][stage_index - 1] if stage_index else None
        if recovery and recovery.get("aborted"):
            result["timeline"].append(dict(time_s=start, samples=total, effective_tokens=tokens, event="abort"))
            break
        stage = m["stages"][stage_index]
        tk = stage["t_s"]
        if tk is None or not math.isfinite(tk) or tk <= 0:
            result["status"] = "incomplete"
            return result
        save = stage.get("save_s")
        if include_saves and m["method"] in ("ckpt_restart", "resihp") and save is None:
            result["status"] = "incomplete"
            return result
        effective = tk + ((save or 0) / m["checkpoint_interval"] if include_saves else 0)
        pause = recovery["wall_s"] + recovery["rollback_s"] if recovery else 0.0
        if continuous and slot < 4 and pause > interval_s:
            result["status"] = "unmeasured_overlapping_faults"
            return result
        # A credited recovery commits at its observed boundary. Every subsequent
        # ordinary commit is one full effective step later, on this same clock.
        credit = recovery["recovery_credit_steps"] if recovery else 0
        first = pause if credit else pause + effective
        rate = stage.get("effective_tokens_per_sample")
        if rate is None:
            tokens = None
        if first <= interval_s:
            n = 1 + math.floor((interval_s - first) / effective)
            result["timeline"].append(
                dict(
                    time_s=start + first,
                    samples=total + batch,
                    event="commit",
                    count=n,
                    stride_s=effective,
                    batch=batch,
                    effective_tokens=tokens + batch * rate if tokens is not None else None,
                    effective_tokens_per_step=batch * rate if rate is not None else None,
                )
            )
            total += n * batch
            if tokens is not None:
                tokens += n * batch * rate
        result["timeline"].append(
            dict(time_s=start + interval_s, samples=total, effective_tokens=tokens, event="segment_end")
        )
    result["timeline"].append(dict(time_s=window, samples=total, effective_tokens=tokens, event="window_end"))
    result["samples_per_s"] = total / window
    result["sequence_tokens_per_s"] = total * seq / window
    result["effective_tokens_per_s"] = tokens / window if tokens is not None else None
    initial = m["stages"][0]
    t0 = initial["t_s"] + ((initial.get("save_s") or 0) / m["checkpoint_interval"] if include_saves else 0)
    result["prefault_throughput_ratio"] = result["samples_per_s"] / (batch / t0)
    return result


def paper_intervals(m):
    if m["model_name"] == "14b":
        if m["case_id"] == "continuous4":
            return INTERVALS[:-1]
        if m["case_id"] == "single_gpu":
            return INTERVALS
    return (1800,)


def measurement_key(m):
    return (
        m["method"],
        m["model_name"],
        m["world_size"],
        m["case_id"],
        m["mode"],
        json.dumps(m["parallel_identity"], sort_keys=True),
        m["repeat_id"],
    )


def measured_intervals(m):
    intervals = paper_intervals(m)
    if m["method"] == "chameleon":
        ds = m.get("applicable_intervals_s")
        if (
            not isinstance(ds, list)
            or not ds
            or any(type(d) is not int or d not in intervals for d in ds)
            or len(ds) != len(set(ds))
        ):
            raise ValueError("invalid Chameleon applicable_intervals_s")
        intervals = ds
    elif "applicable_intervals_s" in m:
        raise ValueError("only Chameleon has D-specific measurements")
    return intervals


def index_measurements(measurements):
    """One observation per method/layout/repeat/D. Used on import and on read."""
    index = defaultdict(dict)
    for m in measurements:
        if m.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("measurement schema v2 required")
        slots = index[measurement_key(m)]
        for delta in measured_intervals(m):
            if delta in slots:
                raise ValueError("duplicate measurement for repeat/layout/interval")
            slots[delta] = m
    return index


def sweep(measurements: list[dict]) -> tuple[list[dict], list[dict]]:
    """Project each independently identified repeat before aggregating."""
    rows, groups = [], defaultdict(list)
    for identity, slots in sorted(index_measurements(measurements).items()):
        exemplar = slots[min(slots)]
        for delta in paper_intervals(exemplar):
            m = slots.get(delta, exemplar)
            for saves in (False, True):
                row = simulate(m, delta, saves)
                rows.append(row)
                groups[(identity[:-1], delta, row["accounting"])].append(row)
    summary = []
    for (identity, delta, accounting), group in groups.items():
        row = dict(
            zip(("method", "model_name", "world_size", "case_id", "mode", "parallel_identity"), identity),
            interval_s=delta,
            accounting=accounting,
            statuses=[r["status"] for r in group],
            attempted=sum(r["status"] != "missing_D_measurement" for r in group),
            n=sum(r["samples_per_s"] is not None for r in group),
        )
        for metric in (
            "samples_per_s",
            "effective_tokens_per_s",
            "sequence_tokens_per_s",
            "prefault_throughput_ratio",
        ):
            values = [r[metric] for r in group if r.get(metric) is not None]
            row["mean_" + metric] = statistics.mean(values) if values else None
            row["std_" + metric] = statistics.stdev(values) if len(values) > 1 else None
        summary.append(row)
    return rows, summary
