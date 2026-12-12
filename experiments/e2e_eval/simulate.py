"""Measured-cost semi-simulation, retaining unavailable results and causal timelines."""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict

from config import (ATOMIC, ATOMIC_VERSION, INTERVALS, PAPER_CKPT_INTERVAL,
                    SCHEMA_VERSION, actual_intervals, digest)
from evidence import workload_evidence


def checkpoint_period(save_s, reference_step_s, delta_s):
    """Young interval in steps; save and fault intervals are measured in seconds."""
    if any(v is None or not math.isfinite(v) or v <= 0 for v in (save_s, reference_step_s, delta_s)):
        raise ValueError("missing_resihp_measurement")
    return max(1.0, math.sqrt(2 * save_s * delta_s) / reference_step_s)


def simulate(measurement: dict, interval_s: float, include_saves: bool = True, *, appendix: bool = False) -> dict:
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
        timeline=[], segments=[],
    )
    if (m["method"] == "chameleon" or "applicable_intervals_s" in m
            or (m["method"] == "soft" and m.get("recovery_mtti_seconds") and m["case_id"] != "no_fault")):
        if interval_s not in measured_intervals(m):
            result.update(status="missing_D_measurement", config_id=None)
            return result
    if m["mode"] not in ("formal", ATOMIC) or m["status"] not in ("ok", "aborted"):
        result["status"] = "smoke_excluded" if m["mode"] not in ("formal", ATOMIC) else m["status"]
        return result
    batch, seq = m["contract"]["gbs"], m["contract"]["seq_length"]
    period = m["checkpoint_interval"]
    if m["method"] == "ckpt_restart":
        if appendix:
            period = PAPER_CKPT_INTERVAL
        elif m.get("producer") != "resihp":
            result.update(status="missing_resihp_measurement")
            return result
        else:
            try:
                period = checkpoint_period(m["stages"][0].get("save_s"), m["stages"][0]["t_s"], interval_s)
            except ValueError:
                result.update(status="missing_resihp_measurement")
                return result
    result["projection_checkpoint_interval"] = period
    total = 0
    tokens = 0.0
    indices = range(count + 1) if continuous or count == 0 else [1]
    for slot, stage_index in enumerate(indices):
        start = slot * interval_s
        recovery = m["recoveries"][stage_index - 1] if stage_index else None
        alive = set(range(m["world_size"]))
        for rec in m["recoveries"][:stage_index]:
            if "failed_ranks" not in rec:
                alive = None
                break
            alive.difference_update(rec["failed_ranks"])
        active = (
            m["world_size"]
            if not recovery
            else len(recovery["active_ranks"])
            if recovery.get("active_ranks") is not None
            else None
        )
        segment = dict(
            stage=stage_index,
            start_s=start,
            end_s=start + interval_s,
            alive_gpus=len(alive) if alive is not None else None,
            active_gpus=active,
            ordinary_samples_per_s=None,
            projected_rollback_s=None,
        )
        result["segments"].append(segment)
        if recovery and recovery.get("aborted"):
            segment.update(end_s=window, active_gpus=0)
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
        effective = tk + ((save or 0) / period if include_saves else 0)
        rollback = recovery["rollback_s"] if recovery else 0.0
        if recovery and m["method"] == "ckpt_restart" and not recovery.get("no_active_target"):
            rollback = period / 2 * tk
        segment.update(projected_rollback_s=rollback, ordinary_samples_per_s=batch / effective)
        pause = recovery["wall_s"] + rollback if recovery else 0.0
        if continuous and slot < 4 and pause > interval_s:
            result["status"] = "unmeasured_overlapping_faults"
            return result
        # A credited recovery commits at its observed boundary. Every subsequent
        # ordinary commit is one full effective step later, on this same clock.
        credit = recovery["recovery_credit_steps"] if recovery else 0
        rate = stage.get("effective_tokens_per_sample")
        first = pause + effective
        if credit and pause <= interval_s:
            total += batch
            tokens = None if rate is None or tokens is None else tokens + batch * rate
            result["timeline"].append(dict(time_s=start + pause, samples=total, effective_tokens=tokens, event="commit"))
            first = pause + recovery.get("first_ordinary_step_s", effective)
        elif credit:
            first = pause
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
    t0 = initial["t_s"] + ((initial.get("save_s") or 0) / period if include_saves else 0)
    result["prefault_throughput_ratio"] = result["samples_per_s"] / (batch / t0)
    return result


def paper_intervals(m):
    if m["mode"] == ATOMIC:
        return actual_intervals(m["world_size"])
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
    if m["method"] == "soft" and m.get("recovery_mtti_seconds") and m["case_id"] != "no_fault":
        return (m["recovery_mtti_seconds"],)
    if m["method"] == "chameleon" or "applicable_intervals_s" in m:
        if m["method"] not in ("chameleon", "resihp", "ckpt_restart"):
            raise ValueError("interval-specific measurements require Chameleon or ResiHP")
        ds = m.get("applicable_intervals_s")
        if (
            not isinstance(ds, list)
            or not ds
            or any(type(d) is not int or d not in intervals for d in ds)
            or len(ds) != len(set(ds))
        ):
            raise ValueError("invalid applicable_intervals_s")
        intervals = ds
    return intervals


def index_measurements(measurements):
    """One observation per method/layout/repeat/D. Used on import and on read."""
    index = defaultdict(dict)
    for m in measurements:
        if m.get("schema_version") != (ATOMIC_VERSION if m["mode"] == ATOMIC else SCHEMA_VERSION):
            raise ValueError("measurement schema v3 required")
        slots = index[measurement_key(m)]
        for delta in measured_intervals(m):
            if delta in slots:
                raise ValueError("duplicate measurement for repeat/layout/interval")
            slots[delta] = m
    return index


def sweep(measurements: list[dict]) -> tuple[list[dict], list[dict]]:
    """Project each independently identified repeat before aggregating."""
    rows, groups = [], defaultdict(list)

    def reference_key(m):
        if not m.get("evidence_identity"):
            return None
        workload = {k: v for k, v in m.get("contract", {}).items() if k != "fault_trace_hash"}
        witness = digest([workload, workload_evidence(m["evidence_identity"])])
        return m["world_size"], m["model_name"], m["mode"], m["repeat_id"], witness

    refs, plain = {}, {}
    for m in measurements:
        if m["case_id"] == "no_fault" and m["mode"] == "formal" and m["status"] == "ok":
            key = reference_key(m)
            if key is None:
                continue
            ref = m["stages"][0]
            for saves in (False, True):
                projection = simulate(m, 1800, saves)
                if projection["samples_per_s"] is not None:
                    step = m["contract"]["gbs"] / projection["segments"][0]["ordinary_samples_per_s"]
                    refs[key, m["method"], measurement_key(m)[5], saves] = ref, step, projection["samples_per_s"]
            if m["method"] == "ckpt_restart" and m.get("producer") == "resihp":
                plain[key] = ref["t_s"]
    for identity, slots in sorted(index_measurements(measurements).items()):
        exemplar = slots[min(slots)]
        for delta in paper_intervals(exemplar):
            m = slots.get(delta, exemplar)
            missing_interval = delta not in slots
            for saves in (False, True):
                row = simulate(dict(m, status="missing_D_measurement") if missing_interval else m, delta, saves)
                row.update(ettr=None, no_fault_overhead_pct=None, throughput_retention=None, relative_to_nofault_1800s=None)
                if row["samples_per_s"] is not None:
                    key = reference_key(m)
                    ref = refs.get((key, m["method"], identity[5], saves))
                    if ref:
                        initial, ref_step, ref_rate = ref
                        compute = initial["t_s"]
                        if saves and m["method"] == "ckpt_restart":
                            ref_step = compute + initial["save_s"] / checkpoint_period(initial["save_s"], compute, delta)
                        if ref_rate:
                            row["relative_to_nofault_1800s"] = row["samples_per_s"] / ref_rate
                        row["ettr"] = row["samples_per_s"] * compute / m["contract"]["gbs"]
                        if m["case_id"] == "no_fault" and key in plain:
                            row["no_fault_overhead_pct"] = 100 * (ref_step / plain[key] - 1)
                        for seg in row["segments"]:
                            q = seg["ordinary_samples_per_s"]
                            seg["throughput_retention"] = (
                                q * ref_step / m["contract"]["gbs"] if q is not None else None
                            )
                        # The final recovered stage has a well-defined post-fault steady rate.
                        if m["recoveries"]:
                            row["throughput_retention"] = row["segments"][-1].get("throughput_retention")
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
            "prefault_throughput_ratio", "ettr", "no_fault_overhead_pct", "throughput_retention", "relative_to_nofault_1800s",
        ):
            values = [r[metric] for r in group if r.get(metric) is not None]
            row["n_" + metric] = len(values)
            row["mean_" + metric] = statistics.mean(values) if values else None
            row["std_" + metric] = statistics.stdev(values) if len(values) > 1 else None
        summary.append(row)
    return rows, summary
