"""Assemble v4 measurements into fixed-window projections on physical ranks."""

from collections import defaultdict

from config import (
    ATOMIC,
    CASES,
    INTERVALS,
)
from config import QWEN_MODELS as MODELS
from config import digest, model_preset, surviving_ranks, write_json
from evidence import active_after, workload_evidence
from report import write_csv
from simulate import index_measurements, measurement_key, simulate


def continuous(spec, atom, ref, trace=None):
    """Replay a shared trace. Unknown method-specific rank transitions stay unavailable."""
    world = spec["world_size"]
    model = model_preset(spec["model_name"], world, ATOMIC)
    first = atom["recoveries"][0]
    if trace is None:
        trace = spec["contract"]["continuous_trace"]
    observed_first = trace[0]["kill_ranks"] == first["failed_ranks"]
    m = dict(atom, case_id="continuous4", stages=[ref["stages"][0]], recoveries=[])
    active = set(range(world))
    fingerprint = digest(trace)
    policies = atom.get("continuous_policies", {})
    policy = policies.get(fingerprint, atom.get("continuous_policy", {}))
    if policy.get("rule") == "rank_trace":
        declared = policy.get("trace_hash", fingerprint if fingerprint in policies else None)
        if declared != fingerprint or len(policy.get("active_after", [])) != len(trace):
            raise ValueError("rank transition policy does not match the selected trajectory")
    for i, fault in enumerate(trace):
        ranks = fault["kill_ranks"]
        hits = active.intersection(ranks)
        projected = dict(first, event_id=i, iteration=fault.get("iteration"), failed_ranks=ranks)
        if i == 0 and observed_first:
            next_active = first["active_ranks"]
        elif not hits:
            projected.update(no_active_target=True, wall_s=0, rollback_s=0, recovery_credit_steps=0)
            next_active = sorted(active)
        elif atom["method"] == "ckpt_restart":
            next_active = surviving_ranks(dict(model=model, gbs=spec["gbs"]), sorted(active), ranks)
        elif policy.get("rule") == "rank_trace":
            next_active = policy["active_after"][i]
        elif atom["method"] == "soft" or policy.get("rule") == "all_survivors":
            if set(first["active_ranks"]) != set(range(world)) - set(first["failed_ranks"]):
                raise ValueError("single fault contradicts all-survivors rule")
            next_active = sorted(active - hits)
        else:
            raise ValueError("missing continuous rank transition rule")
        projected["idle_ranks"] = sorted(active - set(ranks) - set(next_active))
        active = active_after(active, ranks, next_active, aborted=not next_active)
        projected.update(active_ranks=next_active, aborted=not active)
        m["recoveries"].append(projected)
        if not active:
            m["status"] = "aborted"
            if i != 0 or not observed_first:
                projected.update(wall_s=None, rollback_s=None, recovery_credit_steps=0)
            break
        post = atom["stages"][1]
        step = post["t_s"]
        m["stages"].append(dict(post, t_s=step * len(first["active_ranks"]) / len(active) if step is not None else None))
    return m


def timed_projection(m, ref, delta, *, appendix=False):
    """Add init/exit once to the fixed observation window and its GPU-second integral."""
    stages = [dict(s) for s in m["stages"]]
    stages[0] = dict(ref["stages"][0])
    if m["method"] in ("ckpt_restart", "resihp"):
        for s in stages:
            if s.get("save_s") is None:
                s["save_s"] = stages[0].get("save_s")
    row = simulate(dict(m, stages=stages), delta, appendix=appendix)
    row["source_run"] = m.get("source_run", m["config_id"])
    row["reference_config_id"] = ref["config_id"]
    row["projection_assumption"] = (
        "single-fault wall; post-step scales inversely with active devices"
        if m["case_id"] == "continuous4"
        else "measured atomic stage costs"
    )
    for rec, segment in zip(m["recoveries"], (seg for seg in row["segments"] if seg["stage"])):
        segment.update(
            failed_ranks=rec["failed_ranks"],
            recovery_wall_s=rec["wall_s"],
            no_active_target=rec.get("no_active_target", False),
            aborted=rec.get("aborted", False),
        )
    if row["samples_per_s"] is None:
        return row
    init, exit_time = (ref["lifecycle"][key] for key in ("init_s", "teardown_s"))
    window = row["window_s"]
    total = window + init + exit_time
    for key in ("samples_per_s", "sequence_tokens_per_s", "effective_tokens_per_s"):
        if row.get(key) is not None:
            row[key] *= window / total
    for seg in row["segments"]:
        seg["start_s"] += init
        seg["end_s"] += init
        seg["active_over_alive"] = seg["active_gpus"] / seg["alive_gpus"]
        seg["active_over_initial"] = seg["active_gpus"] / m["world_size"]
    for point in row["timeline"]:
        point["time_s"] += init
    terminal = row["timeline"][-1]
    row["timeline"].append(dict(terminal, time_s=total, event="teardown_end"))
    final = row["segments"][-1]
    row["segments"].insert(0, dict(stage="init", start_s=0, end_s=init, active_gpus=256, alive_gpus=256))
    row["segments"].append(
        dict(
            stage="teardown",
            start_s=total - exit_time,
            end_s=total,
            active_gpus=final["active_gpus"],
            alive_gpus=final["alive_gpus"],
        )
    )
    alive_seconds = sum((s["end_s"] - s["start_s"]) * s["alive_gpus"] for s in row["segments"])
    if row.get("prefault_throughput_ratio") is not None:
        row["prefault_throughput_ratio"] *= window / total
    compute = ref["stages"][0]["t_s"]
    tokens = terminal["effective_tokens"]
    row.update(
        total_time_s=total,
        effective_tokens_per_s_alive_gpu=tokens / alive_seconds if tokens is not None else None,
        ettr=row["samples_per_s"] * compute / m["contract"]["gbs"],
        allocated_gpu_hours=256 * total / 3600,
        init_s=init,
        teardown_s=exit_time,
    )
    if m["recoveries"] and not m["recoveries"][-1].get("aborted"):
        step0 = compute + ((stages[0].get("save_s") or 0) / row["projection_checkpoint_interval"])
        row["throughput_retention"] = final["ordinary_samples_per_s"] * step0 / m["contract"]["gbs"]
    return row


def matched(left, right):
    return (
        left.get("evidence_identity")
        and right.get("evidence_identity")
        and workload_evidence(left["evidence_identity"]) == workload_evidence(right["evidence_identity"])
        and all(
            v == right["contract"].get(k)
            for k, v in left["contract"].items()
            if k not in ("steady_window", "fault_trace_hash")
        )
    )


def monotonicity(rows):
    lookup = defaultdict(list)
    for row in rows:
        lookup[row["method"], row["model_name"], row["case_id"], row["interval_s"]].append(row)
    checks = []
    for case in CASES:
        for delta in INTERVALS:
            for baseline in ("ckpt_restart", "chameleon", "resihp"):
                for metric in ("samples_per_s", "effective_tokens_per_s", "ettr"):
                    ratios = []
                    for model in MODELS:
                        soft = lookup["soft", model, case, delta]
                        base = lookup[baseline, model, case, delta]
                        a = soft[0].get(metric) if len(soft) == 1 else None
                        b = base[0].get(metric) if len(base) == 1 else None
                        ratios.append(a / b if a is not None and b else None)
                    diffs = [
                        b - a if a is not None and b is not None else None for a, b in zip(ratios, ratios[1:])
                    ]
                    status = "insufficient_data"
                    if case not in ("no_fault", "single_gpu", "continuous4"):
                        status = "not_applicable"
                    elif None not in ratios:
                        status = "pass" if all(d > 0 for d in diffs) else "fail"
                    checks.append(
                        dict(
                            baseline=baseline,
                            case_id=case,
                            interval_s=delta,
                            metric=metric,
                            ratios=ratios,
                            adjacent_differences=diffs,
                            status=status,
                        )
                    )
    return checks


def project_case(index, spec, case, delta, key):
    atom = index[key][delta]
    row = dict(status=atom["status"])
    checks = []
    if atom["status"] not in ("ok", "aborted"):
        return row, checks
    ref = index.get((*key[:3], "no_fault", *key[4:]), {}).get(delta)
    if atom["method"] == "ckpt_restart" and (not ref or ref["status"] != "ok"):
        return dict(status="missing_resihp_measurement"), checks
    if not ref or ref["status"] != "ok" or not matched(atom, ref):
        return dict(status="missing_matched_reference"), checks
    if case == "continuous4" and (atom["status"] != "ok" or not atom["recoveries"]):
        return dict(status="missing_single_fault_cost"), checks
    modeled = continuous(spec, atom, ref) if case == "continuous4" else atom
    row = timed_projection(modeled, ref, delta)
    if case == "continuous4" and spec["model_name"] == "14b":
        obs = index.get((*key[:3], case, *key[4:]), {}).get(delta)
        if obs and obs["status"] in ("ok", "aborted") and matched(obs, atom):
            checks = compare_validation(obs, modeled, delta)
    if case == "no_fault" and row.get("samples_per_s") is not None:
        refs = [
            slots[delta]
            for k, slots in index.items()
            if k[:4] == ("ckpt_restart", spec["model_name"], 256, case)
            and delta in slots
            and slots[delta]["status"] == "ok"
            and matched(ref, slots[delta])
        ]
        if len(refs) == 1:
            rate = row["segments"][1]["ordinary_samples_per_s"]
            row["no_fault_overhead_pct"] = 100 * (spec["gbs"] / rate / refs[0]["stages"][0]["t_s"] - 1)
    return row, checks


def atomic_report(output, measurements, specs):
    index = index_measurements(measurements)
    spec_by_case = {(s["model_name"], s["case_id"]): s for s in specs}
    rows, validation, appendix_rows = [], [], []
    cases = list(spec_by_case)
    cases.extend(
        (model, "continuous4")
        for model in MODELS
        if (model, "single_gpu") in cases and (model, "continuous4") not in cases
    )
    for model, case in cases:
        source = "single_gpu" if case == "continuous4" else case
        for method in ("soft", "ckpt_restart", "chameleon", "resihp"):
            keys = [k for k in index if k[:4] == (method, model, 256, source)]
            for delta in INTERVALS:
                for key in [k for k in keys if delta in index[k]] or [None]:
                    m = index[key][delta] if key else {}
                    row = dict(
                        method=method,
                        model_name=model,
                        case_id=case,
                        interval_s=delta,
                        world_size=256,
                        mode=ATOMIC,
                        repeat_id=0,
                        accounting="with_checkpoint_saves",
                        config_id=m.get("config_id"),
                        parallel_identity=m.get("parallel_identity"),
                        projection_source=source,
                        status="incomplete",
                        samples_per_s=None,
                        ettr=None,
                        effective_tokens_per_s=None,
                        sequence_tokens_per_s=None,
                        timeline=[],
                        segments=[],
                    )
                    if key:
                        try:
                            projection, checks = project_case(
                                index, spec_by_case[model, source], case, delta, key
                            )
                        except ValueError as error:
                            projection, checks = dict(status="unavailable_transition", reason=str(error)), []
                        row.update(projection)
                        validation.extend(checks)
                    if method == "ckpt_restart":
                        if not key:
                            row["status"] = "missing_resihp_measurement"
                        elif row.get("samples_per_s") is not None:
                            ref = index[(*key[:3], "no_fault", *key[4:])][delta]
                            modeled = continuous(spec_by_case[model, source], m, ref) if case == "continuous4" else m
                            extra = timed_projection(modeled, ref, delta, appendix=True)
                            appendix_rows.append({k: extra[k] for k in ("method", "case_id", "model_name", "interval_s", "samples_per_s")})
                    rows.append(row)
    summary = []
    for row in rows:
        s = {
            k: row[k]
            for k in ("method", "model_name", "case_id", "interval_s", "world_size", "mode", "accounting")
        }
        s.update(
            parallel_identity=measurement_key(row)[5],
            n=int(row["samples_per_s"] is not None),
            statuses=[row["status"]],
        )
        for k in (
            "samples_per_s",
            "effective_tokens_per_s",
            "sequence_tokens_per_s",
            "ettr",
            "throughput_retention",
            "no_fault_overhead_pct",
            "effective_tokens_per_s_alive_gpu",
            "total_time_s",
        ):
            s["mean_" + k] = row.get(k)
        summary.append(s)
    write_json(
        output / "measurements.json",
        dict(schema_version=4, mode=ATOMIC, records=[m for m in measurements if "contract" in m]),
    )
    write_csv(output / "simulation/appendix_ckpt_20_steps.csv", appendix_rows)
    write_csv(output / "simulation/monotonicity.csv", monotonicity(rows))
    write_csv(output / "simulation/continuous_validation.csv", validation)
    return rows, summary


def compare_validation(observed, predicted, delta):
    """Compare progress at actual short-run boundaries, including iter-2 replay."""
    rows = []
    for i in range(max(len(observed["recoveries"]), len(predicted["recoveries"]))):
        actual = observed["recoveries"][i] if i < len(observed["recoveries"]) else None
        estimate = predicted["recoveries"][i] if i < len(predicted["recoveries"]) else None
        row = dict(
            method=observed["method"],
            interval_s=delta,
            event_id=i,
            outcome_match=bool(
                actual and estimate and bool(actual.get("aborted")) == bool(estimate.get("aborted"))
            ),
        )
        rows.append(row)
        if not actual or not estimate:
            continue
        active = actual["active_ranks"]
        row.update(
            actual_active=len(active),
            predicted_active=len(estimate["active_ranks"]),
            actual_wall_s=actual["wall_s"],
            predicted_wall_s=estimate.get("wall_s"),
            recovery_error_s=(
                estimate["wall_s"] - actual["wall_s"]
                if estimate.get("wall_s") is not None and actual["wall_s"] is not None
                else None
            ),
        )
        boundary = actual["iteration"]
        end = min(observed["progress_highwater"], boundary + 4)
        if actual.get("aborted") or estimate.get("aborted"):
            row.update(actual_progress=end, predicted_progress=boundary if estimate.get("aborted") else None)
            continue
        step = predicted["stages"][i + 1]["t_s"]
        measured = observed["stages"][i + 1]["t_s"]
        ordinary = [
            s
            for s in observed["steps"]
            if boundary < s["iteration"] <= end
            and not s.get("replay")
            and not s.get("recovery")
            and s.get("compute_s") is not None
        ]
        # External methods can record the transition commit with compute_s=null.
        elapsed = actual["wall_s"] + actual["rollback_s"] + sum(s["compute_s"] for s in ordinary)
        replay = (
            (boundary - 2) * step
            if observed["method"] == "ckpt_restart" and not estimate.get("no_active_target")
            else estimate["rollback_s"]
        )
        available = elapsed - estimate["wall_s"] - replay
        credits = 0 if available < 0 else estimate["recovery_credit_steps"] + int(available // step)
        row.update(
            actual_post_s=measured,
            predicted_post_s=step,
            step_error_s=step - measured,
            actual_segment_s=elapsed,
            actual_progress=end,
            predicted_progress=boundary + credits,
            progress_error_steps=boundary + credits - end,
        )
    return rows
