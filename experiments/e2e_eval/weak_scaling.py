"""Fixed-wall weak scaling from matched 8b no-fault and single-fault measurements."""

import json
import math
from collections import defaultdict

from atomic_projection import continuous, matched
from config import (ATOMIC, INTERVALS, PAPER_CKPT_INTERVAL, actual_intervals,
                    fault_ranks, weak_trace)
from report import write_csv
from simulate import checkpoint_period, index_measurements

BASELINES = ("ckpt_restart", "chameleon", "resihp")
METRICS = ("effective_tokens_per_s", "ettr", "samples_per_s", "recovery_wall_s")


def project_window(spec, atom, ref, row, *, appendix=False):
    """Charge lifecycle, recovery, replay and amortized saves on one absolute clock."""
    horizon = row["total_time_s"]
    times, ranks = row["fault_times_s"], row["fault_ranks"]
    trace = weak_trace(ranks)
    modeled = continuous(spec, atom, ref, trace)
    stages = modeled["stages"]
    initial = stages[0]
    init, teardown = (ref["lifecycle"][key] for key in ("init_s", "teardown_s"))
    if init is None or teardown is None or times[0] < init or times[-1] >= horizon - teardown:
        raise ValueError("fault_overlaps_unmeasured_lifecycle")
    batch = spec["gbs"]
    period = ref["checkpoint_interval"]
    if atom["method"] == "ckpt_restart":
        if not appendix:
            if atom.get("producer") != "resihp" or ref.get("producer") != "resihp":
                raise ValueError("missing_resihp_measurement")
            period = checkpoint_period(initial.get("save_s"), initial["t_s"], row["interval_s"])
        else:
            period = PAPER_CKPT_INTERVAL
        row["projection_checkpoint_interval"] = period
    ready, stage, credit = init, initial, 0
    first_ordinary = None
    steps, tokens, recovery_wall = 0, 0.0, 0.0
    progress_reason = None
    row.update(status="ok", init_s=init, teardown_s=teardown, teardown_in_window_s=teardown, events=[])

    def commit_until(end):
        nonlocal steps, tokens, progress_reason
        if end < ready or progress_reason:
            return
        step = stage["t_s"]
        if step is None or step <= 0:
            progress_reason = "missing_step_time"
            return
        if atom["method"] in ("ckpt_restart", "resihp"):
            save = stage.get("save_s")
            if save is None:
                save = initial.get("save_s")
            if save is None:
                progress_reason = "missing_checkpoint_save_cost"
                return
            step += save / period
        elapsed = end - ready
        if credit and first_ordinary is not None:
            count = credit + (1 + math.floor((elapsed - first_ordinary) / step) if elapsed >= first_ordinary else 0)
        else:
            count = credit + math.floor(elapsed / step)
        steps += count
        rate = stage.get("effective_tokens_per_sample")
        if count and tokens is not None:
            tokens = None if rate is None else tokens + count * batch * rate

    active = spec["world_size"]
    for i, (time, rank) in enumerate(zip(times, ranks)):
        event = dict(time_s=time, rank=rank, alive_gpus=spec["world_size"] - i - 1)
        row["events"].append(event)
        if not active:
            event.update(active_gpus=0, outcome="already_aborted", recovery_wall_s=0)
            continue
        rec = modeled["recoveries"][i]
        active = len(rec["active_ranks"])
        event["active_gpus"] = active
        if rec.get("no_active_target"):
            event.update(outcome="idle_target", recovery_wall_s=0)
            continue
        if time < ready:
            raise ValueError("unmeasured_overlapping_faults")
        commit_until(time)
        if not active:
            wall = rec.get("wall_s")
            charged = min(wall, horizon-time) if wall is not None else None
            row["status"] = "aborted"
            event.update(outcome="aborted", recovery_wall_s=charged)
            if charged is None:
                row["recovery_wall_s_reason"] = "terminal_recovery_wall_unmeasured"
                recovery_wall = None
            else:
                recovery_wall += charged
            continue
        wall = rec["wall_s"]
        if wall is None:
            raise ValueError("missing_recovery_wall")
        charged = min(wall, horizon - time)
        event.update(outcome="recovery", recovery_wall_s=charged)
        recovery_wall += charged
        stage = stages[i + 1]
        replay = rec["rollback_s"]
        if atom["method"] == "ckpt_restart":
            replay = period / 2 * stage["t_s"] if stage["t_s"] is not None else None
        event["projected_rollback_s"] = replay
        if replay is None:
            progress_reason = "missing_replay_cost"
        first_ordinary = rec.get("first_ordinary_step_s")
        ready, credit = time + wall + (replay or 0), rec["recovery_credit_steps"]
    if active:
        # A final recovery already in flight can finish during the reserved exit
        # time. Count its measured commit, then charge only the remaining exit.
        stop = max(horizon - teardown, min(ready, horizon))
        commit_until(stop)
        row["teardown_in_window_s"] = horizon - stop
    row["recovery_wall_s"] = recovery_wall
    if progress_reason:
        row.update(status="incomplete", ettr_reason=progress_reason, effective_tokens_per_s_reason=progress_reason)
    else:
        row.update(committed_steps=steps, samples_per_s=steps * batch / horizon, ettr=steps * initial["t_s"] / horizon)
        if tokens is None:
            row["effective_tokens_per_s_reason"] = "missing_effective_token_count"
        else:
            row["effective_tokens_per_s"] = tokens / horizon


def weak_rows(measurements, specs, worlds, *, appendix=False):
    index = index_measurements(measurements)
    by_world = {s["world_size"]: s for s in specs if s["model_name"] == "8b" and s["case_id"] == "single_gpu"}
    rows = []
    for world in sorted(worlds):
        ranks = fault_ranks(world)
        for method in (("ckpt_restart",) if appendix else ("soft", *BASELINES)):
            # A layout may have only a no-fault record, or cover only some intervals.
            layouts = {k[5] for k in index if k[:3] == (method, "8b", world) and k[3] in ("single_gpu", "no_fault")}
            for layout in sorted(layouts) or [None]:
                for d, delta in zip(INTERVALS, actual_intervals(world)):
                    key = (method, "8b", world, "single_gpu", ATOMIC, layout, 0)
                    atom = index.get(key, {}).get(delta)
                    ref_key = (*key[:3], "no_fault", *key[4:])
                    ref = index.get(ref_key, {}).get(delta)
                    row = dict(world_size=world, model_name="8b", reference_mtbf_s=d, interval_s=delta,
                               total_time_s=8*d, fault_count=len(ranks), fault_ranks=ranks,
                               fault_times_s=[(j + 0.5)*delta for j in range(len(ranks))],
                               method=method, parallel_identity=layout, effective_tokens_per_s=None,
                               samples_per_s=None, ettr=None, recovery_wall_s=None, status="incomplete", events=[])
                    rows.append(row)
                    if world not in by_world:
                        row["reason"] = "missing_single_gpu_spec"
                    elif atom is None or ref is None:
                        missing = key if atom is None else ref_key
                        if method == "soft" and missing in index:
                            row["status"] = "missing_D_measurement"
                        row["reason"] = ("missing_resihp_measurement" if method == "ckpt_restart" else
                                         "interval_not_declared" if missing in index else "missing_" + missing[3])
                    elif atom["status"] not in ("ok", "aborted") or ref["status"] != "ok":
                        failed = ref if ref["status"] != "ok" else atom
                        issues = ", ".join(failed.get("issues", [])) or failed["status"]
                        row.update(status=failed["status"], reason=f"{failed['case_id']}: {issues}")
                    elif not matched(atom, ref):
                        row["reason"] = "unmatched_workload_evidence"
                    elif not ref["stages"] or not atom["recoveries"] or (atom["status"] == "ok" and len(atom["stages"]) < 2):
                        row["reason"] = "missing_atomic_stage_or_recovery"
                    else:
                        row.update(config_id=atom["config_id"], reference_config_id=ref["config_id"])
                        try:
                            project_window(by_world[world], atom, ref, row, appendix=appendix)
                        except ValueError as error:
                            row.update(status="unavailable", reason=str(error))
    return rows


def comparisons(rows):
    soft = {(r["world_size"], r["reference_mtbf_s"]): r for r in rows if r["method"] == "soft"}
    for baseline in rows:
        if baseline["method"] == "soft":
            continue
        reference = soft[baseline["world_size"], baseline["reference_mtbf_s"]]
        result = {k: baseline[k] for k in ("world_size", "reference_mtbf_s", "interval_s", "total_time_s", "fault_count")}
        result.update(baseline=baseline["method"], baseline_layout=baseline["parallel_identity"])
        for side, r in (("soft", reference), ("baseline", baseline)):
            result[side + "_status"] = r["status"]
            for metric in METRICS:
                field = f"{side}_{metric}"
                result[field] = r[metric]
                result[field + "_reason"] = r.get(metric + "_reason", r.get("reason")) if r[metric] is None else None
        for metric in METRICS[:2]:
            a, b = reference[metric], baseline[metric]
            field = "soft_over_baseline_" + metric
            result[field] = a / b if a is not None and b else None
            result[field + "_reason"] = (result["soft_" + metric + "_reason"] or result["baseline_" + metric + "_reason"]
                                         or ("zero_baseline" if b == 0 else None))
        yield result


def weak_report(output, rows, plots):
    table = list(comparisons(rows))
    write_csv(output / "simulation/weak_scaling.csv", table)
    if plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figures = output / "figures"
        figures.mkdir(parents=True, exist_ok=True)
        for metric, ylabel in (("effective_tokens_per_s", "Effective tokens/s"), ("ettr", "ETTR")):
            fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
            for d, ax in zip(INTERVALS, axes.flat):
                series = defaultdict(list)
                for row in rows:
                    if row["reference_mtbf_s"] == d:
                        layout = json.loads(row["parallel_identity"] or "{}")
                        layout.pop("dp", None)
                        series[row["method"], json.dumps(layout, sort_keys=True)].append(row)
                for (method, identity), data in series.items():
                    layout = json.loads(identity)
                    label = f"{method} TP{layout['tp']}/PP{layout['pp']}" if "tp" in layout else method
                    values = {r["world_size"]: r[metric] for r in data}
                    worlds = sorted({r["world_size"] for r in rows})
                    ax.plot(worlds, [values.get(n) for n in worlds], "o-", label=label)
                ax.set(title=f"Reference MTBF {d} s", xlabel="Initial GPUs", ylabel=ylabel, xticks=[32, 64, 128, 256])
            axes.flat[0].legend(fontsize="small")
            fig.tight_layout()
            for suffix in ("png", "pdf"):
                fig.savefig(figures / f"weak_scaling_{metric}.{suffix}")
            plt.close(fig)
    return table
