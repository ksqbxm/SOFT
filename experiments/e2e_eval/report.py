"""Tables and publication figures for measurements and repeat-level projections."""
from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


def write_csv(path, rows, fields=None):
    """Stream rows if columns are known; blank numeric fields mean unavailable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        rows = list(rows)
        fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                          for k, v in row.items()} for row in rows)


PHASES = ("detection_s", "decision_s", "comm_rebuild_s", "state_transfer_s", "restart_init_s", "recovery_step_s")


def breakdown(recovery):
    """Partition observed wall time; verified replay is outside that interval."""
    wall = recovery.get("wall_s")
    parts = {k: recovery.get(k) for k in PHASES}
    measured = sum(v for v in parts.values() if v is not None)
    stackable = (
        wall is not None and measured <= wall + 1e-9 and (not measured or recovery.get("phases_disjoint") is True)
    )
    net, replay = recovery.get("net_s"), recovery.get("rollback_s")
    return dict(
        **parts,
        wall_s=wall,
        rollback_loss_s=replay,
        net_overhead_s=net + replay if net is not None and replay is not None else None,
        unattributed_s=max(0.0, wall - measured) if stackable else None,
        stackable=stackable,
        phase_sources=recovery.get("phase_sources"),
    )


def points(row):
    """Expand compact regular commit sequences only when writing or plotting."""
    for point in row["timeline"]:
        for i in range(point.get("count", 1)):
            tokens = point.get("effective_tokens")
            t = point["time_s"] + i * point.get("stride_s", 0)
            hours = {}
            for key in ("alive", "active"):
                elapsed = [
                    (min(t, s["end_s"]) - s["start_s"], s[key + "_gpus"]) for s in row["segments"] if t > s["start_s"]
                ]
                hours[key + "_gpu_hours"] = (
                    sum(dt * n for dt, n in elapsed) / 3600 if all(n is not None for _, n in elapsed) else None
                )
            yield dict(time_s=t, allocated_gpu_hours=t*row["world_size"]/3600, **hours, event=point["event"],
                       samples=point["samples"] + i * point.get("batch", 0),
                       effective_tokens=tokens+i*(point.get("effective_tokens_per_step") or 0)
                       if tokens is not None else None)


def write_recovery_tables(sim, measurements):
    keys = ("method", "model_name", "world_size", "case_id", "repeat_id", "config_id")
    def ident(m):
        return {key: m.get(key) for key in keys}

    stage_rows, recovery_rows, breakdowns = [], [], []
    for m in measurements:
        facts = m.get("contract", {})
        for stage in m.get("stages", []):
            surviving, active = stage.get("alive_gpus"), stage.get("active_gpus")
            stage_rows.append(dict(stage, **ident(m),
                idle_devices=surviving-active if active is not None and surviving is not None else None,
                ordinary_samples_per_s=facts["gbs"]/stage["t_s"] if stage.get("t_s") else None))
        breakdowns.extend(dict(**ident(m), mode=m["mode"], event_id=r["event_id"], parallel_identity=m.get("parallel_identity"),
                              applicable_intervals_s=m.get("applicable_intervals_s"),status=m["status"], **breakdown(r)) for r in m.get("recoveries",[]))
        recovery_rows.extend(dict(**ident(m), **r) for r in m.get("recoveries", []))
    write_csv(sim / "recovery_breakdown.csv", breakdowns)
    write_csv(sim / "recovery_phase_totals.csv", (
        {**{k: b[k] for k in ("method", "world_size", "model_name", "case_id", "event_id")},
         "phase": phase, "seconds": b[phase], "stackable": b["stackable"]}
        for b in breakdowns for phase in (*PHASES, "unattributed_s", "wall_s")
    ))
    # Keep different Chameleon policies/intervals separate, including within one layout.
    cohorts = defaultdict(list)
    phase_keys = (
        "method",
        "world_size",
        "model_name",
        "case_id",
        "mode",
        "event_id",
        "parallel_identity",
        "applicable_intervals_s",
    )
    for b in breakdowns:
        if b["mode"] in ("formal", "atomic256") and b["status"] in ("ok", "aborted"):
            cohorts[tuple(json.dumps(b[k], sort_keys=True) for k in phase_keys)].append(b)
    averages = []
    for group in cohorts.values():
        stats = {k: group[0][k] for k in phase_keys}
        for k in (*PHASES, "wall_s", "unattributed_s", "rollback_loss_s", "net_overhead_s"):
            values = [b[k] for b in group if b[k] is not None]
            stats["n_" + k] = len(values)
            stats["mean_" + k] = statistics.mean(values) if values else None
            stats["std_" + k] = statistics.stdev(values) if len(values) > 1 else None
        averages.append(stats)
    write_csv(sim/"recovery_breakdown_summary.csv", averages)
    write_csv(sim/"stages.csv", stage_rows)
    write_csv(sim/"recoveries.csv", recovery_rows)
    write_csv(sim/"recovery_phases.csv", (
        dict(**ident(m), **e) for m in measurements for e in m.get("native",{}).get("events",[])
        if e.get("event") in {"fault_detected","native_complete","recovery_decision_timing","recovery_decision",
                              "donor_complete","damaged_state_ready","healthy_forward_started",
                              "healthy_grad_sync_entered","recovery_step_done","recovery_metrics","recovery_peak_memory"}))
    return breakdowns


def report(output: Path, rows: list[dict], summary: list[dict], plots=True, measurements=()):
    """Export every status, measured costs, comparable rates and their provenance."""
    sim = output / "simulation"
    keys = ("method", "model_name", "world_size", "case_id", "repeat_id", "config_id")
    ident = lambda m: {key: m.get(key) for key in keys}
    write_csv(sim / "per_repeat.csv", [{k:v for k,v in r.items() if k not in ("timeline","segments")} for r in rows])
    write_csv(sim / "timeline.csv", (dict(**ident(r), interval_s=r["interval_s"], accounting=r["accounting"], **p)
              for r in rows for p in points(r)), [*keys,"interval_s","accounting","time_s","event","samples","effective_tokens","allocated_gpu_hours","alive_gpu_hours","active_gpu_hours"])
    write_csv(sim/"segments.csv", (dict(**ident(r),interval_s=r["interval_s"],accounting=r["accounting"],**s)
              for r in rows for s in r["segments"]))
    if any(m["mode"] == "atomic256" for m in measurements):
        write_csv(sim / "loss.csv", (dict(**ident(m), **s) for m in measurements for s in m.get("steps", [])))
    write_csv(sim / "coverage.csv", (dict(**ident(m), status=m["status"], issues=m.get("issues"),
              parallel_identity=m.get("parallel_identity"), applicable_intervals_s=m.get("applicable_intervals_s"),
              error_evidence=m.get("error_evidence"),
              source=m.get("source_run")) for m in measurements))
    breakdowns = write_recovery_tables(sim, measurements)
    write_csv(sim / "summary.csv", summary)
    comparisons = []
    for soft in (s for s in summary if s["method"] == "soft"):
        for other in summary:
            if other["method"] == "soft" or any(soft[k] != other[k] for k in
                ("world_size","model_name","case_id","mode","accounting","interval_s")):
                continue
            num, denom = soft["mean_samples_per_s"], other["mean_samples_per_s"]
            comparisons.append(dict(world_size=soft["world_size"], model_name=soft["model_name"],
                case_id=soft["case_id"], interval_s=soft["interval_s"], accounting=soft["accounting"],
                baseline=other["method"], baseline_layout=other["parallel_identity"],
                soft_n=soft["n"], baseline_n=other["n"], speedup=num/denom if num is not None and denom else None))
    write_csv(sim / "speedups.csv", comparisons)
    if not plots:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    def finish(fig, name):
        fig.tight_layout()
        for suffix in ("png","pdf"):
            fig.savefig(figures / f"{name}.{suffix}")
        plt.close(fig)

    groups = defaultdict(list)
    for r in summary:
        if r["accounting"] != "with_checkpoint_saves" or not r["n"]:
            continue
        w, case, model, delta = (r[k] for k in ("world_size","case_id","model_name","interval_s"))
        if case == "no_fault" and (r["mode"] != "atomic256" or delta == 1800):
            groups[(w,"no-fault","Model")].append((model,r))
        if model == "14b" and case in ("single_gpu","continuous4"):
            groups[(w,f"interval-{case}","Interval (s)")].append((delta,r))
        if delta == 1800 and case in ("single_gpu","continuous4"):
            groups[(w,f"scale-{case}","Model")].append((model,r))
        if delta == 1800 and model == "14b" and case not in ("continuous4","no_fault"):
            groups[(w,"fault-types","Fault type")].append((case,r))
    for (world,name,xlabel), data in groups.items():
        labels = sorted({x for x,r in data}, key=lambda x: int(x[:-1]) if xlabel=="Model" else x)
        methods = sorted({(r["method"],r["parallel_identity"]) for _,r in data})
        for metric, ylabel in (("samples_per_s","Samples/s"),("effective_tokens_per_s","Effective tokens/s"),
                                ("sequence_tokens_per_s","Sequence positions/s"),("ettr","ETTR"),
                               ("throughput_retention","Post-fault throughput / fault-free throughput"),
                               ("no_fault_overhead_pct","No-fault time overhead (%)")):
            fig, ax = plt.subplots(figsize=(8,4))
            for j,(method,layout) in enumerate(methods):
                found = [(labels.index(x),r) for x,r in data if (r["method"],r["parallel_identity"]) == (method,layout)
                         and r.get("mean_"+metric) is not None]
                if not found:
                    continue
                width = .8/len(methods)
                xx = [i+(j-(len(methods)-1)/2)*width for i,r in found]
                yy = [r["mean_"+metric] for i,r in found]
                label = method if sum(m==method for m,l in methods)==1 else f"{method} {layout}"
                ax.bar(xx,yy,width,label=label)
                for x,y,(_,r) in zip(xx,yy,found):
                    if r.get("std_"+metric) is not None:
                        ax.errorbar(x,y,yerr=r["std_"+metric],fmt="none",color="black",capsize=3)
            if not ax.patches:
                plt.close(fig)
                continue
            ax.set_xticks(range(len(labels)),labels,rotation=15)
            ax.set(xlabel=xlabel,ylabel=ylabel,title=f"{world} devices / {name}")
            ax.legend()
            finish(fig,f"{world}-{name}-{metric}")
    phase_groups = defaultdict(list)
    for b in breakdowns:
        if b["mode"] in ("formal", "atomic256") and b["stackable"] and b["status"] in ("ok", "aborted"):
            phase_groups[b["model_name"], b["world_size"], b["case_id"], b["event_id"]].append(b)
    for (model, world, case, event), group in phase_groups.items():
        group.sort(key=lambda b: (b["method"], b["repeat_id"], str(b["config_id"])))
        fig, ax = plt.subplots(figsize=(max(7, len(group) * 0.6), 4))
        for x, b in enumerate(group):
            bottom = 0.0
            for k in (*PHASES, "unattributed_s", "rollback_loss_s"):
                v = b[k]
                if v is not None and v > 0:
                    color = "C" + str((*PHASES, "unattributed_s", "rollback_loss_s").index(k))
                    ax.bar(x, v, bottom=bottom, color=color, label=k)
                    bottom += v
        ax.set_xticks(
            range(len(group)),
            [
                f"{b['method']} r{b['repeat_id']}\n{str(b.get('applicable_intervals_s') or b['config_id'])[:16]}"
                for b in group
            ],
            rotation=25,
        )
        ax.set_ylabel("Measured seconds (wall + replay)")
        handles, labels = ax.get_legend_handles_labels()
        legend = dict(zip(labels, handles))
        if legend:
            ax.legend(legend.values(), legend.keys(), fontsize="small")
        finish(fig,f"breakdown-{model}-{world}-{case}-{event}")
    for r in rows:
        if r["accounting"] != "with_checkpoint_saves" or r["samples_per_s"] is None:
            continue
        pts = list(points(r))
        measured = all(p["effective_tokens"] is not None for p in pts)
        if measured:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.step(
                [0] + [p["allocated_gpu_hours"] for p in pts], [0] + [p["effective_tokens"] for p in pts], where="post"
            )
            for point in pts:
                if point["event"] == "abort":
                    ax.scatter(point["allocated_gpu_hours"], point["effective_tokens"], marker="x", label="Abort")
                    ax.legend()
            ax.set(xlabel="Allocated GPU-hours", ylabel="Cumulative effective tokens")
            finish(
                fig,
                f"gpu-hours-{r['method']}-{r['model_name']}-{r['case_id']}-{r['config_id'][:14]}-{r['repeat_id']}-{r['interval_s']}",
            )
        if r["case_id"]!="continuous4": continue
        fig,(ax,rate) = plt.subplots(2,1,figsize=(7,6),sharex=True)
        ax.step([0]+[p["time_s"] for p in pts],[0]+[p["effective_tokens"] if measured else p["samples"]*2048
                for p in pts],where="post")
        ax.set_ylabel("Cumulative effective tokens" if measured else "Cumulative sequence positions")
        ends = [(0,0)]+[(p["time_s"],p["samples"]) for p in pts if p["event"] in ("segment_end","window_end")]
        for (a,v),(b,z) in zip(ends,ends[1:]):
            if b>a:
                rate.hlines((z-v)/(b-a),a,b)
        rate.set(xlabel="Time (s)",ylabel="Stage samples/s")
        ax.set_title(f"{r['method']} / {r['model_name']} / repeat {r['repeat_id']}")
        finish(fig,f"timeline-{r['method']}-{r['config_id'][:14]}-{r['repeat_id']}-{r['interval_s']}")
