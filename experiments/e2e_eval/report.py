"""Tables and publication figures for measurements and repeat-level projections."""
from __future__ import annotations

import csv
import json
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


def points(row):
    """Expand compact regular commit sequences only when writing or plotting."""
    for point in row["timeline"]:
        for i in range(point.get("count", 1)):
            tokens = point.get("effective_tokens")
            yield dict(time_s=point["time_s"] + i * point.get("stride_s", 0), event=point["event"],
                       samples=point["samples"] + i * point.get("batch", 0),
                       effective_tokens=tokens+i*(point.get("effective_tokens_per_step") or 0)
                       if tokens is not None else None)


def report(output: Path, rows: list[dict], summary: list[dict], plots=True, measurements=()):
    """Export every status, measured costs, comparable rates and their provenance."""
    sim = output / "simulation"
    keys = ("method", "model_name", "world_size", "case_id", "repeat_id", "config_id")
    ident = lambda m: {key: m.get(key) for key in keys}
    write_csv(sim / "per_repeat.csv", [{k:v for k,v in r.items() if k != "timeline"} for r in rows])
    write_csv(sim / "timeline.csv", (dict(**ident(r), interval_s=r["interval_s"], accounting=r["accounting"], **p)
              for r in rows for p in points(r)), [*keys,"interval_s","accounting","time_s","event","samples","effective_tokens"])
    write_csv(sim / "coverage.csv", (dict(**ident(m), status=m["status"], issues=m.get("issues"),
              parallel_identity=m.get("parallel_identity"), applicable_intervals_s=m.get("applicable_intervals_s"),
              error_evidence=m.get("error_evidence"),
              source=m.get("source_run")) for m in measurements))
    stage_rows, recovery_rows = [], []
    for m in measurements:
        facts = m.get("contract", {})
        killed = set()
        physical = facts.get("world_size", m["world_size"])
        active = physical
        for i, stage in enumerate(m.get("stages", [])):
            if i:
                r = m["recoveries"][i-1]
                killed.update(r.get("failed_ranks", []))
                active = len(r["active_ranks"]) if r.get("active_ranks") is not None else None
            surviving = physical-len(killed) if (i == 0 or "failed_ranks" in r) else None
            stage_rows.append(dict(**ident(m), **stage, surviving_devices=surviving, active_devices=active,
                idle_devices=surviving-active if active is not None and surviving is not None else None,
                ordinary_samples_per_s=facts["gbs"]/stage["t_s"] if stage.get("t_s") else None))
        recovery_rows.extend(dict(**ident(m), **r) for r in m.get("recoveries", []))
    write_csv(sim/"stages.csv", stage_rows)
    write_csv(sim/"recoveries.csv", recovery_rows)
    write_csv(sim/"recovery_phases.csv", (
        dict(**ident(m), **e) for m in measurements for e in m.get("native",{}).get("events",[])
        if e.get("event") in {"fault_detected","native_complete","recovery_decision_timing","recovery_decision",
                              "donor_complete","damaged_state_ready","healthy_forward_started",
                              "healthy_grad_sync_entered","recovery_step_done","recovery_metrics","recovery_peak_memory"}))
    # Same world, model, method, layout and accounting. Delta-independent no-fault
    # reference is the independently measured 1800s projection.
    for row in summary:
        reference = next((s for s in summary if s["case_id"] == "no_fault" and
            all(s[k] == row[k] for k in ("method","world_size","model_name","mode","parallel_identity","accounting"))), None)
        num = row.get("mean_samples_per_s")
        denom = reference.get("mean_samples_per_s") if reference else None
        row["relative_to_nofault_1800s"] = num/denom if num is not None and denom else None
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
                                ("sequence_tokens_per_s","Sequence positions/s")):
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
    for r in rows:
        if r["accounting"] != "with_checkpoint_saves" or r["case_id"] != "continuous4" or r["samples_per_s"] is None:
            continue
        pts = list(points(r))
        measured = all(p["effective_tokens"] is not None for p in pts)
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
