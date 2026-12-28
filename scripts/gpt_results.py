"""Compare native burst-v5 summaries. The lower row is a single-fault replay, not a measured long run."""

import argparse
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.e2e_eval.config import chain_model, layout
from experiments.e2e_eval.faults.gen_sequences import (BURST_V5_SHA256,
                                                       _burst_contract)

CONTRACT = _burst_contract(True, gpt=True)
MODELS = CONTRACT["model_specs"]
SYSTEMS = ("soft", "resihp", "chameleon", "rcclx")
HORIZONS = {7200: "2h", 3600: "1h", 2700: "45m", 1800: "30m"}
IDENTITY = ("model", "world_size", "case", "system")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y):
    return math.isfinite(x) and math.isclose(x, y, abs_tol=1e-6, rel_tol=1e-10)


def check_common_start(report: dict, model: str) -> None:
    """Check only the committed initial layout. Recovery is native to each system."""
    world = MODELS[model]["world_size"]
    initial = report.get("initial_layout", {})
    if report["system"] == "chameleon":
        replicas = initial.get("replicas", [])
        check(initial.get("version") == 2 and len(replicas) == 8 and all(
            r["num_microbatches"] == world // 2 and len(r["stages"]) == world // 8
            and all(s["tp_size"] == len(s["ranks"]) == 1 for s in r["stages"])
            for r in replicas
        ), "expected Chameleon TP1/DP8 start")
    else:
        check(initial == layout(chain_model(model, world), world, gbs=4 * world),
              "wrong common initial layout (TP8/DP2, layer ranges, ranks or microbatches)")


def measure(report, model, case, hashes, *, common=False):
    world = MODELS[model]["world_size"]
    scale = CONTRACT["scales"][str(world)]
    if common:
        check_common_start(report, model)
    gbs = scale["gbs"]
    check(report["sequence_sha256"] == BURST_V5_SHA256 and report.get("fault_stream_version", 5) == 5
          and report["world_size"] == world and report["gbs"] == gbs and case in scale["cases"]
          and report.get("initial_steps", 6) == 6 and not report.get("errors")
          and not report.get("fault_injection", {}).get("synthetic"), "invalid v5 workload")
    cache = report["cache_sha256"]
    check(re.fullmatch("[0-9a-f]{64}", cache) and hashes.setdefault((model, 0), cache) == cache,
          "cache digest mismatch")
    steps = report["steps"]
    check(12 <= len(steps) <= 15 and report["t0"]["batch_verified"], "invalid healthy prefix or horizon")
    times = []
    for i, step in enumerate(steps, 1):
        t = step["duration_s"]
        check(t > 0 and close(t, step["end_s"] - step["start_s"])
              and (i == 1 or close(step["start_s"], steps[i-2]["end_s"])), f"invalid clock at step {i}")
        batch = step["batch_sha256"]
        check(step["iteration"] == i and step["samples"] == gbs and step["sample_start"] == (i-1)*gbs
              and step["batch_verified"] and re.fullmatch("[0-9a-f]{64}", batch)
              and hashes.setdefault((model, i), batch) == batch, f"sample mismatch at step {i}")
        times.append(t)
    elapsed = math.fsum(times)
    check(close(report["total_wall_s"], elapsed) and report["total_samples"] == len(times)*gbs, "invalid totals")
    fault, = report["faults"]
    draw, = scale["cases"][case]
    check(fault["iteration"] == 7 and fault["status"] in ("ok", "selected")
          and all(fault[k] == v for k, v in draw.items())
          and fault["failed_ranks"] == draw["target_ranks"] and fault["prefix_microbatches"] > 0,
          "invalid v5 fault")
    before, after = statistics.median(times[3:6]), statistics.median(times[9:])
    reference = report["t0"]["windows"]["from_4"]
    check(reference["n"] == 3 and close(reference["median_s"], before) and close(fault["reference_step_s"], before)
          and close(fault["observed_step_s"], after) and close(fault["Q_post"], gbs/after)
          and fault["aftershock_s"] == times[7:9] and fault["t_k"] == times[9:], "invalid measurement windows")
    for stop in range(12, 16):
        window = times[9:stop]
        if statistics.pstdev(window) / statistics.mean(window) <= CONTRACT["cv_limit"]:
            break
    check(stop == len(times), "incorrect CV extension")
    prefix = fault["injection_s"] - steps[6]["start_s"]
    wall = fault["R_wall_s"]
    check(0 <= prefix < times[6] and wall > 0 and close(prefix + wall, times[6]), "invalid recovery interval")
    first12 = math.fsum(times[:12])
    return dict(cache_sha256=cache, steps=len(times), samples=len(times)*gbs, wall_s=elapsed,
                samples_per_s=len(times)*gbs/elapsed, samples_12=12*gbs, wall_12_s=first12,
                samples_per_s_12=12*gbs/first12, Q0=gbs/before, Q_post=gbs/after, prefix_s=prefix,
                R_wall_s=wall, aftershock_1_s=times[7], aftershock_2_s=times[8], high_cv=fault["high_cv"])


def collect(root):
    check(root.is_dir(), f"missing runs directory {root}")
    rows = {}
    for model, spec in MODELS.items():
        world = spec["world_size"]
        for case in CONTRACT["scales"][str(world)]["cases"]:
            for system in SYSTEMS:
                rows[model, case, system] = dict(model=model, world_size=world, case=case, system=system, status="missing")
    hashes = {}
    policies = {marker.read_text().strip() for marker in root.rglob("layout_policy.txt")}
    check(len(policies) <= 1, "collect each layout policy separately")
    for path in sorted(root.rglob("*summary.json")):
        if path.name not in ("chain_summary.json", "summary.json"):
            continue
        report = json.loads(path.read_bytes())
        if not isinstance(report, dict) or report.get("system") not in SYSTEMS:
            continue
        model = report.get("model_name", report.get("model"))
        if model not in CONTRACT["models"] and report.get("sequence_sha256") != BURST_V5_SHA256:
            continue
        try:
            case = report["sequence_id"]
            row = rows[model, case, report["system"]]
            if report["status"] == "ok" and any(f.get("contaminated") for f in report["faults"]):
                if row["status"] != "ok":
                    row.update(status="contaminated", source=str(path))
                continue
            if report["status"] != "ok":
                if row["status"] != "ok":
                    row.update(status=report["status"], source=str(path))
                continue
            check(row["status"] != "ok", "duplicate successful run")
            row.update(status="ok", source=str(path), **measure(report, model, case, hashes, common=policies == {"common"}))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}: {error}") from error
    return list(rows.values())


def replay(rows):
    """Place the signal at T/2. Credit completed recovery and aftershock batches only once."""
    for row in rows:
        if row["case"] != f"S{row['world_size']//8}":
            continue
        for budget, label in HORIZONS.items():
            result = {key: row[key] for key in (*IDENTITY, "status")}
            result.update(horizon=label, budget_s=budget)
            if row["status"] == "ok":
                remaining = budget / 2
                recovery = math.fsum(row[k] for k in ("R_wall_s", "aftershock_1_s", "aftershock_2_s"))
                if row["prefix_s"] > remaining or recovery > remaining:
                    result["status"] = "insufficient_window"
                    yield result
                    continue
                samples = ((remaining - row["prefix_s"]) * row["Q0"] + 3 * row["samples_12"] / 12
                           + (remaining - recovery) * row["Q_post"])
                result.update(estimated_samples=samples, samples_per_s=samples/budget)
            yield result


def compare(rows, metric, window):
    groups = {}
    for row in rows:
        key = row["model"], row["world_size"], row["case"], row.get("horizon", window)
        groups.setdefault(key, {})[row["system"]] = row.get(metric)
    for (model, world, case, label), rates in groups.items():
        result = dict(model=model, world_size=world, case=case, window=label)
        for system in SYSTEMS[1:]:
            if rates["soft"] and rates[system]:
                result["soft_over_" + system] = rates["soft"] / rates[system]
        if all(rates.values()):
            fastest = max(SYSTEMS[1:], key=rates.get)
            result.update(fastest_baseline=fastest, soft_over_fastest=rates["soft"]/rates[fastest])
        yield result


def plot(measured, estimates, path, policy):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(13, 6.6), layout="constrained")
    panels = figure.subplots(2, 3)
    for col, (model, spec) in enumerate(MODELS.items()):
        world = spec["world_size"]
        cases = CONTRACT["scales"][str(world)]["cases"]
        for i, (rows, labels, key) in enumerate(((measured, cases, "case"), (estimates, HORIZONS.values(), "horizon"))):
            ax = panels[i, col]
            metric = "samples_per_s_12" if i == 0 else "samples_per_s"
            values = {(r["system"], r[key]): r.get(metric) for r in rows if r["model"] == model}
            for j, (system, color) in enumerate(zip(SYSTEMS, ("#1967a5", "#ce7b29", "#178174", "#9568a4"))):
                ax.bar([x + (j-1.5)*.2 for x in range(4)],
                       [values[system, label] or math.nan for label in labels], .18, label=system, color=color)
            ax.set_xticks(range(4), labels)
            ax.set_ylim(bottom=0)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=.2)
            ax.spines[["right", "top"]].set_visible(False)
            if col == 0:
                ax.set_ylabel(("First 12 steps" if i == 0 else "Replay") + " samples/s")
            ax.set_title(f"{spec['hub'].split('/')[-1]} · {world} GPUs" if i == 0 else f"S{world//8} · midpoint fault")
    figure.legend(*panels[0, 0].get_legend_handles_labels(), ncols=4, loc="outside upper center", frameon=False)
    if policy == "soft-favorable":
        figure.supxlabel("Asymmetric layout stress test | SOFT best, baselines slowest in candidate grid")
    elif policy == "common":
        figure.supxlabel("Shared TP8 / DP2 start selected by predicted SOFT speedup · Chameleon TP1 / DP8")
    figure.savefig(path, dpi=180)


def write_report(root, output, draw=True):
    measured = collect(root)
    estimates = list(replay(measured))
    speedups = [*compare(measured, "samples_per_s", "full"), *compare(measured, "samples_per_s_12", "first12"),
                *compare(estimates, "samples_per_s", "replay")]
    output.mkdir(parents=True, exist_ok=False)

    def write(name, fields, rows):
        with (output / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    write("measured.csv", (*IDENTITY, "status", "source", "cache_sha256", "steps", "samples", "wall_s", "samples_per_s",
                           "samples_12", "wall_12_s", "samples_per_s_12", "Q0", "Q_post", "prefix_s", "R_wall_s",
                           "aftershock_1_s", "aftershock_2_s", "high_cv"), measured)
    write("replay.csv", (*IDENTITY, "status", "horizon", "budget_s", "estimated_samples", "samples_per_s"), estimates)
    write("speedups.csv", ("model", "world_size", "case", "window", "soft_over_resihp", "soft_over_chameleon",
                           "soft_over_rcclx", "fastest_baseline", "soft_over_fastest"), speedups)
    policies = {marker.read_text().strip() for marker in root.rglob("layout_policy.txt")}
    policy = next(iter(policies), "unspecified")
    (output / "layout_policy.txt").write_text(policy + "\n", encoding="ascii")
    if draw:
        plot(measured, estimates, output / "gpt.png", policy)
    print(f"{sum(r['status'] == 'ok' for r in measured)}/{len(measured)} verified runs in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing nested chain_summary.json and RCCLX summary.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-plot", action="store_true", help="write CSVs without requiring matplotlib")
    args = parser.parse_args()
    write_report(args.root, args.output, not args.no_plot)
