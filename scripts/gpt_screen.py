"""Rank candidate initial topologies on CPU with explicit, non-production timing proxies."""

import argparse
import csv
import hashlib
import json
import math
import sys
from functools import cache
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / part) for part in ("ch/src", "rh", "nx", "soft/scripts", "soft")]

from chameleon.eval_config import layout_costs, partition
from chameleon.qwen import GPTConfig, QwenConfig
from gpt_results import CONTRACT, MODELS, SYSTEMS, replay
from hygon_adapter import contract as nx
from resihp.chain_contract import calibration_path
from resihp.config import TrainConfig
from resihp.memory import estimate_memory
from resihp.plan import InfeasiblePlan, build_plan

from experiments.e2e_eval import chain_planner as cp
from experiments.e2e_eval.faults.gen_sequences import burst_trace

REFERENCE = {"g6b7": "8b", "g13b": "14b", "g30b": "32b"}
SHAPES = dict(MODELS)
for key, shape in {"8b": (36, 4096, 12288, 32), "14b": (40, 5120, 17408, 40), "32b": (64, 5120, 25600, 64)}.items():
    SHAPES[key] = dict(zip(("layers", "hidden", "ffn", "heads"), shape), kv=128, groups=8, padded_vocab_size=152576)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def choose(history, system, model, world, n):
    # Same historical architecture first, closest world next, nearest fraction lost last.
    rows = [r for r in history if r["system"] == system and r["model"] == REFERENCE[model]]
    return min(rows, key=lambda r: (abs(int(r["world"]) - world),
                                    abs(int(r["gpu_failures"]) / int(r["world"]) - n / world)))


def weight(name):
    m = SHAPES[name]
    h, q, k = m["hidden"], m["heads"] * m["kv"], m["groups"] * m["kv"]
    params = 2 * h * (q + k) + (2 if name in MODELS else 3) * h * m["ffn"]
    return params, params + 2 * 2048 * q, h * m["padded_vocab_size"]


@cache
def ch_layout(name, pp):
    m = SHAPES[name]
    cls = GPTConfig if name in MODELS else QwenConfig
    c = cls(m["padded_vocab_size"], m["hidden"], m["layers"], m["heads"], m["ffn"],
            m["groups"], 128, 4*pp, "", 15, 1e-5, recompute=True, chain=True)
    peak, parts = partition(layout_costs(c), pp, 4*pp, nonempty=True)
    return [sum(s.startswith("blocks.") for s in stage) for stage in parts], peak / 2**30


def stages(name, tp, pp, system):
    if system == "chameleon":
        return ch_layout(name, pp)[0]
    count = SHAPES[name]["layers"]
    if system == "rcclx":
        return nx.split(count, pp)
    width = math.ceil(count / pp)
    return [min(width, count - i * width) for i in range(pp)]


def cost(name, layout, batches):
    """Linear and attention work per pipeline including fill and drain."""
    _, layer, head = weight(name)
    times = [layers * layer / degree for layers, degree in layout]
    times[-1] += head / layout[-1][1]
    return sum(times) + (batches - 1) * max(times)


def stage_config(name, tp, pp):
    m = MODELS[name]
    world = m["world_size"]
    return TrainConfig(m["hidden"], m["layers"], m["heads"], 4*world, 1, 1234, tp, pp, world//(tp*pp), 15,
                    model_family="gpt3", ffn=m["ffn"], kv=128, groups=m["groups"], vocab=m["padded_vocab_size"],
                    seq=2048, dtype="bfloat16", recompute=True, checkpoint_interval=0, chain=True)


def rh_ratio(name, tp, pp, targets):
    c = stage_config(name, tp, pp)

    def weights(stages, config):
        times = {}
        for i in range(c.dp):
            layout = [(s.stage_layers, s.tp_degree) for s in stages if s.replica_id == i]
            times[i] = cost(name, layout, c.batch_size // c.dp)
        return {i: round(1e12 / t) for i, t in times.items()}

    # Isolated, explicitly uncalibrated probe; keep the real TP, PP, DP, transfer and memory constraints.
    with patch("resihp.chain_capacity.replica_capacities", weights):
        old = build_plan(c, step=0, version=0)
        new = build_plan(c, step=6, version=1, previous=old, failed_ranks=targets)
    if any(r.donor_kind == "checkpoint" for r in new.state_routes):
        return None, "no surviving peer donor"

    def wall(plan):
        costs = []
        for i in range(c.dp):
            pipeline = [s for s in plan.stages if s.replica_id == i]
            count = sum(p.replica_id == i and p.stage_id == pipeline[0].stage_id for p in plan.placements)
            costs.append(cost(name, [(s.stage_layers, s.tp_degree) for s in pipeline], count))
        return max(costs)

    return wall(old)/wall(new), ""


@cache
def tp_penalty(base, tp):
    # Historical SOFT per-layer slopes, used only as an alternative to ideal TP scaling.
    phases = json.loads(calibration_path(base).read_bytes())["compute"]
    def work(degree):
        return degree * sum(v["theta_us_per_layer"][str(degree)] for v in phases.values())
    return work(tp) / work(4)


def planner_trial(name, case, tp, pp):
    """Synthetic only. No GPT library or decision table is published by this sweep."""
    world = MODELS[name]["world_size"]
    trace = burst_trace(world, name, case)
    lib = json.loads(calibration_path(REFERENCE[name]).read_bytes())
    lib.update(model_name=name, provenance={}, recovery={}, pipeline={}, bounds={})
    table = cp.replay(name, pp, trace, trace["mtti_s"], cp.BUDGET, lib,
                      global_uniform=True, initial_tp=tp,
                      dp_sync=dict(schema="screen", model=name, dp=world//(tp*pp),
                                   bandwidth_bytes_per_s=13e9))
    event, = table["events"]
    if not event["feasible"]:
        return dict(status=event["status"])
    stages = [[(len(s["ranks"]), s["layers"]) for s in r["stages"]]
              for r in event["layout"]["replicas"]]
    passed = (event["min_copies"] > 0 and event["headroom_gib"] >= 1
              and event["predicted_recovery_peak_bytes"] <= table["recovery_limit_bytes"])
    return dict(status="candidate" if passed else "post_gate", strategy=event["strategy"],
                active_after=len(event["active_ranks"]), native_ratio=event["Q"]/table["Q0"],
                steady_gib=event["predicted_peak_bytes"]/2**30, planner_gap=event["optimality_gap"],
                recovery_gib=event["predicted_recovery_peak_bytes"]/2**30,
                planner_R_s=event["R"], microbatches=json.dumps(event["microbatches"]),
                post_layout=json.dumps(stages, separators=(",", ":")))


def screen(name, case, system, tp, pp, history):
    m = MODELS[name]
    world = m["world_size"]
    gbs = 4*world
    event, = CONTRACT["scales"][str(world)]["cases"][case]
    targets = event["target_ranks"]
    n = len(targets)
    width, dp = tp*pp, world//(tp*pp)
    a = choose(history, system, name, world, n)
    base = a["model"]
    ref_tp, ref_pp = (1, 32) if system == "chameleon" else (4, 8)
    row = dict(model=name, world_size=world, case=case, largest_cut=n == world//8, system=system, tp=tp, pp=pp, dp=dp,
               anchor=f"{base}-W{a['world']}-{a['case']}", anchor_world_mismatch=int(a["world"]) != world,
               kind="CPU_proxy", status="candidate")
    layout = stages(name, tp, pp, system)
    params, _, head = weight(name)
    peak = max(((params*count + (head if i in (0, pp-1) else 0)) / tp
                + m["hidden"] * (4*count + 2048*(i == 0) + 2*(i == pp-1))) * 18/2**30
               for i, count in enumerate(layout))
    row["initial_state_floor_gib"] = peak
    if system == "chameleon":
        peak = row["ch_initial_gib"] = ch_layout(name, pp)[1]
    elif system == "soft":
        args = cp.model_args(name, CONTRACT["scales"][str(world)]["mtti_s"])
        args.global_batch_size = gbs
        source = cp.NonuniformParallelLayout.from_dict(cp.layout(dict(cp.MODELS[name], tp=tp, pp=pp), world, gbs=gbs))
        estimator = cp.engine._memory_estimator(args, source, {})
        peak = row["soft_initial_gib"] = cp._memory(source, estimator, cp.BUDGET)["predicted_peak_gib"]
    elif system == "rcclx":
        c = stage_config(name, tp, pp)
        # Same shared stage. This is an analytical ResiHP bound, not an RCCLX admission test.
        peak = row["nx_stage_proxy_gib"] = max(estimate_memory(
            c, tp_degree=tp, stage_layers=count, micro_batches=gbs//dp, sequence_length=c.seq,
            vocab_size=c.vocab, in_flight_micro_batches=pp-i, first=i == 0, last=i == pp-1
        ).total for i, count in enumerate(layout)) / 2**30
    if peak > cp.BUDGET:
        return dict(row, status="initial_memory")
    if system == "soft" and cp.BUDGET - peak < 1:
        return dict(row, status="initial_headroom_below_1gib")
    if system == "rcclx":
        try:
            plan = nx.plan(name, case, tp, pp)
        except ValueError as exc:
            return dict(row, status=str(exc))
        row["active_after"] = plan["active"]
        ratio = (4*width + pp - 1) / (max(plan["microbatches_after"]) + pp - 1)
    elif system == "resihp":
        try:
            ratio, reason = rh_ratio(name, tp, pp, targets)
        except InfeasiblePlan as exc:
            return dict(row, status=exc.reason.code)
        if not ratio:
            return dict(row, status=reason)
    elif system == "soft":
        row.update(planner_trial(name, case, tp, pp))
        if row["status"] != "candidate":
            return row
        ratio = row["native_ratio"]
    else:
        # Dynamic TP1 repair may improve the initial pipeline balance. Preserve the measured efficiency change.
        ratio = float(a["Q_post"]) / float(a["Q0"]) * (1-n/world) / (1-int(a["gpu_failures"])/int(a["world"]))
    old = stages(base, ref_tp, ref_pp, system)
    proxy = cost(name, [(x, tp) for x in layout], 4*width)
    reference = cost(base, [(x, ref_tp) for x in old], 4*ref_tp*ref_pp)
    t0, tk = int(a["gbs"])/float(a["Q0"]), float(a["t_k_s"])
    shock = float(a["aftershock_1_s"]) + float(a["aftershock_2_s"])
    wall = float(a["R_wall_s"])
    cold = float(a["elapsed_s"]) - float(a["prefix_s"]) - wall - shock - (int(a["commits"])-23)*tk - 20*t0
    before = t0 * proxy/reference
    penalty = 1 if system == "chameleon" else tp_penalty(base, tp)
    row.update(healthy_step_s=before, post_step_s=before/ratio, startup_residual_s=cold, tp_penalty=penalty)
    scenarios = [("ideal", 1, ratio), ("e1", penalty, ratio)]
    for scenario, factor, rate in scenarios:
        healthy = before*factor
        after = healthy/rate
        prefix = event["offset"]*healthy
        recovery = wall - tk + after
        shocks = [float(a[f"aftershock_{i}_s"]) - tk + after for i in (1, 2)]
        elapsed = cold + 6*healthy + prefix + recovery + sum(shocks) + 3*after
        row[scenario+"_sps_12"] = 12*gbs/elapsed
        if scenario == "e1":
            row.update(e1_healthy_s=healthy, e1_post_s=after, e1_elapsed_s=elapsed)
        if scenario == "ideal":
            row.update(no_startup_sps_12=12*gbs/(elapsed-cold), prefix_s=prefix, R_wall_s=recovery,
                       aftershock_1_s=shocks[0], aftershock_2_s=shocks[1])
        if row["largest_cut"]:
            trial = dict(row, status="ok", samples_12=12*gbs, prefix_s=prefix, R_wall_s=recovery,
                         aftershock_1_s=shocks[0], aftershock_2_s=shocks[1], Q0=gbs/healthy, Q_post=gbs/after)
            for est in replay([trial]):
                if est["status"] == "ok":
                    row[scenario+"_sps_"+est["horizon"]] = est["samples_per_s"]
    return row


def summarize(rows):
    report = []
    for model, m in MODELS.items():
        cases = CONTRACT["scales"][str(m["world_size"])]["cases"]
        for case in cases:
            full = [r for r in rows if r["model"] == model and r["case"] == case and r["status"] == "candidate"]
            for metric in sorted({key for r in full for key in r if "_sps_" in key}):
                result = dict(model=model, case=case, metric=metric, largest_cut=case == f"S{m['world_size']//8}")
                for system in SYSTEMS:
                    options = [r for r in full if r["system"] == system and metric in r]
                    for suffix, selector in (("", max), ("_worst", min)):
                        if not options:
                            continue
                        choice = selector(options, key=lambda r: r[metric])
                        result[system+suffix+"_layout"] = f"TP{choice['tp']}PP{choice['pp']}"
                        result[system+suffix] = choice[metric]
                if all(s in result for s in SYSTEMS):
                    fastest = max(SYSTEMS[1:], key=result.get)
                    result.update(fastest=fastest, soft_over_fastest=result["soft"]/result[fastest])
                    worst = {s: result[s+"_worst"] for s in SYSTEMS[1:]}
                    result.update(fastest_of_worst=max(worst, key=worst.get),
                                  soft_over_fastest_of_worst=result["soft"]/max(worst.values()),
                                  slowest=min(worst, key=worst.get), soft_over_slowest=result["soft"]/min(worst.values()))
                report.append(result)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--burst", type=Path, default=ROOT.parent/"burst_paper_v3")
    parser.add_argument("--nx-runs", type=Path, default=ROOT.parents[2]/
                        "RCCLX_HYGON/hygon_adapter/release/NCCLX_8of9_20261228_161254/runs.csv")
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    events = args.burst / "firstcheck/events.csv"
    for path in (events, args.nx_runs, *(calibration_path(k) for k in REFERENCE.values())):
        print(path, hashlib.sha256(path.read_bytes()).hexdigest())
    history = [r for r in read(events) if r["high_cv"] == "False" and r["contaminated"] != "True"]
    history.extend(r for r in read(args.nx_runs) if r["status"] == "ok" and r["source"] == "measured"
                   and r["method"] == "direct" and r["anchor_high_cv"] == "False")
    rows = []
    for name, m in MODELS.items():
        world = m["world_size"]
        for system in SYSTEMS:
            layouts = [(1, 8), (1, 16), (1, 32)] if system == "chameleon" else [(4, 8), (8, 4), (2, 8), (8, 8)]
            for tp, pp in layouts:
                if world//(tp*pp) < 2:
                    continue
                for case in CONTRACT["scales"][str(world)]["cases"]:
                    rows.append(screen(name, case, system, tp, pp, history))
            print(name, system, flush=True)
    args.output.mkdir(exist_ok=True, parents=True)
    write(args.output/"gpt_screen.csv", rows)
    write(args.output/"gpt_comparison.csv", summarize(rows))


if __name__ == "__main__":
    main()
