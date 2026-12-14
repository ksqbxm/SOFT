"""Separate T1-64 and T5-32 in S15 and audit the two runs against SOFT's Q model."""
import argparse
import json
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "Megatron-LM")]

from experiments.e2e_eval.planner_cpu.recovery_decision.calibration import \
    CalibrationLibrary
from experiments.e2e_eval.planner_cpu.recovery_decision.layout_gen import \
    layout_from_spec
from experiments.e2e_eval.planner_cpu.recovery_decision.stack import (
    _apply_calibration_overrides, _cold_start_stack, _model_fingerprint)


def historical_layout(counts: dict, size: int):
    """Check the fixed historical binding against each card's last model build."""
    spec = []
    for rid in range(size // 16):
        stages = []
        ranks = [r for r in range(16 * rid, 16 * rid + 16) if r != 13]
        if rid == 0:
            blocks = [(20, 8, 560370688), (30, 4, 482429440), (34, 2, 385909760), (36, 1, 1008751104)]
        else:
            blocks = [(9, 4, 589900032), (18, 4, 434186496), (27, 4, 434186496), (36, 4, 589904128)]
        start = 0
        for end, tp, params in blocks:
            if any(counts.get(rank) != params for rank in ranks[:tp]):
                raise ValueError(f"unexpected {size}-card parameter count on ranks {ranks[:tp]}")
            stages.append((start, end, tp, ranks[:tp]))
            ranks = ranks[tp:]
            start = end
        spec.append((rid, 16, stages))
    return layout_from_spec(spec)


def profile_rows(archive: Path, diagnostics: Path) -> tuple:
    """Read only rank-local profile files, preserving one clock per rank."""
    rows = defaultdict(list)
    # S15 contains a shared directory overwritten by multiple runs. Match the
    # archived files to each run independently using the last step on that card.
    parameters = defaultdict(dict)
    end = defaultdict(dict)
    clocks = defaultdict(lambda: defaultdict(dict))
    with tarfile.open(diagnostics, "r:gz") as bundle:
        for member in bundle:
            name = Path(member.name)
            if name.match("soft-8b-single_gpu-r0/attempts/0/ranks/rank-*.log"):
                run = name.parts[-6]
                if run in ("t1_soft64", "t5_soft32_split"):
                    rank = int(name.stem.split("-")[-1])
                    for line in bundle.extractfile(member):
                        if line.lstrip().startswith(b"> number of parameters on ("):
                            parameters[run][rank] = int(line.rsplit(b": ", 1)[-1])
                continue
            if not name.match("soft-8b-single_gpu-r0/measurements/events.jsonl"):
                continue
            run = name.parts[-4]
            for line in bundle.extractfile(member):
                event = json.loads(line)
                if event["event"] == "step_end" and event["iteration"] in (5, 6, 7):
                    clocks[run][event["iteration"]][event["rank"]] = event["duration_s"]
                    if event["iteration"] == 7:
                        end[event["rank"]][run] = event["wall_ns"] / 1e9
    seen = set()
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle:
            name = Path(member.name)
            if not member.isfile() or not name.match("nu_profile_rank*.jsonl"):
                continue
            rank = int(name.stem.split("rank")[-1])
            if rank in seen:
                raise ValueError(f"multiple profiles for rank {rank}")
            seen.add(rank)
            if member.size:
                matches = [run for run, t in end[rank].items() if abs(member.mtime - t) < 2]
                if matches != ["t5_soft32_split" if rank < 32 else "t1_soft64"]:
                    raise ValueError(f"unexpected profile provenance for rank {rank}: {matches}")
            for line in bundle.extractfile(member):
                row = json.loads(line)
                if row["rank"] != rank:
                    raise ValueError(f"rank mismatch in {name}")
                if row["iter"] in (4, 5, 6):
                    rows[rank, row["iter"]].append(row)
    expected = {(r, i) for r in range(64) if r != 13 for i in (4, 5, 6)}
    if set(rows) != expected:
        raise ValueError("expected S15 rank coverage at iterations 4–6")
    wall = {}
    for run, size in (("t5_soft32_split", 32), ("t1_soft64", 64)):
        wall[run] = {}
        for step in (5, 6, 7):
            records = clocks[run][step]
            if set(records) != set(range(size)) - {13}:
                raise ValueError(f"missing {run} step_end records at {step}")
            wall[run][step] = max(records.values())
    return (rows, wall, historical_layout(parameters["t5_soft32_split"], 32),
            historical_layout(parameters["t1_soft64"], 64))


def summarize(rows: dict, steps: tuple, layout) -> tuple:
    """Calculate per-rank and per-stage service with the final backward identifiable."""
    by_rank = {rank: (rep.replica_id, slot) for rep in layout.replicas
               for slot, stage in enumerate(rep.stages) for rank in stage.tp_ranks}
    stages = defaultdict(list)
    cards, wall = {}, defaultdict(list)
    for (rank, iteration), events in sorted(rows.items()):
        if iteration not in steps:
            continue
        step, = [r for r in events if r["kind"] == "step"]
        if (step["num_microbatches"] != 16 or step["stage_pairs"] != 32
                or step["sync_windows"] != sum(r["kind"] == "sync_window" for r in events)
                or step["reshard_windows"] - sum(r["kind"] == "reshard_window" for r in events)
                != step["dropped_incomplete"]):
            raise ValueError(f"incomplete S15 profile at rank {rank} step {iteration}")
        wall[iteration].append(step["wall_us"] / 1e6)
        tail = max(r["exposed_tail_us"] for r in events if r["kind"] == "sync_window")
        service = [r for r in events if r["kind"] == "stage_service"]
        expected = {(phase, m) for m in range(16) for phase in ("fwd", "bwd")}
        if len(service) != 32 or {(r["phase"], r["microbatch"]) for r in service} != expected:
            raise ValueError("missing or duplicate microbatch measurements")
        # Old profile labels kept the pre-fault TP4x9 binding.
        key = by_rank[rank]
        final, = [r["duration_us"] for r in service if r["phase"] == "bwd" and r["microbatch"] == 15]
        cards[rank, iteration] = dict(tail_ms=tail / 1e3, last_backward_ms=final / 1e3,
                                      missing_reshard=step["dropped_incomplete"],
                                      mean_pair_ms=2 * mean(r["duration_us"] for r in service) / 1e3)
        stages[key].extend(service)
    stats = {}
    for (replica, slot), values in sorted(stages.items()):
        ranks = sorted({r["rank"] for r in values})
        samples = [cards[r, i] for r in ranks for i in steps]
        stats[replica, slot] = {key: mean(row[key] for row in samples) for key in samples[0]}
        for phase in ("fwd", "bwd"):
            stats[replica, slot][phase] = median(v["duration_us"] for v in values if v["phase"] == phase)
    return layout, stats, mean(max(v) for v in wall.values()), cards


def local_prior(stats: dict) -> dict:
    """Fit only the four damaged stages from iteration 4. No step or tail fitting."""
    compute = {}
    for phase in ("fwd", "bwd"):
        theta = {str(tp): stats[0, slot][phase] / layers
                 for slot, (tp, layers) in enumerate(((8, 20), (4, 10), (2, 4), (1, 3.5)))}
        compute[phase] = dict(theta_us_per_layer=theta, delta_F_us=0.0,
                              delta_L_us={k: v * 1.5 for k, v in theta.items()})
    return dict(compute=compute)


def score(qmodel, summary: tuple) -> dict:
    """Compare local tails with the incremental critical-path term separately."""
    layout, measured, wall, _ = summary
    ready = qmodel._stage_ready(layout)
    synced = qmodel.synchronized_ready(layout, ready)
    stages = {}
    for replica in layout.replicas:
        rid = replica.replica_id
        for i, stage in enumerate(replica.stages):
            predicted = sum(qmodel.tau_of(stage, first=i == 0, last=i == len(replica.stages)-1)) * 1e3
            obs = measured.get((rid, i))
            error = predicted * 1e3 / (obs["fwd"] + obs["bwd"]) - 1 if obs else None
            stages[f"{rid}/{i}"] = dict(service_ms=predicted, median_error=error,
                                        sync_wait_ms=(synced[rid][i] - ready[rid][i]) * 1e3)
    t = qmodel.t_hat(layout)
    return dict(predicted_step_s=t, observed_step_s=wall, predicted_q=qmodel.gbs / t, observed_q=qmodel.gbs / wall,
                relative_q_error=wall/t - 1, components=qmodel.step_components(layout), stages=stages)


def audit(archive: Path, diagnostics: Path, library: Path | None) -> dict:
    """Score T5 profile clocks and the independent T1 full-step clocks separately."""
    data, wall, t5, t1 = profile_rows(archive, diagnostics)
    rows = {k: v for k, v in data.items() if k[0] < 32}
    partial = summarize({k: v for k, v in data.items() if k[0] >= 32}, (4, 5, 6), t1)
    independent = (t1, partial[1], mean(wall["t1_soft64"].values()), partial[3])
    whole = summarize(rows, (4, 5, 6), t5)
    prior_data = summarize(rows, (4,), t5)
    holdout = summarize(rows, (5, 6), t5)
    args = SimpleNamespace(num_layers=36, hidden_size=4096, num_attention_heads=32, num_query_groups=8,
                           ffn_hidden_size=12288, padded_vocab_size=152064, kv_channels=128,
                           seq_length=2048, bf16=True, global_batch_size=32, micro_batch_size=1,
                           timing_log_level=2, overlap_grad_reduce=True)
    cold = _cold_start_stack(args, survivors=31)
    prior, _ = _apply_calibration_overrides(cold, local_prior(prior_data[1]))
    result = dict(layout=whole[0].to_dict(), profile_wall_s=whole[2], step_end_s=wall["t5_soft32_split"],
                  measured={f"{r}/{s}": v for (r, s), v in whole[1].items()},
                  per_rank={f"{r}/{i}": v for (r, i), v in whole[3].items()},
                  cold=score(cold.qmodel, whole), prior_4_holdout_5_6=score(prior.qmodel, holdout),
                  calibrated=None)
    args64 = SimpleNamespace(**dict(vars(args), global_batch_size=64))
    cold64 = _cold_start_stack(args64, survivors=63)
    prior64, _ = _apply_calibration_overrides(cold64, local_prior(prior_data[1]))
    result64 = dict(layout=t1.to_dict(), step_end_s=wall["t1_soft64"], profile_rank_range=[32, 63],
                    measured={f"{r}/{s}": v for (r, s), v in partial[1].items()},
                    per_rank={f"{r}/{i}": v for (r, i), v in partial[3].items()},
                    cold=score(cold64.qmodel, independent),
                    t5_prior_4=score(prior64.qmodel, independent), calibrated=None)
    if library:
        data = CalibrationLibrary.load(str(library)).data
        if data["model_fingerprint"] != _model_fingerprint(args):
            raise ValueError("expected the 8b architecture fingerprint")
        if not all(data["compute"][phase]["theta_us_per_layer"].get(str(tp), 0) > 0
                   for phase in ("fwd", "bwd") for tp in (1, 2, 4, 8)):
            raise ValueError("incomplete E1 compute fit")
        for base, size, observed, target in ((cold, 32, whole, result), (cold64, 64, independent, result64)):
            stack, provenance = _apply_calibration_overrides(base, data, world_size=size, survivor_count=size - 1)
            target["calibrated"] = dict(hw_digest=data["hw_digest"], provenance=provenance,
                                        **score(stack.qmodel, observed))
    return {"t5_soft32_split": result, "t1_soft64_partial": result64}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--events-archive", type=Path, required=True)
    parser.add_argument("--library", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.archive, args.events_archive, args.library), indent=2, allow_nan=False))
