"""Report production recovery credit and donor-local spans without changing the raw measurements."""
import json
import math
import sys
from pathlib import Path
from statistics import mean

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.e2e_eval.config import read_json, write_json
from scripts.pinresihp_report import phases


def _event(rows, name, iteration):
    row, = [e for e in rows if e["event"] == name and e.get("iteration") == iteration]
    return row


def _grad_sync(rows, step, window):
    values = {}
    for i in [step, *window]:
        hits = [e for e in rows if e["event"] == "recovery_diagnostic_span"
                and e["name"] == "donor_grad_sync" and e["iteration"] == i]
        if not hits:
            values[i] = None
            continue
        span, = hits
        if not (_event(rows, "step_start", i)["monotonic_ns"] <= span["start_ns"] <= span["end_ns"]
                <= _event(rows, "step_end", i)["monotonic_ns"]):
            raise ValueError("gradient observation outside training step")
        fields = ("gpu_wait_ms", "host_wait_ms", "gpu_finish_ms", "bucket_wait_count",
                  "finish_count", "finish_new_dependencies")
        values[i] = {k: span.get(k) for k in fields}
        if any(v is not None and (not math.isfinite(v) or v < 0) for v in values[i].values()):
            raise ValueError("invalid gradient observation")

    gpu = {i: (v["gpu_wait_ms"] / 1000 if v and v["gpu_wait_ms"] is not None else None)
           for i, v in values.items()}
    steady = mean(gpu[i] for i in window) if all(gpu[i] is not None for i in window) else None
    delta = gpu[step] - steady if gpu[step] is not None and steady is not None else None
    return dict(recovery_gpu_wait_s=gpu[step], steady_gpu_wait_s=steady, delta_gpu_wait_s=delta,
                by_step=values)


def report(run: Path):
    spec = read_json(run / "spec.json")
    folder = run / "measurements"
    measured = read_json(folder / "measurements.json")
    if (measured["status"] != "ok" or measured["config_id"] != spec["config_id"]
            or measured["kind"] != "resihp_comparison" or spec.get("pin_resihp")
            or (spec["method"], spec["model_name"], spec["world_size"], spec["case_id"]) !=
            ("soft", "8b", 32, "single_gpu") or spec["env"]["TORCH_COMPILE_DISABLE"] != "1"
            or measured.get("overlap_grad_reduce") is not False):
        raise ValueError("expected a verified SOFT prod32 run")
    effective = measured["evidence_identity"]["effective_model"]
    if effective["timing_log_level"] != "0" or effective["nonuniform_parallel_profile_timers"] != "False":
        raise ValueError("expected timers and profile off")

    rec, = measured["recoveries"]
    stage = measured["stages"][-1]
    fault, step = rec["iteration"], rec["iteration"] + 1
    window = stage["window_iterations"]
    credit, = [s for s in measured["steps"] if s["recovery"] and not s["replay"]]
    if (rec["failed_ranks"] != [13] or fault != 2 or window != [5, 6, 7] or rec["recovery_credit_steps"] != 1
            or credit["iteration"] != step or not credit["batch_verified"] or not credit["gbs_consistent"]
            or stage["gbs"] != spec["gbs"] or not stage["gbs_consistent"] or stage["t_s"] <= 0):
        raise ValueError("inconsistent recovery credit or post-fault window")
    q = stage["gbs"] / stage["t_s"]
    g = spec["gbs"] * rec["recovery_credit_steps"]
    loss = max(0.0, rec["wall_s"] - g / q)
    if not math.isclose(loss, rec["net_s"], rel_tol=0, abs_tol=1e-9):
        raise ValueError("equivalent loss disagrees with verified net_s")

    with (folder / "events.jsonl").open(encoding="utf-8") as stream:
        trace = [json.loads(line) for line in stream]
    native = measured["native"]["events"]
    markers = [r for r in native if r["event"] == "donor_complete" and r["iteration"] == fault]
    if markers and sorted(r["observer_rank"] for r in markers) != sorted(rec["active_ranks"]):
        raise ValueError("partial donor role evidence")
    if not markers and any(e["event"] == "transfer_end" for e in trace):
        raise ValueError("missing donor role evidence")
    by_rank = {}
    for rank in sorted(r["observer_rank"] for r in markers if r["role"] == "healthy"):
        rows = [r for r in trace if r["rank"] == rank and r["attempt"] == 0]
        start = _event(rows, "fault_start", fault)
        end = _event(rows, "recovery_commit", step)
        if not end["valid"] or any(r["clock_id"] != start["clock_id"] for r in rows):
            raise ValueError(f"invalid commit or clock on rank {rank}")
        wall = (end["monotonic_ns"] - start["monotonic_ns"]) / 1e9
        parts = phases(dict(rec, timing_rank=rank, wall_s=wall), native, rows)
        # Only rebuilt ranks run a second, intra-replica migration pass.
        sent = _event(rows, "transfer_end", fault)["local_work"]
        by_rank[rank] = dict(sent_state=sent, local_wall_s=wall, phases_s=parts,
                             grad_sync=_grad_sync(rows, step, window))

    result = dict(config_id=spec["config_id"], timing_rank=rec["timing_rank"], recovery_step=step,
                  steady_window=window, R_wall_s=rec["wall_s"], G_rec_samples=g, Q_post_samples_per_s=q,
                  credit_s=g / q, R_s=loss, formula="max(0, R_wall_s - G_rec_samples / Q_post_samples_per_s)",
                  donor_ranks=[rank for rank, row in by_rank.items() if row["sent_state"]],
                  healthy_non_senders=[rank for rank, row in by_rank.items() if not row["sent_state"]],
                  by_rank=by_rank, observation_complete=bool(by_rank) and all(
                      row["grad_sync"]["delta_gpu_wait_s"] is not None for row in by_rank.values()),
                  grad_sync_scope="Exposed GPU wait within step, including queueing, exchange and redistribution. "
                                  "Wait and finish may overlap. Do not add them to wall or infer pure replica lag.")
    write_json(folder / "donor_report.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2))
