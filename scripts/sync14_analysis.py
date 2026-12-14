"""CPU-only sync14 loss accounting and counterfactual search. Never exports launch tables."""

import argparse
import csv
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.e2e_eval import chain_planner as cp
from experiments.e2e_eval.config import read_json, write_json
from scripts import t3_fast as fast


def breakdown(q0, lost, idle, q, no_cross):
    """Separate physical card equivalents and the signed scaling residual, in samples/s."""
    physical = q0 * lost / 256
    unused = q0 * idle / 256
    residual = q0 - physical - unused - no_cross
    return dict(physical=physical, idle_retire_and_layout=unused + residual,
                cross=no_cross - q, idle_equivalent=unused, layout_residual=residual)


def account(table, library, legacy=False):
    """Recover idle-only components too. Check each row against the recorded Q."""
    args = cp.model_args("14b", 600)
    stack = cp.engine._cold_start_stack(args, survivors=256)
    qm = cp.engine._apply_calibration_overrides(stack, library, world_size=256, survivor_count=256)[0].qmodel
    if legacy:
        qm.c_sync_s = 0
    layout = cp.NonuniformParallelLayout.from_dict
    initial = layout(table["initial_layout"])
    q0 = prev_q = 128 / qm.t_hat(initial)
    last = breakdown(q0, 0, 0, q0, q0)
    rows = []
    for e in table["events"]:
        target = layout(e["layout"])
        times = qm.step_components(target)
        dt = sum(times.values())
        q = e["Q"]
        if not math.isclose(q * dt, 128) or len(initial.active_ranks) != 256:
            raise ValueError("calibration or workload mismatch")
        no_cross = 128 / (dt - times["cross_layout_sync_s"])
        terms = breakdown(q0, e["cumulative_lost"], len(e["idle_ranks"]), q, no_cross)
        delta = {"delta_" + k: v - last[k] for k, v in terms.items()}
        rows.append(dict(sequence=table["sequence_id"], fault=e["fault_index"], lost=e["cumulative_lost"],
                         active=len(e["active_ranks"]), idle=len(e["idle_ranks"]), retired=8-len(target.replicas),
                         strategy=e["strategy"], q0=q0, q=q, loss=prev_q-q, **terms, **delta, **times,
                         q_hide_fixed=no_cross, recovery_gib=e["predicted_recovery_peak_bytes"]/2**30))
        last, prev_q = terms, q
    return rows


def simulate(job):
    """Modify only the communication part of a private CPU process for the what-if."""
    name, variant, library = job
    original = cp.engine._apply_calibration_overrides

    def alternative(*args, **kwargs):
        stack, source = original(*args, **kwargs)
        qm = stack.qmodel
        if variant == "hide":
            qm.grad_bytes_per_s = None
        elif variant == "bf16":
            qm.grad_bytes_per_s *= 2
        else:
            raise ValueError(variant)
        return stack, source

    with patch.object(cp.engine, "_apply_calibration_overrides", alternative):
        os.environ.update({key: "0" for key in fast.RECOVERY_PROBE_ENV}, LOCAL_WORLD_SIZE="8",
                          NU_DISABLE_SPLIT_GROUP=fast.ENV["NU_DISABLE_SPLIT_GROUP"], TORCH_COMPILE_DISABLE="1")
        table = cp.replay("14b", 4, fast._trace(name)[0], 600, cp.BUDGET, library)
        gate = cp._summary(table, "simulation", True)
        rows = account(table, library)
    print(variant, name, gate["gate_ok"], rows[-1]["q"], flush=True)
    return name, variant, rows, gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "standard", "output", "legacy"):
        parser.add_argument("--" + name, required=name != "legacy", type=Path)
    args = parser.parse_args()
    library = cp.load_library(fast._library_path(args.library))
    args.output.mkdir(parents=True, exist_ok=False)
    cases = {}
    for name in fast.FORMAL:
        if args.legacy:
            old = read_json(args.legacy / "paths" / f"{name}-pp4-mtti600-hbm30.6.json")
            if old["calibration_digest"] != cp.digest(library):
                raise ValueError("legacy calibration mismatch")
            cases[name, "legacy"] = account(old, library, legacy=True)
        # This historical ablation uses the TP8/PP4, GBS128 DP2-constant control.
        file = f"paths/{name}-pp4-mtti600-hbm30.6.json"
        table = read_json(args.standard / file)
        row, = [r for r in read_json(args.standard / "summary.json")["paths"] if r["file"] == file]
        if (not row["gate_ok"] or row["digest"] != cp.digest(table)
                or table["calibration_digest"] != cp.digest(library) or table["gbs"] != 128
                or table["sequence_sha256"] != fast._trace(name)[1]
                or table["provenance"].get("dp_gradient_sync") != "measured_dp2_constant"):
            raise ValueError("expected validated historical TP8 PP4 control")
        cases[name, "standard"] = account(table, library)
    jobs = [(name, variant, library) for name in fast.FORMAL for variant in ("hide", "bf16")]
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        for name, variant, rows, gate in pool.map(simulate, jobs):
            cases[name, variant] = rows
            write_json(args.output / f"{name}-{variant}.json", dict(simulation_only=True, gate=gate, rows=rows))
    with (args.output / "events.csv").open("x", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, ["case", *cases["A-11", "standard"][0]])
        writer.writeheader()
        for (name, variant), rows in sorted(cases.items()):
            writer.writerows(dict(case=variant, **row) for row in rows)


if __name__ == "__main__":
    main()
