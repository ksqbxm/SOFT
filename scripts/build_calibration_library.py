#!/usr/bin/env python3
"""Build the recovery planner's calibration library (design doc §8).

Merges the offline-profiling artifacts into the digested library file that
``decide_recovery`` loads at fault time:

  - ``e1_fit.json`` (exp/scripts/e1_fit.py)      -> compute.{fwd,bwd}
  - ``check_timer_diff.py --json`` stdout        -> pipeline.t_residual_us
  - ``p2p_bw.json`` (multi/check_nodes/probe_p2p_bw.py)
                                                 -> comm.{p2p_idle_bytes_per_s,...}

The filename keys on the SAME architecture fingerprint + hw digest the
adapter computes at runtime (``calibration_library_path_for_args``), so what
this script writes is exactly what the planner loads. Artifacts that are
absent leave their section empty; every missing field means "keep the
cold-start analytic prior" on the consumer side. The ``recovery`` and
``bounds`` sections have no producer yet (W fitting / margin review are
future work) and stay empty here.

Usage (from the repo root):

    PYTHONPATH=Megatron-LM python scripts/build_calibration_library.py \
        [--e1-fit-json PATH] [--timer-diff-json PATH] [--p2p-bw-json PATH]

Model dims default to the Qwen3-8B anchor; pass --num-layers etc. to key a
different architecture. Run ``scripts/offline_profile.sh`` for the full
pipeline instead of invoking this by hand.
"""

import argparse
import datetime
import json
import os
import statistics
import sys
from types import SimpleNamespace

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "Megatron-LM"))

from megatron.core.recovery_decision.calibration import (  # noqa: E402
    CALIBRATION_LIBRARY_VERSION, SECTION_NAMES, hw_digest)
from hcu_megatron.features_manager.nonuniform.nonuniform_recovery_engine import (  # noqa: E402
    _model_fingerprint)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--e1-fit-json", default="exp/calibration/e1/e1_fit.json",
        help="e1_fit.py output (default: %(default)s)")
    parser.add_argument(
        "--timer-diff-json", default=None,
        help="check_timer_diff.py --json output for one steady E1 rep "
             "(optional; pipeline section stays empty without it)")
    parser.add_argument(
        "--p2p-bw-json", default="multi/check_nodes/p2p_bw.json",
        help="probe_p2p_bw.py output (default: %(default)s)")
    parser.add_argument(
        "--root", default="exp/calibration",
        help="library directory (default: %(default)s)")
    parser.add_argument("--num-layers", type=int, default=36)
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--ffn-hidden-size", type=int, default=12288)
    parser.add_argument("--num-attention-heads", type=int, default=32)
    parser.add_argument("--num-query-groups", type=int, default=8)
    parser.add_argument("--padded-vocab-size", type=int, default=151936)
    parser.add_argument("--seq-length", type=int, default=4096)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--impl", default="local", help="transformer impl tag")
    return parser.parse_args()


def _median(values):
    return statistics.median(values) if values else None


def section_compute(fit):
    compute = {}
    for phase in ("fwd", "bwd"):
        entry = (fit.get("compute") or {}).get(phase)
        if not entry:
            continue
        compute[phase] = {
            "theta_us_per_layer": entry.get("theta_us_per_layer"),
            "delta_us": entry.get("delta_us"),
            "delta_F_us": entry.get("delta_F_us"),
            "delta_L_us": entry.get("delta_L_us"),
            "linearity_worst_residual_frac": entry.get(
                "linearity_worst_residual_frac"),
            "loo_layout_max_residual_frac": entry.get(
                "loo_layout_max_residual_frac"),
        }
    return compute


def section_pipeline(fit, timer_diff):
    pipeline = {}
    if not timer_diff:
        return pipeline
    residual_fracs = [
        entry["median_residual_frac"]
        for entry in timer_diff.values()
        if entry.get("median_residual_frac") is not None
    ]
    accounted = [
        entry["median_accounted_ratio"]
        for entry in timer_diff.values()
        if entry.get("median_accounted_ratio") is not None
    ]
    walls_ms = (fit.get("step_walls_ms") or {}).values()
    med_resid = _median(residual_fracs)
    med_wall_ms = _median(list(walls_ms))
    if med_resid is not None and med_wall_ms is not None:
        # Residual fraction of the step wall, times the wall, in us.
        pipeline["t_residual_us"] = round(med_resid * med_wall_ms * 1e3, 1)
    med_accounted = _median(accounted)
    if med_accounted is not None:
        pipeline["accounted_ratio_median"] = round(med_accounted, 4)
    return pipeline


def section_comm(p2p):
    comm = {}
    idle = p2p.get("single_pair_idle_gb_s") or {}
    contended = p2p.get("single_pair_contended_gb_s") or {}
    if idle:
        comm["p2p_idle_bytes_per_s"] = round(
            _median(list(idle.values())) * 1e9, 1)
    if contended:
        comm["p2p_contended_bytes_per_s"] = round(
            _median(list(contended.values())) * 1e9, 1)
    decay = p2p.get("contended_decay_median")
    if decay is not None:
        comm["contended_decay_median"] = decay
        # Design §4-3 trigger: decay > 30% -> L2 evaluation track must
        # switch to the contended curve (advisory here; the track switch
        # itself is a reviewed code change, not a silent library update).
        comm["l2_track_verdict"] = (
            "contended" if float(decay) > 0.30 else "idle")
    return comm


def main():
    args = parse_args()

    dims = SimpleNamespace(
        num_layers=args.num_layers,
        hidden_size=args.hidden_size,
        ffn_hidden_size=args.ffn_hidden_size,
        num_attention_heads=args.num_attention_heads,
        num_query_groups=args.num_query_groups,
        padded_vocab_size=args.padded_vocab_size,
    )
    fingerprint = _model_fingerprint(dims)
    hw = hw_digest(
        seq_length=args.seq_length,
        micro_batch_size=args.micro_batch_size,
        impl=args.impl,
    )
    path = os.path.join(
        args.root, f"calibration_{fingerprint}_{hw}.json")

    fit = {}
    if os.path.exists(args.e1_fit_json):
        with open(args.e1_fit_json) as fh:
            fit = json.load(fh)

    timer_diff = {}
    if args.timer_diff_json and os.path.exists(args.timer_diff_json):
        with open(args.timer_diff_json) as fh:
            timer_diff = json.load(fh)

    p2p = {}
    if args.p2p_bw_json and os.path.exists(args.p2p_bw_json):
        with open(args.p2p_bw_json) as fh:
            p2p = json.load(fh)

    data = {
        "version": CALIBRATION_LIBRARY_VERSION,
        "hw_digest": hw,
        "model_fingerprint": fingerprint,
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    for section in SECTION_NAMES:
        data[section] = {}
    data["compute"] = section_compute(fit)
    data["pipeline"] = section_pipeline(fit, timer_diff)
    data["comm"] = section_comm(p2p)
    data["sources"] = {
        name: os.path.abspath(path_)
        for name, path_ in (
            ("e1_fit_json", args.e1_fit_json),
            ("timer_diff_json", args.timer_diff_json),
            ("p2p_bw_json", args.p2p_bw_json),
        )
        if path_ and os.path.exists(path_)
    }

    os.makedirs(args.root, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)

    filled = [s for s in SECTION_NAMES if data[s]]
    print(f"calibration library: {path}")
    print(f"sections filled: {filled or 'NONE (all cold-start priors stay)'}")
    empty = [s for s in SECTION_NAMES if not data[s]]
    if empty:
        print(f"sections empty (cold-start priors kept): {empty}")


if __name__ == "__main__":
    main()
