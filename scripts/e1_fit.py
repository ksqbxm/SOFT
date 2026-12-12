"""Fit TP-specific service times from completed 8B grid runs and score held-out layouts."""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import nnls

COEFFICIENTS = ("theta_us_per_layer", "delta_us", "delta_F_us", "delta_L_us")


def records(run, context):
    files = sorted(run.glob("profile_rank*.jsonl"))
    expected = {f"profile_rank{i}.jsonl" for i in range(context["nodes"] * 8)}
    if {p.name for p in files} != expected:
        raise ValueError(f"{run}: missing or unexpected rank profiles")
    for p in files:
        with p.open(encoding="utf-8") as stream:
            seen_step = False
            for line in stream:
                row = json.loads(line)
                if row["kind"] == "step":
                    if row["dropped_incomplete"]:
                        raise ValueError(f"{p}: incomplete service timers at iteration {row['iter']}")
                    seen_step = True
                yield row
            if not seen_step:
                raise ValueError(f"{p}: no completed measured steps")


def fit(samples):
    result = {phase: {key: {} for key in COEFFICIENTS} for phase in ("fwd", "bwd")}
    for phase, entry in result.items():
        for tp in (1, 2, 4, 8):
            groups = {role: values for (kind, width, role), values in samples.items()
                      if kind == phase and width == tp}
            if not groups:
                raise ValueError(f"{phase} TP{tp}: no stage_service records")
            x = np.array([[layers, 1, first, last] for layers, first, last in groups])
            y = np.array([median(values) for values in groups.values()])
            if np.linalg.matrix_rank(x) != 4 or not np.all(np.isfinite(y) & (y > 0)):
                raise ValueError(f"{phase} TP{tp}: three role effects and layer slope are not identifiable")
            coeff, _ = nnls(x, y)
            if coeff[0] <= 0:
                raise ValueError(f"{phase} TP{tp}: no positive fitted layer cost")
            for name, val in zip(COEFFICIENTS, coeff):
                entry[name][str(tp)] = float(val)
    return result


def fit_grid(root):
    digests = set()
    fingerprints = set()
    train = defaultdict(list)
    holdout = defaultdict(list)
    layout_paths = (root / "layouts.txt").read_text(encoding="utf-8").splitlines()
    for layout_path in map(Path, layout_paths):
        layout = layout_path.parent.name
        runs = sorted((root / "raw" / layout).glob("*/done"))
        if not runs:
            raise ValueError(f"{layout}: no completed repeats")
        for marker in runs:
            context = json.loads((marker.parent / "context.json").read_text())
            if context["layout"] != layout or context["compile_disable"] != "1":
                raise ValueError(f"wrong measurement context: {marker.parent}")
            # validate_recovery_startup emits the resolved model/hw pair after
            # tokenizer initialization. Require live evidence for every repeat.
            with (marker.parent / "train.log").open(encoding="utf-8", errors="replace") as log:
                identities = {match.groups() for line in log if "recovery calibration " in line
                              for match in re.finditer(r"calibration_([a-f0-9]{16})_([a-f0-9]{16})\.json", line)}
            if len(identities) != 1:
                raise ValueError(f"{marker.parent}: no unique post-tokenizer calibration fingerprint")
            model, actual_hw = identities.pop()
            if actual_hw != context["hw_digest"]:
                raise ValueError(f"{marker.parent}: runtime hardware fingerprint differs from launcher")
            fingerprints.add(model)
            digests.add(actual_hw)
            dest = train if layout.startswith("fitting-") else holdout
            for row in records(marker.parent, context):
                if row["kind"] == "stage_service":
                    role = (row["layer_end"] - row["layer_start"], row["first_stage"], row["last_stage"])
                    dest[row["phase"], row["tp"], role].append(row["duration_us"])
    if len(digests) != 1 or len(fingerprints) != 1 or not holdout:
        raise ValueError("expected a single hardware fingerprint and independent holdout measurements")
    compute = fit(train)
    errors = []
    for (phase, tp, (layers, first, last)), values in holdout.items():
        coeff = [compute[phase][key][str(tp)] for key in COEFFICIENTS]
        predicted = np.dot(coeff, [layers, 1, first, last])
        observed = median(values)
        errors.append(float(abs(predicted - observed) / observed))
    return dict(hw_digest=digests.pop(), model_fingerprint=fingerprints.pop(), compute=compute,
                holdout_stage_median_relative_error=median(errors),
                holdout_stage_max_relative_error=max(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    (args.root / "e1_fit.json").write_text(json.dumps(fit_grid(args.root), indent=2), encoding="utf-8")
