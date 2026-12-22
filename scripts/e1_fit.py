"""Fit TP-specific service times from E1 grid runs and score held-out layouts."""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

COEFFICIENTS = ("theta_us_per_layer", "delta_us", "delta_F_us", "delta_L_us")


def validate_reduced_steps(path, rows_by_step, context):
    """Check rank identity, every service pair and the exact source of missing windows."""
    rank = int(path.stem.split("rank")[-1])
    stages = context["stages"]
    i, stage = next((i, s) for i, s in enumerate(stages) if rank in s["ranks"])
    microbatches = 16 if context.get("model_name") in ("8b", "14b", "27b", "32b") else 32
    if context.get("num_microbatches", microbatches) != microbatches:
        raise ValueError(f"{path}: unexpected microbatch count")
    expected = {(phase, j) for phase in ("fwd", "bwd") for j in range(microbatches)}
    if set(rows_by_step) != set(range(3, 10)):
        raise ValueError(f"{path}: expected profile iterations 3..9")
    for iteration, rows in rows_by_step.items():
        for row in rows:
            if (row["rank"], row["replica_id"], row["stage_id"], row["local_pp_size"],
                    row["layer_start"], row["layer_end"], row["tp"], row["num_microbatches"],
                    row["first_stage"], row["last_stage"]) != (
                    rank, 0, i, len(stages), *stage["layers"], stage["tp_size"], microbatches,
                    int(i == 0), int(i == len(stages) - 1)):
                raise ValueError(f"{path}: profile layout mismatch at step {iteration}")
        step, = (r for r in rows if r["kind"] == "step")
        service = [r for r in rows if r["kind"] == "stage_service"]
        if (step["stage_pairs"] != len(service) or len(service) != len(expected)
                or {(r["phase"], r["microbatch"]) for r in service} != expected
                or any(not 0 < r["duration_us"] < float("inf") for r in service)
                or not 0 < step["wall_us"] < float("inf")
                or step["sync_windows"] != sum(r["kind"] == "sync_window" for r in rows)
                or step["reshard_windows"] != step["dropped_incomplete"] + sum(
                    r["kind"] == "reshard_window" for r in rows)):
            raise ValueError(f"{path}: incomplete service at step {iteration}")
        yield from rows


def records(run, context):
    files = sorted(run.glob("profile_rank*.jsonl"))
    expected = {f"profile_rank{i}.jsonl" for i in range(context["nodes"] * 8)}
    if {p.name for p in files} != expected:
        raise ValueError(f"{run}: missing or unexpected rank profiles")
    for p in files:
        with p.open(encoding="utf-8") as stream:
            if "stages" in context:
                rows_by_step = defaultdict(list)
                for line in stream:
                    row = json.loads(line)
                    rows_by_step[row["iter"]].append(row)
                yield from validate_reduced_steps(p, rows_by_step, context)
                continue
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
    import numpy as np
    from scipy.optimize import nnls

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
    import numpy as np

    digests = set()
    fingerprints = set()
    train = defaultdict(list)
    holdout = defaultdict(list)
    layout_paths = (root / "layouts.txt").read_text(encoding="utf-8").splitlines()
    names = [Path(p).parent.name for p in layout_paths]
    reduced = any(name.endswith(("-A", "-B", "-C", "-D", "-E")) for name in names)
    repeats = {}
    model_name = None
    if reduced:
        from e1_grid import CHAIN_GRIDS, CHAIN_MODEL, IMAGE, REDUCED, model_dims, reduced_layout

        model_name = CHAIN_MODEL.get(names[0])
        if names != list(CHAIN_GRIDS[model_name] if model_name else REDUCED):
            raise ValueError("expected the complete reduced E1 grid")
    required_flags = {"overlap_grad_reduce": str(not model_name), "timing_log_level": "2"}
    if model_name:
        from experiments.e2e_eval.planner_cpu.recovery_decision.stack import _model_fingerprint

        expected_model = _model_fingerprint(model_dims(model_name + "-control"))
        required_flags.update(global_batch_size="16", recompute_granularity="full",
                              recompute_method="uniform", recompute_num_layers="1")
        hardware_env = None
        priors = None
    elif reduced:
        priors = json.loads(Path(__file__).with_name("e1_priors_v1.json").read_text(encoding="utf-8"))
        if priors["version"] != 1 or len(priors["samples"]) != 7:
            raise ValueError("unexpected diagnostic prior schema")
        for point in priors["samples"]:
            role = point["layers"], point["first"], point["last"]
            for phase in ("fwd", "bwd"):
                train[phase, point["tp"], role].append(point[f"{phase}_us"])
    for layout_path in map(Path, layout_paths):
        layout = layout_path.parent.name
        runs = sorted((root / "raw" / layout).glob("*/done"))
        if reduced:
            expected = ["r1", "r2"] if layout.startswith("fitting-") else ["r1"]
            if [p.parent.name for p in runs] != expected:
                raise ValueError(f"{layout}: expected completed repeats {expected}")
        if not runs:
            raise ValueError(f"{layout}: no completed repeats")
        for marker in runs:
            context = json.loads((marker.parent / "context.json").read_text())
            if context["layout"] != layout or context["compile_disable"] != "1":
                raise ValueError(f"wrong measurement context: {marker.parent}")
            # validate_recovery_startup emits the resolved model/hw pair after
            # tokenizer initialization. Require live evidence for every repeat.
            with (marker.parent / "train.log").open(encoding="utf-8", errors="replace") as log:
                identities = set()
                flags = set()
                for line in log:
                    if "recovery calibration " in line:
                        identities.update(re.findall(r"calibration_([a-f0-9]{16})_([a-f0-9]{16})\.json", line))
                    if reduced:
                        flags.update((key, value) for key, value in re.findall(r"\b(\w+)\s+\.+\s+(\w+)", line)
                                     if key in required_flags)
            if reduced and flags != set(required_flags.items()):
                raise ValueError(f"{marker.parent}: incompatible diagnostic flags {flags}")
            if len(identities) != 1:
                raise ValueError(f"{marker.parent}: no unique post-tokenizer calibration fingerprint")
            model, actual_hw = identities.pop()
            if actual_hw != context["hw_digest"]:
                raise ValueError(f"{marker.parent}: runtime hardware fingerprint differs from launcher")
            fingerprints.add(model)
            digests.add(actual_hw)
            if reduced:
                if model_name:
                    if (model != expected_model or context["image"] != IMAGE or context.get("model_name") != model_name
                            or context.get("num_microbatches") != 16):
                        raise ValueError(f"{marker.parent}: incompatible {model_name} measurement context")
                    if hardware_env is not None and hardware_env != context["hardware_env"]:
                        raise ValueError("mixed E1 hardware environments")
                    hardware_env = context["hardware_env"]
                elif ((model, actual_hw, context["image"]) !=
                      (priors["required_b7_model"], priors["required_b7_hw"], priors["image"])):
                    raise ValueError(f"{marker.parent}: incompatible diagnostic priors")
                actual = json.loads(layout_path.read_text(encoding="utf-8"))
                expected_layout = reduced_layout(layout).to_dict()
                stages = expected_layout["replicas"][0]["stages"]
                if (actual != expected_layout or context.get("stages") != stages
                        or context["nodes"] * 8 != sum(s["tp_size"] for s in stages)):
                    raise ValueError(f"{layout}: unexpected collection layout")
                services = defaultdict(list)
            dest = train if layout.startswith("fitting-") else holdout
            for row in records(marker.parent, context):
                if row["kind"] == "stage_service":
                    role = (row["layer_end"] - row["layer_start"], row["first_stage"], row["last_stage"])
                    key = row["phase"], row["tp"], role
                    if reduced:
                        if row["microbatch"] != row["num_microbatches"] - 1:
                            services[key].append(row["duration_us"])
                    else:
                        dest[key].append(row["duration_us"])
            if reduced:
                label = f"{layout}/{marker.parent.name}"
                repeats[label] = {}
                for (phase, width, role), values in services.items():
                    # Additional filler segments are checks, not fitting points.
                    used = bool(model_name) or dest is holdout or (width, role) not in {
                        (4, (21, 0, 1)), (1, (3, 0, 0)), (2, (5, 0, 0))}
                    value = median(values)
                    purpose = "holdout" if dest is holdout else ("fit" if used else "check")
                    repeats[label][f"{phase}/{width}/{role}"] = dict(median_us=value, purpose=purpose)
                    if used:
                        dest[phase, width, role].append(value)
    if len(digests) != 1 or len(fingerprints) != 1 or not holdout:
        raise ValueError("expected a single hardware fingerprint and independent holdout measurements")
    compute = fit(train)
    errors = []
    for (phase, tp, (layers, first, last)), values in holdout.items():
        coeff = [compute[phase][key][str(tp)] for key in COEFFICIENTS]
        predicted = np.dot(coeff, [layers, 1, first, last])
        observed = median(values)
        errors.append(float(abs(predicted - observed) / observed))
    extra = {}
    if reduced:
        extra = dict(reduced=True, diagnostic_priors=priors, repeat_services=repeats,
                     timing_log_level=2, overlap_grad_reduce=not model_name)
        if model_name:
            extra.update(model_name=model_name, hardware_env=hardware_env, recompute_granularity="full",
                         image=IMAGE, num_microbatches=16)
    return dict(hw_digest=digests.pop(), model_fingerprint=fingerprints.pop(), compute=compute, **extra,
                holdout_stage_median_relative_error=median(errors),
                holdout_stage_max_relative_error=max(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    (args.root / "e1_fit.json").write_text(json.dumps(fit_grid(args.root), indent=2), encoding="utf-8")
