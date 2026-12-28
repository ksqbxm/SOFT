"""Paired DP2 probe for cross-layout gradient synchronization."""

import hashlib
import math
import os
import runpy
import statistics
import sys
import time
from pathlib import Path

from experiments.e2e_eval.config import (
    DENSE_GPT,
    MODELS,
    ROOT,
    digest,
    read_json,
    train_argv,
    validate_train_argv,
    vocabulary,
    write_json,
)

CONTROL = ((8, 20), (8, 20))
SHAPES = {
    "control": CONTROL,
    "narrow": ((8, 20), (4, 9), (1, 3), (1, 3), (2, 5)),
    "holdout": ((4, 9), (2, 5), (1, 3), (1, 3), (8, 20)),
}
MODEL_SHAPES = {
    "g6b7": {
        "control": ((4, 8),) * 4,
        "narrow": ((8, 16), (4, 8), (1, 2), (1, 2), (2, 4)),
        "holdout": ((4, 8), (2, 4), (1, 2), (1, 2), (8, 16)),
    },
    "g13b": {
        "control": ((4, 10),) * 4,
        "narrow": ((8, 20), (4, 9), (1, 3), (1, 3), (2, 5)),
        "holdout": ((4, 9), (2, 5), (1, 3), (1, 3), (8, 20)),
    },
    "g30b": {
        "control": ((4, 8),) * 6,
        "narrow": ((8, 16), (4, 8), (1, 2), (1, 2), (2, 4), (4, 8), (4, 8)),
        "holdout": ((4, 8), (2, 4), (1, 2), (1, 2), (4, 8), (4, 8), (8, 16)),
    },
    "14b": SHAPES,
    "8b": {
        "control": ((4, 9),) * 4,
        "narrow": ((8, 18), (4, 9), (1, 2), (1, 2), (2, 5)),
        "holdout": ((4, 9), (2, 5), (1, 2), (1, 2), (8, 18)),
    },
    "32b": {
        "control": ((4, 8),) * 8,
        "narrow": ((4, 8), (4, 8), (8, 16), (4, 8), (1, 2), (1, 2), (2, 4), (4, 8), (4, 8)),
        "holdout": ((4, 8), (2, 4), (1, 2), (1, 2), (4, 8), (4, 8), (4, 8), (4, 8), (8, 16)),
    },
}
RUNS = [(name, repeat) for repeat in (1, 2) for name in (SHAPES if repeat == 1 else reversed(SHAPES))]
ITERS = 10
REUSE = (("control", 1), ("narrow", 1))


def _world(model: str) -> int:
    return 2 * sum(tp for tp, _ in MODEL_SHAPES[model]["control"])


def layout(name: str, model: str = "14b") -> dict:
    """Keep the first replica and sample allocation unchanged in all runs."""
    replicas = []
    shapes = MODEL_SHAPES[model]
    for rid, shape in enumerate((shapes["control"], shapes[name])):
        rank, lo = _world(model) // 2 * rid, 0
        stages = []
        for width, layers in shape:
            stages.append(dict(layers=[lo, lo + layers], ranks=list(range(rank, rank + width)), tp_size=width))
            rank += width
            lo += layers
        replicas.append(dict(replica_id=rid, num_microbatches=16, stages=stages))
    return dict(version=2, replicas=replicas)


def reuse_pair(source: Path, out: Path, library: Path) -> None:
    """Copy only the two completed r1 measurements and validate the exact bytes used in the fit."""
    source = source.resolve(strict=True)
    if (source / "sync14").is_dir():
        source /= "sync14"
    files = list(library.glob("calibration_*.json"))
    if len(files) != 1:
        raise ValueError(f"expected exactly one E1 library under {library}")
    base = digest(read_json(files[0]))
    hashes = {}
    for name, repeat in REUSE:
        relative = Path("raw") / name / f"r{repeat}"
        target = out / relative
        target.mkdir(parents=True, exist_ok=False)
        for filename in ["layout.json", *(f"rank-{r}.json" for r in range(32))]:
            data = (source / relative / filename).read_bytes()
            with (target / filename).open("xb") as stream:
                stream.write(data)
            hashes[(relative / filename).as_posix()] = hashlib.sha256(data).hexdigest()
        if summarize(target, name)["base_digest"] != base:
            raise ValueError(f"{source / relative}: base library differs from the resumed run")
        print("Verified sync14", source / relative, "32 ranks x 10 steps", flush=True)
    origin = source.parent / "source.json"
    write_json(out / "reused.json", dict(source=str(source), base_digest=base, sha256=hashes,
              provenance=read_json(origin) if origin.is_file() else None), fsync=True)


def overlap_baseline(source: Path, library: Path) -> dict:
    """Check both off repeats against their fit and the requested, unfitted E1 input."""
    source = source.resolve(strict=True)
    if (source / "sync14").is_dir():
        source /= "sync14"
    report = read_json(source / "report.json")
    files = list(library.glob("calibration_*.json"))
    window = list(range(4, ITERS + 1))
    if (report["status"] != "ok" or report["window"] != window or len(files) != 1
            or digest(read_json(files[0])) != report["base_digest"]):
        raise ValueError("expected successful sync14 off fit with the same window and base library")
    comparison = dict(status="ok", mode="overlap", source=str(source), base_digest=report["base_digest"],
                      window=window, unit="seconds", summary={}, runs={},
                      exposed_definition="max(done_s) - max(ready_s) at finalize, excludes earlier hook stalls")
    for name, _ in REUSE:
        repeats = [summarize(source / "raw" / name / rep, name) for rep in ("r1", "r2")]
        if repeats != report["runs"][name] or any(r["base_digest"] != report["base_digest"] for r in repeats):
            raise ValueError(f"{source}: {name} raw ranks disagree with off report")
        off = [{k: row[k] for k in ("step_s", "exposed_s")} for row in repeats]
        comparison["summary"][name] = dict(off_r1=off[0], off_r2=off[1], off_median={
            k: statistics.median(row[k] for row in off) for k in off[0]})
    return comparison


def collect(suite, model: str = "14b") -> None:
    """Use the same allocation, index preflight, agent and cleanup as E1."""
    from scripts.chain_stages import CPU_ENV

    out = suite.root / ("sync14" if model == "14b" else f"sync{model}")
    extra = () if model == "14b" else (model,)
    resume = getattr(suite, "resume_sync14", None)
    control = getattr(suite, "overlap_control", None)
    if model != "14b" and (resume is not None or control is not None):
        raise ValueError("resume and overlap apply only to sync14")
    if resume is not None:
        reuse_pair(resume, out, suite.library)
    overlap = control is not None
    if overlap:
        comparison = overlap_baseline(control, suite.library)
    program = "scripts/sync14_probe.py"
    suite.step(1, out / "check.log", program, "check", suite.library, *extra, env=CPU_ENV)
    spec = dict(model_name=model, model=dict(MODELS[model], tp=1, pp=1), gbs=32, recompute=True, method="soft",
                mode="smoke" if overlap else "formal", seed=1234, faults=[], train_iters=ITERS,
                overlap_grad_reduce=overlap,
                recovery_calibration_mode="require", recovery_calibration_root=suite.library,
                recovery_mtti_seconds=600, index_cache_policy=suite.index_cache_policy)
    for name, repeat in (REUSE if overlap else RUNS):
        if resume is not None and (name, repeat) in REUSE:
            continue
        run = out / "raw" / name / f"r{repeat}"
        write_json(run / "layout.json", layout(name, model))
        argv = train_argv(spec, run, run)
        if model != "14b":
            # Match the E1 and main-chain vocab even when control has only TP4.
            tp = max(width for width, _ in MODEL_SHAPES[model][name])
            argv += ["--make-vocab-size-divisible-by", str(1024 // tp)]
        if overlap:
            # As in S15, omitting the SOFT "off" override enables the nonuniform hooks.
            argv.append("--overlap-grad-reduce")
            validate_train_argv(spec, argv)
        suite.step(_world(model) // 8, run / "train.log", "torchrun", program, "worker", run, *argv,
                   env={"SOFT_INDEX_CACHE_POLICY": suite.index_cache_policy})
        if not suite.dry:
            result = summarize(run, name, model, overlap=overlap)
            if overlap:
                if result["base_digest"] != comparison["base_digest"]:
                    raise ValueError(f"{run}: different E1 base library")
                comparison["runs"][name] = result
                row = comparison["summary"][name]
                row["no_early_dispatch_steps"] = [
                    sample["step"] for sample in result["steps"][3:] if not sample["ranks_dispatching_early"]]
                row["on"] = {k: result[k] for k in row["off_r1"]}
                for key in ("off_r1", "off_median"):
                    row[f"on_minus_{key}"] = {k: v - row[key][k] for k, v in row["on"].items()}
                print("sync14", name, row, flush=True)
    if overlap:
        if not suite.dry:
            write_json(out / "report.json", comparison, fsync=True)
        return  # This A/B probe must never publish a calibration.
    suite.step(1, out / "fit.log", program, "fit", out, suite.library, *extra, env=CPU_ENV)
    if not suite.dry:
        report = read_json(out / "report.json")
        if report["status"] != "ok" or not any((out / "library").glob("calibration_*.json")):
            raise ValueError(f"{out.name} missing calibration")


def worker(run: Path, argv: list[str]) -> None:
    """Patch only this diagnostic process. Time the device-side finalization frontier."""
    overlap = "--overlap-grad-reduce" in argv
    script = str(ROOT / "pretrain_gpt_nu.py")
    sys.argv = [script, *argv]
    module = runpy.run_path(script, run_name="sync14_bootstrap")

    import torch
    from megatron.training import get_args

    from experiments.e2e_eval.dataset_helpers import check
    from hcu_megatron.training import training_nu

    check()
    runtime = module["NonuniformParallelRuntime"]
    original_finalize = runtime.finalize_model_grads
    original_finish = runtime._finish_ready_sync_plans
    original_step = training_nu.train_step
    original_log = training_nu.training_log
    rows, marks = [], {}
    rank = int(os.environ["RANK"])

    def step(*args, **kwargs):
        cfg = get_args()
        if (cfg.curr_iteration != len(rows) or cfg.global_batch_size != 32 or cfg.micro_batch_size != 1
                or cfg.overlap_grad_reduce != overlap or cfg.nonuniform_overlap_grad_reduce != ("on" if overlap else "off")
                or cfg.timing_log_level or cfg.recompute_granularity != "full"
                or cfg.sequence_parallel or torch.distributed.get_world_size() != world
                or cfg.padded_vocab_size != vocabulary(cfg.recovery_calibration_data["model_name"])):
            raise ValueError("unexpected DP2 training context")
        model = cfg.recovery_calibration_data["model_name"]
        if model in DENSE_GPT and (cfg.qk_layernorm or cfg.swiglu or cfg.normalization != "LayerNorm"
                or cfg.position_embedding_type != "learned_absolute" or cfg.num_query_groups != cfg.num_attention_heads):
            raise ValueError(f"unexpected {model} attention configuration")
        marks.clear()
        for key in ("start", "ready", "done"):
            marks[key] = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        torch.distributed.barrier()
        torch.cuda.synchronize()
        marks["wall"] = time.perf_counter()
        marks["start"].record()
        result = original_step(*args, **kwargs)
        if result[1] or "finished" not in marks:
            raise ValueError("sync14 requires a committed step and a gradient exchange")
        return result

    def finalize(self, *args, **kwargs):
        if (not overlap and self._dispatched_sync_plan_count) or "entered" in marks:
            raise ValueError("sync14 expects all gradient exchange during one finalization")
        if not rows and digest(self.topology.layout.to_dict()) != runtime_layout:
            raise ValueError("unexpected sync14 rank layout")
        marks["entered"] = True
        marks["windows_before_finalize"] = self._next_grad_exchange_window_idx
        marks["ready"].record()
        return original_finalize(self, *args, **kwargs)

    def finish(self):
        original_finish(self)
        # complete_grad_sync_epoch calls this method again after gradient scaling.
        if "entered" in marks and "finished" not in marks:
            if not self._dispatched_sync_plan_count:
                raise ValueError("no gradient plans dispatched")
            marks["done"].record()
            marks["windows_total"] = self._next_grad_exchange_window_idx
            marks["finished"] = True

    def log(*args, **kwargs):
        result = original_log(*args, **kwargs)
        torch.cuda.synchronize()
        rows.append(dict(step=len(rows) + 1, step_s=time.perf_counter() - marks["wall"],
                         ready_s=marks["start"].elapsed_time(marks["ready"]) / 1000,
                         done_s=marks["start"].elapsed_time(marks["done"]) / 1000,
                         windows_before_finalize=marks["windows_before_finalize"], windows_total=marks["windows_total"],
                         samples=get_args().consumed_train_samples))
        if len(rows) == ITERS:
            base = get_args().recovery_calibration_data
            write_json(run / f"rank-{rank}.json", dict(rank=rank, base_digest=digest(base),
                       layout=runtime_layout, steps=rows, overlap_grad_reduce=get_args().overlap_grad_reduce), fsync=True)
        return result

    raw = read_json(run / "layout.json")
    world = sum(stage["tp_size"] for replica in raw["replicas"] for stage in replica["stages"])
    runtime_layout = digest(raw)
    runtime.finalize_model_grads = finalize
    runtime._finish_ready_sync_plans = finish
    training_nu.train_step, training_nu.training_log = step, log
    runpy.run_path(script, run_name="__main__")


def summarize(run: Path, name: str, model: str = "14b", *, overlap: bool = False) -> dict:
    """Take the last synchronized device finish minus the last device ready, per step."""
    expected = layout(name, model)
    if read_json(run / "layout.json") != expected:
        raise ValueError(f"{run}: changed layout")
    ranks = [read_json(run / f"rank-{r}.json") for r in range(_world(model))]
    base = ranks[0]["base_digest"]
    for r, rank in enumerate(ranks):
        if (rank["rank"] != r or rank["layout"] != digest(expected) or rank["base_digest"] != base
                or rank.get("overlap_grad_reduce", False) is not overlap or len(rank["steps"]) != ITERS):
            raise ValueError(f"{run}: incomplete or mismatched rank {r}")
    samples = []
    for i, events in enumerate(zip(*(rank["steps"] for rank in ranks)), 1):
        for event in events:
            if (event["step"] != i or event["samples"] != i * 32
                    or not 0 < event["ready_s"] <= event["done_s"] <= event["step_s"] + .001
                    or (not overlap and event["ready_s"] == event["done_s"])
                    or not math.isfinite(event["step_s"])):
                raise ValueError(f"{run}: invalid step {i}")
        if overlap:
            # Keep a zero count as evidence that the flag did not achieve early dispatch.
            if any(not 0 <= e["windows_before_finalize"] <= e["windows_total"] for e in events):
                raise ValueError(f"{run}: invalid gradient window counts at step {i}")
        start = max(e["ready_s"] for e in events)
        end = max(e["done_s"] for e in events)
        samples.append(dict(step=i, step_s=max(e["step_s"] for e in events), exposed_s=end - start,
                            slowest_local_s=max(e["done_s"] - e["ready_s"] for e in events),
                            last_ready_rank=max(range(len(ranks)), key=lambda r: events[r]["ready_s"]),
                            last_done_rank=max(range(len(ranks)), key=lambda r: events[r]["done_s"])))
        if overlap:
            samples[-1]["ranks_dispatching_early"] = sum(e["windows_before_finalize"] > 0 for e in events)
    return dict(base_digest=base, steps=samples,
                **{k: statistics.median(s[k] for s in samples[3:]) for k in ("step_s", "exposed_s")})


def cpu_modules():
    """Import the exact check/fit dependencies without loading the training stack."""
    from experiments.e2e_eval import chain_planner
    from experiments.e2e_eval.planner_cpu.recovery_decision.calibration import hw_digest

    return chain_planner, hw_digest


def base_data(library: Path, model: str = "14b") -> dict:
    """Check the E1 source before consuming a GPU allocation or publishing a fit."""
    cp, hw_digest = cpu_modules()
    data = cp.load_library(library, model=model)
    if (data["provenance"]["cross_layout_sync"] != "prior"
            or data["hw_digest"] != hw_digest(seq_length=2048, micro_batch_size=1)):
        raise ValueError(f"sync probe requires an unmodified {model} E1 library for this hardware")
    return data


def fit(out: Path, library: Path, model: str = "14b") -> None:
    """Invert the planner's monotone critical path for the measured extra exposed seconds."""
    cp, _ = cpu_modules()
    data = base_data(library, model)
    identity = digest(data)
    runs = {}
    for name, repeat in RUNS:
        result = summarize(out / "raw" / name / f"r{repeat}", name, model)
        if result["base_digest"] != identity:
            raise ValueError("DP2 base library differs between training and fitting")
        runs.setdefault(name, []).append(result)
    summary = {name: {k: statistics.median(r[k] for r in repeats) for k in ("step_s", "exposed_s")}
               for name, repeats in runs.items()}
    args = cp.model_args(model, 600)
    args.global_batch_size = 32
    cold = cp.engine._cold_start_stack(args, survivors=_world(model))
    qmodel = cp.engine._apply_calibration_overrides(cold, data)[0].qmodel
    layouts = {name: cp.NonuniformParallelLayout.from_dict(layout(name, model)) for name in SHAPES}
    for name, row in summary.items():
        row.update(step_delta_s=row["step_s"] - summary["control"]["step_s"],
                   exposed_delta_s=row["exposed_s"] - summary["control"]["exposed_s"],
                   prior=qmodel.step_components(layouts[name]))
    target = summary["narrow"]["exposed_delta_s"]
    report = dict(status="unfitted", base_digest=identity, summary=summary, runs=runs,
                  window=[4, 5, 6, 7, 8, 9, 10], unit="seconds")
    # Same TP and layer cuts throughout. This is exposed DP finalization,
    # including packing, dispatch and waits, not an isolated collective kernel.
    observed = summary["control"]["exposed_s"]
    prior = summary["control"]["prior"]["baseline_sync_s"]
    report["dp_control"] = dict(
        repeats_s=[row["exposed_s"] for row in runs["control"]], exposed_s=observed,
        prior_s=prior, prior_minus_observed_s=prior - observed,
        relative_error=prior / observed - 1 if observed > 0 else None,
    )
    print("Homogeneous DP2 exposure", report["dp_control"], flush=True)
    write_json(out / "report.json", report)

    def predict(bandwidth):
        qmodel.grad_bytes_per_s = bandwidth
        return qmodel.step_components(layouts["narrow"])["cross_layout_sync_s"]

    lo, hi = 1e6, 1e15
    if not predict(hi) < target < predict(lo):
        raise ValueError("unidentifiable cross-layout bandwidth, inspect report.json")
    for _ in range(48):
        mid = math.sqrt(lo * hi)
        if predict(mid) > target:
            lo = mid
        else:
            hi = mid
    qmodel.grad_bytes_per_s = hi
    qmodel.c_sync_s, qmodel.rho_sync = observed, 1.0
    for name, row in summary.items():
        components = qmodel.step_components(layouts[name])
        row.update(fitted=components, predicted_step_s=sum(components.values()),
                   exposed_delta_error_s=components["cross_layout_sync_s"] - row["exposed_delta_s"])
    for row in summary.values():
        prediction = row["predicted_step_s"] - summary["control"]["predicted_step_s"]
        row.update(predicted_step_delta_s=prediction, step_delta_error_s=prediction - row["step_delta_s"])
    data["comm"]["gradient_bytes_per_s"] = hi
    data["provenance"]["cross_layout_sync"] = f"measured_{model}_dp2"
    data["sync_probe"] = dict(model=model, nodes=_world(model) // 8, dp=2, global_batch_size=32,
                              fit="narrow", holdout="holdout", base_digest=identity,
                              gradient_bytes_per_s=hi, control_exposed_s=summary["control"]["exposed_s"],
                              fit_exposed_s=summary["narrow"]["exposed_s"],
                              holdout_exposed_s=summary["holdout"]["exposed_s"])
    dest = out / "library"
    dest.mkdir(exist_ok=False)
    file = dest / f"calibration_{data['model_fingerprint']}_{data['hw_digest']}.json"
    write_json(file, data, fsync=True)
    file.chmod(0o644)
    published = cp.load_library(dest, model=model)
    if published != data:
        raise ValueError("published calibration readback failed")
    report.update(status="ok", gradient_bytes_per_s=hi, library_digest=digest(data))
    write_json(out / "report.json", report, fsync=True)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(Path(sys.argv[2]), sys.argv[3:])
    elif sys.argv[1] == "check":
        base_data(Path(sys.argv[2]), *sys.argv[3:])
    elif sys.argv[1] == "fit":
        fit(Path(sys.argv[2]), Path(sys.argv[3]), *sys.argv[4:])
    else:
        raise SystemExit("expected check, worker or fit")
