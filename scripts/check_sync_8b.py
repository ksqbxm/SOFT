"""CPU-only paired audit of the 8B historical rank-13 runs. No model fitting."""

import argparse
import hashlib
import json
import math
import tarfile
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from scripts.check_t1_profile import (_cold_start_stack, historical_layout,
                                      layout_from_spec)

# Pin the archives whose rank-local model builds, training flags and assignments were audited.
RAW = "fd508604b24ab5c815d70ef239f16f868e943912f80967d6ddfbfd240c2a05dc"
DIAG = "3c74e8585231eea479d62600caded25a7087a232d236de360fdbe4123cff5354"
RUNS = {
    RAW: ("ws4-20261211-v2/32g", "ws4-20261211-v2/64g", "ws4-20261211-v2/128g", "atomic256-20261211-234944"),
    DIAG: ("diag_jit/ws32_nocompile", "diag_jit/t1_soft32"),
}


def window(run: dict, fault: bool) -> list[float]:
    """Check the same per-rank commits used by the original measurement contract."""
    world = run["meta"]["world_size"]
    stage = run["meta"]["stages"][-1]
    steps = [5, 6, 7] if fault else [3, 4, 5]
    ranks = set(range(world)) - ({13} if fault else set())
    if run["meta"]["status"] != "ok" or stage["window_iterations"] != steps:
        raise ValueError("unexpected steady window")
    seen = {}
    for event in run["commits"]:
        i, rank = event["iteration"], event["rank"]
        if i not in steps:
            continue
        if ((i, rank) in seen or event["skipped"] or event["recovery"] or event["attempt"] != 0
                or event["consumed_samples"] != world * i or len(event["samples"]) != (16 if rank % 16 == 0 else 0)):
            raise ValueError("invalid or duplicate commit")
        seen[i, rank] = event["commit_interval_s"]
    if set(seen) != {(i, r) for i in steps for r in ranks}:
        raise ValueError("incomplete rank coverage")
    raw = [seen[i, 0] for i in steps]
    if not math.isclose(mean(raw), stage["t_s"]):
        raise ValueError("commit window disagrees with t_s")
    return raw


def compare(control: dict, fault: dict, timer: int) -> dict:
    """Contrast the total step deltas and keep pure synchronization unobserved."""
    world = control["meta"]["world_size"]
    if fault["meta"]["world_size"] != world or control["hosts"] != fault["hosts"]:
        raise ValueError("mismatched allocation")
    before = layout_from_spec([
        (i, 16, [(9*j, 9*j+9, 4, list(range(start, start+4))) for j, start in enumerate(range(offset, offset+16, 4))])
        for i, offset in enumerate(range(0, world, 16))
    ])
    after = historical_layout(fault["counts"], world)
    args = SimpleNamespace(num_layers=36, hidden_size=4096, num_attention_heads=32, num_query_groups=8,
                           ffn_hidden_size=12288, padded_vocab_size=152064, kv_channels=128,
                           seq_length=2048, bf16=True, global_batch_size=world, micro_batch_size=1,
                           timing_log_level=timer, overlap_grad_reduce=True)
    model = _cold_start_stack(args, survivors=world-1).qmodel
    if model.node_size != 8:
        raise ValueError("expected LOCAL_WORLD_SIZE=8")
    a, b = model.step_components(before), model.step_components(after)
    x, y = window(control, False), window(fault, True)
    observed = mean(y) - mean(x)
    compute = b["compute_s"] - a["compute_s"]
    sync = b["cross_layout_sync_s"] - a["cross_layout_sync_s"]
    predicted = sum(b.values()) - sum(a.values())
    return dict(world=world, timer=timer, control_s=x, fault_s=y,
                control_prediction=a, fault_prediction=b, observed_delta_s=observed,
                compute_delta_s=compute, predicted_sync_delta_s=sync, observed_sync_delta_s=None,
                residual_proxy_s=observed-compute, predicted_delta_s=predicted,
                delta_error_s=predicted-observed, relative_delta_error=predicted/observed-1)


def audit(path: Path) -> dict:
    """Read only the matched SOFT controls and single-GPU cases from the original tar."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    cases = RUNS[digest.hexdigest()]
    runs = {f"{base}/soft-8b-{case}-r0": dict(hosts={}, counts={}, commits=[])
            for base in cases for case in ("no_fault", "single_gpu")}
    with tarfile.open(path, "r:gz") as bundle:
        for member in bundle:
            base, sep, suffix = member.name.partition("-r0/")
            run = runs.get(base + "-r0")
            if not sep or not run or not member.isfile():
                continue
            if suffix == "measurements/measurements.json":
                run["meta"] = json.load(bundle.extractfile(member))
            elif suffix == "measurements/events.jsonl":
                for line in bundle.extractfile(member):
                    e = json.loads(line)
                    if e["event"] == "runtime":
                        run["hosts"][e["rank"]] = e["hostname"]
                    elif e["event"] == "commit":
                        run["commits"].append(e)
            elif suffix.startswith("attempts/0/ranks/rank-") and suffix.endswith(".log") and "single_gpu" in base:
                rank = int(Path(suffix).stem.split("-")[-1])
                for line in bundle.extractfile(member):
                    if line.lstrip().startswith(b"> number of parameters on ("):
                        run["counts"][rank] = int(line.rsplit(b": ", 1)[-1])
    return {base: compare(runs[f"{base}/soft-8b-no_fault-r0"], runs[f"{base}/soft-8b-single_gpu-r0"],
                          2 if base.endswith("t1_soft32") else 0) for base in cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    rows = {name: row for path in parser.parse_args().archives for name, row in audit(path).items()}
    print(json.dumps(dict(pairs=rows, mae_s=mean(abs(r["delta_error_s"]) for r in rows.values()),
                          mape=mean(abs(r["relative_delta_error"]) for r in rows.values())),
                     indent=2, allow_nan=False))
