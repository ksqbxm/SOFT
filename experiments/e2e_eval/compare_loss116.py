"""Compare the 128-GPU A-11 chain and its 116-commit no-fault control on CPU."""

import argparse
import csv
import hashlib
import json
import math
import statistics
import struct
from pathlib import Path

RECOVERIES = tuple(range(21, 117, 6))


def _loss_bits(step: dict, layout: dict) -> str:
    expected = {str(r) for replica in layout["replicas"] for r in replica["stages"][-1]["ranks"]}
    reports = step["loss_by_rank"]
    loss = step["loss"]
    bits = struct.pack(">f", loss)
    if (not math.isfinite(loss) or struct.unpack(">f", bits)[0] != loss
            or set(reports) != expected or step["loss_rank"] != min(map(int, expected))
            or not step["loss_agrees"] or any(v != loss or struct.pack(">f", v) != bits for v in reports.values())):
        raise ValueError(f"invalid FP32 loss or last-stage reports at step {step['iteration']}")
    return "0x" + bits.hex()


def _csv(path: Path, rows: list) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def compare(baseline: Path, reference: Path, output: Path) -> dict:
    """Compare validated chain_summary.json against a no-fault reference.json."""
    path = baseline / "chain_summary.json"
    control = reference / "reference.json"
    if not control.exists():
        control = reference / "measurements/reference.json"
    raw, ref_raw = path.read_bytes(), control.read_bytes()
    chain, ref = json.loads(raw), json.loads(ref_raw)
    if (any(r["status"] != "ok" or r["model"] != "14b" or r["gbs"] != 512 or r["world_size"] != 128
            for r in (chain, ref))
            or chain["sequence_id"] != "A-11-w128" or chain["fault_injection"]["synthetic"]
            or chain["cache_sha256"] != ref["cache_sha256"]
            or (ref["tp"], ref["pp"], ref["dp"]) != (4, 8, 4)
            or ref["steps"] != 116 or len(chain["steps"]) != 116 or len(ref["intervals"]) != 116
            or chain["total_samples"] != 59392 or ref["samples"] != 59392):
        raise ValueError("expected matching 128-GPU A-11 and 116-step reference")
    if tuple(f["iteration"] for f in chain["faults"]) != RECOVERIES:
        raise ValueError("expected one recovery at the start of each fixed six-step window")

    output.mkdir(parents=True, exist_ok=False)
    report = dict(baseline_sha256=hashlib.sha256(raw).hexdigest(), reference_sha256=hashlib.sha256(ref_raw).hexdigest(),
                  reference_commit=ref["commit"], cache_sha256=ref["cache_sha256"])
    steps = []
    for i, (a, b) in enumerate(zip(chain["steps"], ref["intervals"]), 1):
        for step in (a, b):
            if (step["iteration"] != i or step["samples"] != 512 or not step["batch_verified"]
                    or step["sample_start"] != (i - 1) * 512 or step["cache_start"] != (i - 1) * 512
                    or len(step["batch_sha256"]) != 64 or not math.isfinite(step["learning_rate"])):
                raise ValueError(f"invalid commit at step {i}")
        if a["batch_sha256"] != b["batch_sha256"] or a["learning_rate"] != b["learning_rate"]:
            raise ValueError(f"batch or learning rate mismatch at step {i}")
        layout = chain["initial_layout"] if i <= 20 else chain["faults"][(i - 21) // 6]["layout"]
        left, right = _loss_bits(a, layout), _loss_bits(b, chain["initial_layout"])
        steps.append(dict(iteration=i, sample_start=a["sample_start"], learning_rate=a["learning_rate"],
                          batch_sha256=a["batch_sha256"], baseline_rank=a["loss_rank"], reference_rank=b["loss_rank"],
                          baseline_loss=a["loss"], reference_loss=b["loss"], delta=a["loss"] - b["loss"],
                          baseline_fp32=left, reference_fp32=right))
        if i <= 20 and left != right:
            report.update(status="prefix_mismatch", first_mismatch=steps[-1])
            break
    else:
        windows = []
        for k, start in enumerate(RECOVERIES, 1):
            group = steps[start - 1:start + 5]
            avg_a = statistics.mean(row["baseline_loss"] for row in group)
            avg_b = statistics.mean(row["reference_loss"] for row in group)
            windows.append(dict(fault_index=k, start=start, end=start + 5, baseline_mean=avg_a,
                                reference_mean=avg_b, delta=avg_a - avg_b))
        _csv(output / "windows.csv", windows)
        errors = [abs(row["delta"]) for row in steps[20:]]
        report.update(status="prefix_matched", matched_steps=20, descriptive_steps=len(errors),
                      windows=len(windows), max_abs_delta=max(errors), mean_abs_delta=statistics.mean(errors))
    _csv(output / "steps.csv", steps)
    (output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    """Read two run directories and write a fresh comparison directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report = compare(**vars(parser.parse_args()))
    print(json.dumps(report, indent=2))
    if report["status"] == "prefix_mismatch":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
