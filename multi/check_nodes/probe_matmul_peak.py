#!/usr/bin/env python3
"""Step-0 probe: single-DCU bf16 matmul peak (best-ever measurement).

Serves the physical track of the recovery decision layer's Q model. The DCU
(BW200, gfx936) has no credibly obtainable vendor spec peak offline, so per
recovery_unified_design.md §4-1 the "best-ever measured" value substitutes for
the spec capacity — with the `no-floor` mode label consequence the design doc
attaches to that substitution.

Records the MAX over shapes/iterations (never the mean), plus the clock state
at measurement time (hy-smi snapshot) so thermal drift can be audited later.

Usage (single GPU; pin a free device via CUDA_VISIBLE_DEVICES):

    CUDA_VISIBLE_DEVICES=0 python probe_matmul_peak.py

Green: prints a finite best TFLOP/s at least ~2x the vanilla-path anchor
(149.7 TFLOP/s/GPU), i.e. the anchor efficiency constant stays <= 0.5.
"""

import json
import subprocess
import time

import torch


def _hy_smi_snapshot() -> str:
    for exe in ("hy-smi", "/opt/hyhal/bin/hy-smi"):
        try:
            out = subprocess.run(
                [exe], capture_output=True, text=True, timeout=10
            ).stdout
            if out:
                return out
        except Exception:
            continue
    return ""


def _best_tflops_for_shape(m: int, n: int, k: int, iters: int) -> float:
    a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(k, n, dtype=torch.bfloat16, device="cuda")
    for _ in range(3):  # warmup
        torch.matmul(a, b)
    torch.cuda.synchronize()
    best = 0.0
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        torch.matmul(a, b)
        end.record()
        torch.cuda.synchronize()
        ms = start.elapsed_time(end)
        tflops = 2.0 * m * n * k / (ms / 1e3) / 1e12
        best = max(best, tflops)
    return best


def main() -> None:
    assert torch.cuda.is_available(), "needs one visible DCU"
    props = torch.cuda.get_device_properties(0)
    smi = _hy_smi_snapshot()

    shapes = [
        (4096, 4096, 4096),
        (8192, 8192, 8192),
        (16384, 16384, 2048),
        (8192, 16384, 8192),
    ]
    per_shape = {}
    for m, n, k in shapes:
        per_shape[f"{m}x{n}x{k}"] = round(
            _best_tflops_for_shape(m, n, k, iters=15), 2
        )
        time.sleep(0.2)  # let clocks settle between shapes
    best = max(per_shape.values())

    record = {
        "probe": "matmul_peak",
        "device": {
            "name": props.name,
            "arch": getattr(props, "gcnArchName", "?"),
            "cu_count": props.multi_processor_count,
            "mem_gb": round(props.total_memory / 2**30, 1),
        },
        "dtype": "bfloat16",
        "tflops_per_shape": per_shape,
        "tflops_best": best,
        "anchor_reference_tflops": 149.7,
        "anchor_efficiency_ratio": round(best / 149.7, 3),
        "mode_label": "no-floor",  # measured best, not vendor spec (§4-1)
        "hy_smi_at_measure": smi,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    print(json.dumps(record, indent=2))
    with open("matmul_peak.json", "w") as fh:
        json.dump(record, fh, indent=2)


if __name__ == "__main__":
    main()
