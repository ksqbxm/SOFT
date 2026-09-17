# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Cross-version stream golden: the emitted member stream, hashed row by row.

The differential harness (``measure_rust_differential.py``) compares the CLI
binary against the embedded stack LIVE — both sides rebuilt from the same
source, it cannot see a change that moves BOTH faces identically. The interval
ledger (B1) rewrites the kernel's internal storage while the contract is that
the observable stream must not move AT ALL; this fixture is the judge for
that: it pins, per grid and θ cut, a rolling SHA-256 over the exact row face
the differential gate normalizes (the f64 bound BIT PATTERN via ``hex()``,
the normalized canonical member key, the shape profiles) plus how the stream
ended (θ stop / exhaustion / row cap).

Discipline (same as the compile golden):
- ``recovery_decision_stream_golden.json`` is generated via ``uv run python
  -m tests.unit_tests.test_recovery_decision_stream_golden --generate`` and
  committed, against the PRE-LEDGER kernel (2026-09-06).
- Every refactor step must reproduce it exactly. Regenerating the file to
  make a step pass is FORBIDDEN; regeneration is legitimate only for a
  called-out SPEC CHANGE and must be recorded in the provenance block.

Tiers: core (all grids, cuts {1.0, 0.75, 0.5, 0.25}, 50k row cap) runs in
the default suite; extended (all grids, all cuts {1.0, 0.75, 0.5, 0.25,
0.1}, 300k row cap — the differential gate's own budget) runs with
``RECOVERY_STREAM_GOLDEN_GRID=extended``.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from megatron.core.recovery_decision.bounds import BoundsTables
from megatron.core.recovery_decision.fault_cycle import FaultModel
from recovery_decision_test_shims import DeltaQStore
from megatron.core.recovery_decision.generation import RateTables, _member_key
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.quotient import QuotientStream

GOLDEN_PATH = Path(__file__).parent / "recovery_decision_stream_golden.json"

# The differential harness's grid set, verbatim: every axis the kernel reads
# (allowed sizes, L, M) with the θ threshold cut from u_star.
GRIDS = (
    # (num_ranks, num_layers, microbatches, sizes)
    (4, 2, 2, None),
    (6, 2, 3, None),
    (7, 16, 4, None),
    (8, 16, 8, (1, 2, 4)),
    (8, 8, 3, None),
    (5, 3, 6, (1, 2)),
    (6, 4, 4, (1, 2, 4)),
    # Pre-anchoring expansion (2026-09-17, prior to the frontier-bound /
    # stage-budget / lazy-member steps): three tie-dense grids — nearly every
    # member shares its bound bit pattern with another (largest equal-bound
    # run 14/556/33844) — so the ⑤ lazy-enumeration and tie-closure faces
    # have bit-level evidence, and n9l8m6 covers both stop states (cap in
    # core, exhaustion in extended). Additions only; the original seven
    # grids' entries are pinned unchanged.
    (4, 4, 4, (1, 2)),
    (6, 8, 4, (1, 2)),
    (9, 8, 6, (1, 2)),
)
CUTS = (1.0, 0.75, 0.5, 0.25, 0.1)
CORE_CUTS = (1.0, 0.75, 0.5, 0.25)
CORE_CAP = 50_000
EXTENDED_CAP = 300_000



def lex_first_floor_rate(num_ranks: int, rates) -> float:
    """The dp = 1 class-bound face: the best single-replica rate over ranks.

    ``active_set`` (the pre-run search-cost predictor) is not part of the DCU
    port, so the harness's theta-cut source is inlined here. It is a WORK knob
    for the differential/stream harnesses, never a soundness knob.
    """

    best = 0.0
    for value in range(1, num_ranks + 1):
        rate = rates.best_rate(value)
        if rate > best:
            best = rate
    return best


def _tables(num_ranks: int) -> BoundsTables:
    return BoundsTables.build(
        profile=PrimitiveProfile.synthetic_default((1, 2)),
        measurement=DeltaQStore(),
        fault_model=FaultModel(1.0, 3600.0),
        num_ranks=num_ranks,
    )


def _grid_id(grid) -> str:
    num_ranks, num_layers, microbatches, sizes = grid
    sizes_part = "all" if sizes is None else "d" + "x".join(str(s) for s in sizes)
    return f"n{num_ranks}l{num_layers}m{microbatches}{sizes_part}"


def _normalize(bound: float, key, shape) -> str:
    # Mirrors measure_rust_differential._normalize: the exact row face the
    # differential gate compares byte for byte.
    key_str = "|".join(
        (
            str(key[0]),
            ",".join(str(value) for value in key[1]),
            ";".join(
                ";".join(
                    f"{ck[0]}:{'.'.join(map(str, ck[1]))}:{'.'.join(map(str, ck[2]))}"
                    for ck in sequence
                )
                for sequence in key[2]
            ),
        )
    )
    profiles = " ; ".join(
        f"{','.join(map(str, profile.sizes))}/{','.join(map(str, profile.cut))}"
        for profile in shape.profiles
    )
    return f"{bound.hex()} {key_str} | {profiles}"


def _drain(grid, cut: float, cap: int) -> dict:
    num_ranks, num_layers, microbatches, sizes = grid
    tables = _tables(num_ranks)
    probe = RateTables(
        num_ranks, num_layers, microbatches, frozenset(range(1, num_ranks + 1)), tables
    )
    theta = lex_first_floor_rate(num_ranks, probe) * cut
    stream = QuotientStream(
        num_ranks=num_ranks,
        num_layers=num_layers,
        total_microbatches=microbatches,
        allowed=None if sizes is None else frozenset(sizes),
        tables=tables,
    )
    digest = hashlib.sha256()
    rows = 0
    for _position, shape, bound in stream.positions(0, stop_below=theta):
        digest.update(_normalize(bound, _member_key(shape), shape).encode())
        digest.update(b"\n")
        rows += 1
        if rows >= cap:
            return {"rows": rows, "sha256": digest.hexdigest(), "stopped": "cap"}
    return {
        "rows": rows,
        "sha256": digest.hexdigest(),
        "stopped": "exhausted" if stream.exhausted else "theta",
    }


def generate_golden(path: Path = GOLDEN_PATH) -> None:
    """Capture the pre-ledger stream face once. Not part of the assertion path."""
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    data = {
        "provenance": {
            "commit": commit,
            "command": (
                "uv run python -m tests.unit_tests.test_recovery_decision_stream_golden"
                " --generate"
            ),
            "note": (
                "cross-version bit anchor for the interval ledger (B1, 2026-09-06): "
                "the emitted member stream's row face (bound bit pattern, canonical "
                "key, profiles) hashed per grid x theta-cut, generated against the "
                "pre-ledger eager kernel; "
                "re-pinned 2026-09-06 as a called-out spec change (real-model-search "
                "phase 2 pool: dp >= 2): all 35 entries moved with row counts "
                "strictly DECREASING (the dp = 1 members left every emission face) "
                "and no stop-state changes; "
                "pre-anchoring expansion 2026-09-17 (before the frontier-bound / "
                "stage-budget / lazy-member steps): three tie-dense grids added and "
                "the cut set widened to {1.0, 0.75, 0.5, 0.25} (extended keeps 0.1) "
                "— additions only, every pre-existing entry regenerated bit-"
                "identical; "
                "do not regenerate to pass"
            ),
        },
        "core": {},
        "extended": {},
    }
    for grid in GRIDS:
        for cut in CORE_CUTS:
            key = f"{_grid_id(grid)}|cut{cut}"
            data["core"][key] = _drain(grid, cut, CORE_CAP)
            print(f"core {key}: {data['core'][key]}", file=sys.stderr, flush=True)
        for cut in CUTS:
            key = f"{_grid_id(grid)}|cut{cut}"
            data["extended"][key] = _drain(grid, cut, EXTENDED_CAP)
            print(f"extended {key}: {data['extended'][key]}", file=sys.stderr, flush=True)
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def _assert_tier(golden: dict, tier: str, cap: int, cuts) -> None:
    for grid in GRIDS:
        for cut in cuts:
            key = f"{_grid_id(grid)}|cut{cut}"
            actual = _drain(grid, cut, cap)
            expected = golden[tier][key]
            assert actual == expected, (
                f"{tier} {key}: stream face moved "
                f"(expected {expected}, got {actual}) — the ledger/refactor changed "
                "the observable emission; this is a red-line stop, not a re-pin"
            )


def test_stream_golden_core():
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    _assert_tier(golden, "core", CORE_CAP, CORE_CUTS)


def test_stream_golden_extended():
    if os.environ.get("RECOVERY_STREAM_GOLDEN_GRID") != "extended":
        pytest.skip("extended tier: run with RECOVERY_STREAM_GOLDEN_GRID=extended")
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    _assert_tier(golden, "extended", EXTENDED_CAP, CUTS)


if __name__ == "__main__":
    if "--generate" in sys.argv:
        generate_golden()
    else:
        print(__doc__)
