#!/usr/bin/env python3
# Copyright (c) 2026, Hygon Information Technology Co., Ltd.

"""Export the canonical decision face of one precompile store.

The real-machine legs (V0-V3) compare DECISIONS across runs bit-for-bit.
The single canonical face is the precompile store's served rows: for every
source layout and fault delta, the argmax row the engine would serve
(utility, q_post, recovery_seconds, the realized rebuild layout, name,
kind). Every leg runs with ``--recovery-precompile-store`` set, so the
store is written after each successful compile no matter which path
produced the decisions (cold, session-restored, or an incremental round)
— exporting it and diffing two exports is the leg-level decision
equivalence gate.

The projection is data-only (no FORMAT_VERSION gate): the V1 old-engine
comparison diffs a format-6 store against a format-7 one — exactly the
rows face, never the runtime loader. Floats ride ``json``'s repr shortest
round-trip, so an equal re-parse IS bit equality.

Usage: export_decisions.py STORE_JSON [OUT_JSON]   (default OUT: stdout)
"""

from __future__ import annotations

import json
import sys


def export(store_path: str) -> dict:
    document = json.loads(open(store_path, encoding="utf-8").read())
    sources = document.get("sources", {})
    canonical = {}
    for source_repr in sorted(sources):
        rows = sources[source_repr].get("rows", {})
        # Delta keys are comma-joined sorted rank lists; order them by the
        # ranks themselves so two stores with equal content export equal.
        ordered_keys = sorted(rows, key=lambda key: [int(part) for part in key.split(",")])
        canonical[source_repr] = {key: rows[key] for key in ordered_keys}
    return {"kind": "recovery-decisions", "sources": canonical}


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3):
        print(__doc__, file=sys.stderr)
        return 2
    projected = export(argv[1])
    text = json.dumps(projected, indent=1, sort_keys=True) + "\n"
    if len(argv) == 3:
        with open(argv[2], "w", encoding="utf-8") as handle:
            handle.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
