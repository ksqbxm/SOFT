#!/usr/bin/env python3
# Copyright (c) 2026, Hygon Information Technology Co., Ltd.

"""Bit-level diff of two exported decision faces (export_decisions.py output).

Exit 0 iff the two canonical documents are EQUAL — both sides came from
repr-faithful JSON, so parsed-value equality is float-bit equality. Any
difference prints a located summary (source, delta, field) and exits 1:
the leg protocol treats a non-zero exit as a failed gate.

Usage: diff_decisions.py A.json B.json
"""

from __future__ import annotations

import json
import sys


def _walk(left, right, path: str, out: list[str]) -> None:
    if type(left) is not type(right):
        out.append(f"{path}: type {type(left).__name__} != {type(right).__name__}")
        return
    if isinstance(left, dict):
        for key in sorted(set(left) | set(right), key=repr):
            if key not in left:
                out.append(f"{path}.{key!r}: only in RIGHT")
            elif key not in right:
                out.append(f"{path}.{key!r}: only in LEFT")
            else:
                _walk(left[key], right[key], f"{path}.{key!r}", out)
        return
    if isinstance(left, list):
        if len(left) != len(right):
            out.append(f"{path}: length {len(left)} != {len(right)}")
            return
        for index, (item_left, item_right) in enumerate(zip(left, right)):
            _walk(item_left, item_right, f"{path}[{index}]", out)
        return
    if left != right:
        out.append(f"{path}: {left!r} != {right!r}")


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    left = json.loads(open(argv[1], encoding="utf-8").read())
    right = json.loads(open(argv[2], encoding="utf-8").read())
    differences: list[str] = []
    _walk(left, right, "$", differences)
    if not differences:
        print(f"DECISIONS IDENTICAL: {argv[1]} == {argv[2]}")
        return 0
    print(f"DECISIONS DIFFER ({len(differences)} leaves): {argv[1]} vs {argv[2]}")
    for line in differences[:40]:
        print(f"  {line}")
    if len(differences) > 40:
        print(f"  ... and {len(differences) - 40} more")
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
