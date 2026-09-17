#!/usr/bin/env bash
# Copyright (c) 2026, Hygon Information Technology Co., Ltd.

# V0 (32-card leg, one-off baseline): run the qwen3 profiling through
# examples/qwen3/run_qwen.sh, capture the resolved RecoveryProfile from the
# planner log, and freeze it as the reusable CPU fixture the floor-legality
# tests eat (tests/unit_tests/recovery_decision/fixtures/n32_profile.json).
#
# Preconditions (32-card DTK host): examples/qwen3/run_qwen.sh works, the
# hostfile lists 4 nodes x 8 cards, and the planner engine is enabled.
#
# Usage:
#   bash scripts/recovery/capture_n32_profile.sh <run_qwen.log> [out.json]
#
# The profile line is emitted by build_recovery_profile at INFO
# (recovery_primitive_profile mode=real ... recovery_time_lb=...); this
# script turns that line into the fixture JSON the tests parse.

set -euo pipefail

LOG="${1:?usage: capture_n32_profile.sh <run_qwen.log> [out.json]}"
OUT="${2:-tests/unit_tests/recovery_decision/fixtures/n32_profile.json}"

python3 - "$LOG" "$OUT" <<'PY'
import json
import re
import sys

log_path, out_path = sys.argv[1], sys.argv[2]
text = open(log_path, encoding="utf-8", errors="replace").read()
pattern = re.compile(
    r"recovery_primitive_profile mode=(?P<mode>\w+) "
    r"compute_by_tp=(?P<compute>\{[^}]*\}) "
    r"collective_by_tp=(?P<collective>\{[^}]*\}) "
    r"p2p_by_link=(?P<p2p>\{[^}]*\}) "
    r"bandwidth_by_link=(?P<bandwidth>\{[^}]*\}) "
    r"communicator_s=(?P<communicator>[0-9.e+-]+) "
    r"restart_s=(?P<restart>[0-9.e+-]+) "
    r"warmup_s=(?P<warmup>[0-9.e+-]+) "
    r"recovery_time_lb=(?P<floor>[0-9.e+-]+)"
)
match = pattern.search(text)
if match is None:
    sys.exit("no recovery_primitive_profile line found in the log (run with INFO logging)")
parts = lambda body: {k: float(v) for k, v in re.findall(r"(\d+): ([0-9.e+-]+)", body)}
names = {
    "INTRA_NODE": "INTRA_NODE",
    "CROSS_NODE": "CROSS_NODE",
    "CROSS_RACK": "CROSS_RACK",
}
document = {
    "mode": match.group("mode"),
    "compute_seconds_by_tp": parts(match.group("compute")),
    "collective_seconds_by_tp": parts(match.group("collective")),
    "p2p_seconds_by_link": {
        name: float(value)
        for name, value in re.findall(r"'?([A-Z_]+)'?: ([0-9.e+-]+)", match.group("p2p"))
    },
    "bandwidth_by_link": {
        name: float(value)
        for name, value in re.findall(r"'?([A-Z_]+)'?: ([0-9.e+-]+)", match.group("bandwidth"))
    },
    "communicator_seconds": float(match.group("communicator")),
    "restart_seconds": float(match.group("restart")),
    "warmup_seconds": float(match.group("warmup")),
    "recovery_time_lb": float(match.group("floor")),
}
import pathlib

path = pathlib.Path(out_path)
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
print(f"frozen 32-card profile fixture -> {path}")
PY
