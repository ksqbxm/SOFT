#!/bin/bash
# Offline profiling driver (design doc §6 + §8): the ONE-TIME per-fingerprint
# seed behind the recovery planner's calibration library.
#
# Stages (each skippable via env, so finished stages need never rerun):
#   1. E1 grid        exp/scripts/e1_grid.sh GROUP     (~1h on idle 8xDCU)
#   2. tau fit        exp/scripts/e1_fit.py            (compute section)
#   3. timer audit    exp/scripts/check_timer_diff.py  (pipeline section)
#   4. p2p probe      multi/check_nodes/probe_p2p_bw.py (comm section)
#   5. library        scripts/build_calibration_library.py
#
# The grid keeps per-rep "done" markers under exp/calibration/e1/raw/, so a
# rerun after an interrupted grid resumes instead of restarting.
#
# Usage: bash scripts/offline_profile.sh [all|fitting|calibration]
# Env:   SKIP_E1=1    keep the existing raw records (stage 1)
#        SKIP_P2P=1   keep the existing p2p_bw.json (stage 4)
#        E1_ITERS / E1_REPEATS  forwarded to e1_grid.sh (defaults 40 / 3)
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

GROUP=${1:-all}
CAL_ROOT="exp/calibration"

echo "=== offline profiling: group=$GROUP repo=$REPO_ROOT ==="

# --- stage 1: E1 grid (contention-sensitive; the grid self-gates on idle) ---
if [[ "${SKIP_E1:-0}" != "1" ]]; then
    TRAIN_ITERS="${E1_ITERS:-40}" REPEATS="${E1_REPEATS:-3}" \
        bash exp/scripts/e1_grid.sh "$GROUP"
else
    echo "--- stage 1 skipped (SKIP_E1=1); using $CAL_ROOT/e1/raw as-is"
fi

# --- stage 2: tau fit -> compute section ---
python3 exp/scripts/e1_fit.py --root "$CAL_ROOT/e1"
E1_FIT_JSON="$CAL_ROOT/e1/e1_fit.json"

# --- stage 3: timer-differential audit -> pipeline section -------------------
# Use the newest recorded rep directory (any fitting-layout rep carries the
# same closure structure; the audit cross-checks timer placement, it does not
# need to be the layout the fit weighs most).
TIMER_JSON="$CAL_ROOT/e1/timer_diff.json"
RUN_DIR="$(ls -td "$CAL_ROOT"/e1/raw/*/*/ 2>/dev/null | head -1 || true)"
if [[ -n "${RUN_DIR:-}" && -d "$RUN_DIR" ]]; then
    python3 exp/scripts/check_timer_diff.py "$RUN_DIR" --json > "$TIMER_JSON"
    echo "--- timer audit: $RUN_DIR -> $TIMER_JSON"
else
    echo "--- timer audit skipped: no raw rep directory found" >&2
    TIMER_JSON=""
fi

# --- stage 4: p2p bandwidth probe -> comm section ----------------------------
P2P_JSON="$CAL_ROOT/probes/p2p_bw.json"
if [[ "${SKIP_P2P:-0}" != "1" ]]; then
    mkdir -p "$CAL_ROOT/probes"
    echo "--- p2p probe on 8 DCUs (torchrun, cwd=$CAL_ROOT/probes)"
    (cd "$CAL_ROOT/probes" && \
        torchrun --nproc_per_node=8 --nnodes=1 \
            --master-addr 127.0.0.1 --master-port 29639 \
            "$REPO_ROOT/multi/check_nodes/probe_p2p_bw.py")
fi
if [[ ! -f "$P2P_JSON" ]]; then
    echo "--- p2p_bw.json missing; comm section stays empty" >&2
    P2P_JSON=""
fi

# --- stage 5: merge artifacts into the calibration library -------------------
BUILD_ARGS=(--e1-fit-json "$E1_FIT_JSON" --root "$CAL_ROOT")
[[ -n "${TIMER_JSON:-}" && -f "$TIMER_JSON" ]] && BUILD_ARGS+=(--timer-diff-json "$TIMER_JSON")
[[ -n "${P2P_JSON:-}" && -f "$P2P_JSON" ]] && BUILD_ARGS+=(--p2p-bw-json "$P2P_JSON")

PYTHONPATH="Megatron-LM:${PYTHONPATH:-}" \
    python3 scripts/build_calibration_library.py "${BUILD_ARGS[@]}"

echo "=== done. The planner picks the library up on the next fault under "
echo "    --recovery-engine=planner (missing/mismatched file = cold-start). ==="
