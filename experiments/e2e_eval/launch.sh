#!/usr/bin/env bash
set -eu
export LAUNCH_BACKEND=torchrun
HERE="$(cd -- "$(dirname -- "$0")" && pwd)"
exec python3 "$HERE/eval.py" run "$@"
