#!/usr/bin/env bash
# In the training container on an allocation with a shared SOFT checkout.
set -euo pipefail
exec </dev/null
output=${1:?usage: bash scripts/probe_recovery_groups.sh /new/shared/output [control|reuse|defer-abort|both]}
mode=${2:-control}
case "$mode" in
  control|reuse|defer-abort|both) export PROBE_WORKER=multi/check_nodes/probe_recovery_groups.py ;;
  serial-all|parallel-all|serial-used|parallel-used)
    : "${PROBE_TARGET_LAYOUT:?set the shared absolute path of the target layout JSON}"
    export PROBE_WORKER=multi/check_nodes/probe_group_construction.py ;;
  *) echo "invalid probe mode: $mode" >&2; exit 2 ;; esac
export PROBE_NODES=${PROBE_NODES:-2}
export PROBE_DEADLINE_S=${PROBE_DEADLINE_S:-240}
export PROBE_MODE="$mode" LAUNCH_BACKEND=torchrun
export PYTHONPATH="$PWD:$PWD/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$(dirname "$output")"
mkdir "$output"
export PROBE_OUTPUT=$(cd "$output" && pwd)
env_lines=$(python -c 'from experiments.e2e_eval.config import ENV; print(*[f"{k}={v}" for k, v in ENV.items()], sep="\n")')
mapfile -t worker_env <<< "$env_lines"
export "${worker_env[@]}"
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT
srun --nodes="$PROBE_NODES" --ntasks="$PROBE_NODES" --ntasks-per-node=1 --kill-on-bad-exit=1 bash -c '
    export MASTER_ADDR=$(scontrol show hostnames "$SLURM_STEP_NODELIST" | sed -n "1p")
    exec timeout -k 15s "${PROBE_DEADLINE_S}s" python -m torch.distributed.run \
        --nnodes "$PROBE_NODES" --node-rank "$SLURM_PROCID" --nproc-per-node 8 \
        --master-addr "$MASTER_ADDR" --master-port "${MASTER_PORT:-29643}" --max-restarts 0 \
        "$PROBE_WORKER" "$PROBE_OUTPUT" --mode "$PROBE_MODE"
' < /dev/null > "$PROBE_OUTPUT/worker.log" 2>&1
python "$PROBE_WORKER" "$PROBE_OUTPUT" --mode "$mode" \
    --check "$((8 * PROBE_NODES))" > "$PROBE_OUTPUT/result.tmp"
mv "$PROBE_OUTPUT/result.tmp" "$PROBE_OUTPUT/result.json"
