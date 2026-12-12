#!/usr/bin/env bash
# From the training image on two allocated eight-GPU nodes, with a shared output directory.
set -euo pipefail
exec </dev/null
export LAUNCH_BACKEND=torchrun TORCH_COMPILE_DISABLE=1
export PYTHONPATH="$PWD:$PWD/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
: "${CAL_RUNS:?Set CAL_RUNS to a shared absolute path outside the checkout}"
mapfile -t run_env < <(python -c 'from experiments.e2e_eval.config import ENV; print(*[f"{k}={v}" for k, v in ENV.items()], sep="\n")')
export "${run_env[@]}"
mkdir -p "$CAL_RUNS/probes"
if [[ ${SKIP_E1:-0} != 1 ]]; then
    bash scripts/e1_grid.sh
fi
python scripts/e1_fit.py --root "$CAL_RUNS"

probe() {
    srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --kill-on-bad-exit=1 bash -c '
        export MASTER_ADDR=$(scontrol show hostnames "$SLURM_STEP_NODELIST" | sed -n "1p")
        exec python -m torch.distributed.run --nnodes 2 --node-rank "$SLURM_PROCID" \
          --master-addr "$MASTER_ADDR" --master-port "${MASTER_PORT:-29639}" --nproc-per-node 8 "$@"
    ' _ "$@" < /dev/null
}
if [[ ${SKIP_P2P:-0} != 1 ]]; then
    probe multi/check_nodes/probe_p2p_bw.py --output "$CAL_RUNS/probes/p2p_bw.json"
    probe multi/check_nodes/probe_pg_cost.py > "$CAL_RUNS/probes/pg_cost.log"
fi
python scripts/check_timer_diff.py --root "$CAL_RUNS" --p2p-bw-json "$CAL_RUNS/probes/p2p_bw.json"
python scripts/build_calibration_library.py \
    --e1-fit-json "$CAL_RUNS/e1_fit.json" --timer-diff-json "$CAL_RUNS/timer_diff.json" \
    --p2p-bw-json "$CAL_RUNS/probes/p2p_bw.json" --pg-cost-log "$CAL_RUNS/probes/pg_cost.log" "$@"
