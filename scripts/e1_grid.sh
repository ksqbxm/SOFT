#!/usr/bin/env bash
# Run on the first of two allocated, idle eight-GPU nodes in the training image.
set -euo pipefail
export LAUNCH_BACKEND=torchrun TORCH_COMPILE_DISABLE=1
export PYTHONPATH="$PWD:$PWD/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
: "${CAL_RUNS:?Set CAL_RUNS to a fresh shared directory}" "${HBM_GIB:?Set usable HBM per GPU in GiB}"
mkdir -p "$CAL_RUNS/grid"
python scripts/e1_grid.py generate "$CAL_RUNS/grid" --hbm-gib "$HBM_GIB"
while IFS= read -r layout; do
    id=$(basename "$(dirname "$layout")")
    nodes=1
    [[ $id == *-2n-* ]] && nodes=2
    for ((rep=1; rep<=${E1_REPEATS:-3}; rep++)); do
        run="$CAL_RUNS/raw/$id/r$rep"
        [[ -f "$run/done" ]] && continue
        mkdir -p "$run"
        # SLURM_STEP_NODELIST identifies the actual nodes in this step, including single-node layouts.
        srun --nodes="$nodes" --ntasks="$nodes" --ntasks-per-node=1 --kill-on-bad-exit=1 bash -c '
            export MASTER_ADDR=$(scontrol show hostnames "$SLURM_STEP_NODELIST" | sed -n "1p")
            exec python scripts/e1_grid.py worker "$@"
        ' _ "$layout" "$run" --iters "${E1_ITERS:-10}" < /dev/null > "$run/train.log" 2>&1
        touch "$run/done"
    done
done < "$CAL_RUNS/layouts.txt"
