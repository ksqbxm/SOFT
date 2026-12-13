"""Generate and launch the 8B E1 stage-service grid inside the training container."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "Megatron-LM")]

from megatron.core.recovery_decision.calibration import hw_digest
from megatron.core.recovery_decision.layout_gen import (
    GRID_LAYER_CHOICES, generate_e1_grid_layouts)
from megatron.core.recovery_decision.model_shape import qwen3_8b_shape

from experiments.e2e_eval.config import ENV, MODELS, train_argv


def generate(root, hbm_gib):
    dims = SimpleNamespace(hidden_size=4096, num_attention_heads=32, num_query_groups=8,
                           ffn_hidden_size=12288, padded_vocab_size=152064)
    shape = qwen3_8b_shape(vocab_size=dims.padded_vocab_size)
    paths = []
    for nodes, min_tp in ((1, 1), (2, 2)):
        plan = generate_e1_grid_layouts(
            num_ranks=8 * nodes, num_layers=36, model_dims=dims, gbs=32, mbs=1,
            hbm_bytes=hbm_gib * 2**30, model_shape=shape, min_tp=min_tp,
            # PP1 bypasses the P2P schedule hooks that produce stage_service.
            layer_choices=tuple(n for n in GRID_LAYER_CHOICES if n < 36),
        )
        for group, layouts in (("fitting", plan.fitting_layouts),
                               ("holdout", plan.calibration_layouts)):
            for i, layout in enumerate(layouts):
                path = root / f"{group}-{nodes}n-{i:03d}" / "layout.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(layout.to_dict(), indent=2), encoding="utf-8")
                paths.append(str(path))
    if not paths:
        raise ValueError("no memory-feasible profiling layouts")
    return paths


def worker(layout, run, iters):
    os.environ.update(ENV)
    raw = json.loads(layout.read_text())
    nodes = sum(s["tp_size"] for r in raw["replicas"] for s in r["stages"]) // 8
    spec = dict(model=dict(MODELS["8b"], tp=1, pp=1), gbs=32, method="soft",
                recompute=False, mode="smoke", diagnostic=True, seed=1234, faults=[],
                train_iters=iters, recovery_calibration_mode="build",
                recovery_mtti_seconds=1800 * 256 // (8 * nodes))
    args = train_argv(spec, layout.parent, run)
    # The normal tokenizer pads to the layout's TP LCM. Keep the 8b anchor
    # fixed even when calibration deliberately varies that LCM.
    args += ["--padded-vocab-size", "152064"]
    args[args.index("--nonuniform-parallel-profile-timers-output") + 1] = str(run / "profile.jsonl")
    run.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ["SLURM_PROCID"])
    if rank == 0:
        context = dict(hw_digest=hw_digest(seq_length=2048, micro_batch_size=1),
                       compile_disable=os.environ["TORCH_COMPILE_DISABLE"], nodes=nodes,
                       layout=layout.parent.name, argv=args)
        (run / "context.json").write_text(json.dumps(context, indent=2), encoding="utf-8")
    subprocess.run([sys.executable, "-m", "torch.distributed.run",
                    "--nproc-per-node", "8", "--nnodes", str(nodes), "--node-rank", str(rank),
                    "--master-addr", os.environ["MASTER_ADDR"],
                    "--master-port", os.environ.get("MASTER_PORT", "29639"),
                    str(ROOT / "pretrain_gpt_nu.py"), *args], cwd=ROOT, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    grid = sub.add_parser("generate")
    grid.add_argument("root", type=Path)
    grid.add_argument("--hbm-gib", type=float, required=True)
    launch = sub.add_parser("worker")
    launch.add_argument("layout", type=Path)
    launch.add_argument("run", type=Path)
    launch.add_argument("--iters", type=int, default=10)
    opts = parser.parse_args()
    if opts.cmd == "generate":
        paths = generate(opts.root.resolve(), opts.hbm_gib)
        (opts.root.parent / "layouts.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
    else:
        worker(opts.layout.resolve(), opts.run.resolve(), opts.iters)
