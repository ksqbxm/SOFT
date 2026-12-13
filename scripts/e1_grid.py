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
    GRID_LAYER_CHOICES, generate_e1_grid_layouts, layout_from_spec)
from megatron.core.recovery_decision.model_shape import (
    qwen3_8b_shape, replica_stage_memory_estimator)

from experiments.e2e_eval.config import ENV, IMAGE, MODELS, train_argv
from experiments.e2e_eval.dataset_helpers import check
from experiments.e2e_eval.store_launch import agent_command

# Nodes and segment order from the reduced plan. Keep the wider groups
# contiguous within a node, independent of pipeline order.
REDUCED = {
    "fitting-1n-A": [(1, 2), (1, 4), (2, 9), (4, 21)],
    "fitting-2n-B": [(2, 5), (1, 2), (1, 3), (2, 5), (8, 16), (2, 5)],
    "fitting-2n-C": [(8, 12), (8, 24)],
    "holdout-2n-D": [(1, 2), (1, 3), (2, 6), (4, 9), (8, 16)],
}


def reduced_layout(name):
    """Pack a single 36-layer replica with no cross-node TP groups."""
    stages = REDUCED[name]
    ranks = {}
    start = 0
    for i, (tp, _) in sorted(enumerate(stages), key=lambda r: -r[1][0]):
        ranks[i] = range(start, start + tp)
        start += tp
    # Megatron broadcasts do_train from global rank 0. In E1 only the
    # boundary TP leaders build a loader. Exchange entire nodes so B keeps
    # its TP8 group local and both inter-node links in the same places.
    if name == "fitting-2n-B":
        ranks = {i: [r ^ 8 for r in group] for i, group in ranks.items()}
    if 0 not in (ranks[0][0], ranks[len(stages) - 1][0]):
        raise ValueError(f"{name}: rank 0 must lead the first or last stage for do_train")
    spec = []
    start = 0
    for i, (tp, count) in enumerate(stages):
        spec.append((start, start + count, tp, ranks[i]))
        start += count
    return layout_from_spec([(0, 32, spec)])


def generate_reduced(root, hbm_gib):
    """Check the B7 activation envelope with zero prior-state residency."""
    paths = []
    for name in REDUCED:
        layout = reduced_layout(name)
        replica, = layout.replicas
        estimator = replica_stage_memory_estimator(qwen3_8b_shape(), 36, source=layout, resident_fraction=0)
        peak = max(estimator.for_replica_stage(s, replica) for s in replica.stages)
        if peak > hbm_gib * 2**30:
            raise ValueError(f"{name}: estimated {peak / 2**30:.3f} GiB exceeds {hbm_gib} GiB")
        print(f"{name} estimated {peak / 2**30:.3f} GiB", flush=True)
        path = root / name / "layout.json"
        path.parent.mkdir(parents=True, exist_ok=False)
        path.write_text(json.dumps(layout.to_dict(), indent=2), encoding="utf-8")
        paths.append(str(path))
    return paths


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
    if layout.parent.name in REDUCED:
        check()
        if raw != reduced_layout(layout.parent.name).to_dict() or iters != 10:
            raise ValueError("reduced E1 requires the designated layout and ten iterations")
        spec["index_cache_policy"] = os.environ.setdefault("SOFT_INDEX_CACHE_POLICY", "require")
    args = train_argv(spec, layout.parent, run)
    if layout.parent.name in REDUCED:
        args += ["--nonuniform-overlap-grad-reduce", "on", "--nonuniform-parallel-profile-timers-warmup", "3"]
    # The normal tokenizer pads to the layout's TP LCM. Keep the 8b anchor
    # fixed even when calibration deliberately varies that LCM.
    args += ["--padded-vocab-size", "152064"]
    args[args.index("--nonuniform-parallel-profile-timers-output") + 1] = str(run / "profile.jsonl")
    run.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ["SLURM_PROCID"])
    if rank == 0:
        context = dict(hw_digest=hw_digest(seq_length=2048, micro_batch_size=1),
                       compile_disable=os.environ["TORCH_COMPILE_DISABLE"], nodes=nodes,
                       layout=layout.parent.name, argv=args, image=IMAGE)
        if layout.parent.name in REDUCED:
            context["stages"] = raw["replicas"][0]["stages"]
        (run / "context.json").write_text(json.dumps(context, indent=2), encoding="utf-8")
    endpoint = os.environ.get("SOFT_STORE_ENDPOINT", run / "rendezvous.json")
    cmd = agent_command(sys.executable, endpoint, os.environ["MASTER_ADDR"], nodes, rank,
                        [str(ROOT / "pretrain_gpt_nu.py"), *args])
    subprocess.run(cmd, cwd=ROOT, check=True, stdin=subprocess.DEVNULL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    grid = sub.add_parser("generate")
    grid.add_argument("root", type=Path)
    grid.add_argument("--hbm-gib", type=float, required=True)
    grid.add_argument("--reduced", action="store_true")
    launch = sub.add_parser("worker")
    launch.add_argument("layout", type=Path)
    launch.add_argument("run", type=Path)
    launch.add_argument("--iters", type=int, default=10)
    opts = parser.parse_args()
    if opts.cmd == "generate":
        paths = (generate_reduced if opts.reduced else generate)(opts.root.resolve(), opts.hbm_gib)
        (opts.root.parent / "layouts.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
    else:
        worker(opts.layout.resolve(), opts.run.resolve(), opts.iters)
