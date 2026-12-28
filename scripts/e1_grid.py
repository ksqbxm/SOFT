"""Generate and launch the E1 stage-service grid inside the training container."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "Megatron-LM")]

from experiments.e2e_eval.config import ENV, IMAGE, DENSE_GPT, MODELS, train_argv, vocabulary
from experiments.e2e_eval.dataset_helpers import check
from experiments.e2e_eval.planner_cpu.recovery_decision.calibration import hw_digest
from experiments.e2e_eval.planner_cpu.recovery_decision.layout_gen import (
    GRID_LAYER_CHOICES,
    generate_e1_grid_layouts,
    layout_from_spec,
)
from experiments.e2e_eval.planner_cpu.recovery_decision.model_shape import (
    qwen3_8b_shape,
    replica_stage_memory_estimator,
)
from experiments.e2e_eval.store_launch import agent_command

# Nodes and segment order from the reduced plan. Keep the wider groups
# contiguous within a node, independent of pipeline order.
REDUCED = {
    "fitting-1n-A": [(1, 2), (1, 4), (2, 9), (4, 21)],
    "fitting-2n-B": [(2, 5), (1, 2), (1, 3), (2, 5), (8, 16), (2, 5)],
    "fitting-2n-C": [(8, 12), (8, 24)],
    "holdout-2n-D": [(1, 2), (1, 3), (2, 6), (4, 9), (8, 16)],
}
REDUCED_14B = {
    "fitting-2n-14b-A": [(1, 1), (2, 4), (8, 24), (4, 10), (1, 1)],
    "fitting-2n-14b-B": [(2, 4), (1, 2), (1, 4), (2, 10), (8, 16), (2, 4)],
    "fitting-2n-14b-C": [(8, 17), (4, 13), (4, 10)],
    "fitting-2n-14b-D": [(4, 9), (4, 9), (8, 22)],
    "holdout-2n-14b-E": [(1, 2), (1, 3), (2, 6), (4, 11), (8, 18)],
}

# Keep the original 8B diagnostics separate. Chain grids fit every TP and
# role from the current model, with 16 microbatches and full recomputation.
CHAIN_GRIDS = {
    "g6b7": {
        "fitting-2n-g6b7-A": [(1, 1), (2, 4), (8, 16), (4, 10), (1, 1)],
        "fitting-2n-g6b7-B": [(2, 4), (1, 2), (1, 4), (2, 8), (8, 10), (2, 4)],
        "fitting-2n-g6b7-C": [(8, 11), (4, 11), (4, 10)],
        "fitting-2n-g6b7-D": [(4, 7), (4, 9), (8, 16)],
        "holdout-2n-g6b7-E": [(1, 2), (1, 3), (2, 6), (4, 9), (8, 12)],
    },
    "g13b": {
        "fitting-2n-g13b-A": [(1, 1), (2, 4), (8, 24), (4, 10), (1, 1)],
        "fitting-2n-g13b-B": [(2, 4), (1, 2), (1, 4), (2, 10), (8, 16), (2, 4)],
        "fitting-2n-g13b-C": [(8, 17), (4, 13), (4, 10)],
        "fitting-2n-g13b-D": [(4, 9), (4, 9), (8, 22)],
        "holdout-2n-g13b-E": [(1, 2), (1, 3), (2, 6), (4, 11), (8, 18)],
    },
    "g30b": {
        "fitting-3n-g30b-A": [(1, 1), (2, 4), (8, 17), (8, 17), (4, 8), (1, 1)],
        "fitting-3n-g30b-B": [(2, 4), (1, 1), (1, 2), (2, 5), (8, 16), (8, 16), (2, 4)],
        "fitting-3n-g30b-C": [(8, 15), (8, 16), (4, 9), (4, 8)],
        "fitting-3n-g30b-D": [(4, 8), (4, 8), (8, 16), (8, 16)],
        "holdout-3n-g30b-E": [(1, 1), (1, 2), (2, 4), (4, 8), (8, 16), (8, 17)],
    },
    "8b": {
        "fitting-2n-8b-A": [(1, 1), (2, 4), (8, 20), (4, 10), (1, 1)],
        "fitting-2n-8b-B": [(2, 4), (1, 2), (1, 4), (2, 10), (8, 12), (2, 4)],
        "fitting-2n-8b-C": [(8, 13), (4, 13), (4, 10)],
        "fitting-2n-8b-D": [(4, 9), (4, 9), (8, 18)],
        "holdout-2n-8b-E": [(1, 2), (1, 3), (2, 6), (4, 11), (8, 14)],
    },
    "14b": REDUCED_14B,
    "32b": {
        "fitting-3n-32b-A": [(1, 1), (2, 5), (8, 23), (8, 23), (4, 11), (1, 1)],
        "fitting-3n-32b-B": [(2, 4), (1, 2), (1, 3), (2, 6), (8, 22), (8, 23), (2, 4)],
        "fitting-3n-32b-C": [(8, 20), (8, 21), (4, 12), (4, 11)],
        "fitting-3n-32b-D": [(4, 10), (4, 10), (8, 22), (8, 22)],
        "holdout-3n-32b-E": [(1, 1), (1, 2), (2, 6), (4, 12), (8, 23), (8, 20)],
    },
}
CHAIN_MODEL = {name: model for model, grid in CHAIN_GRIDS.items() for name in grid}


def model_dims(model_name: str) -> SimpleNamespace:
    """Expected tokenizer-padded architecture used by both the fit and the planner."""
    target = model_name.removesuffix("-control")
    m = MODELS[target]
    return SimpleNamespace(num_layers=m["layers"], hidden_size=m["hidden"], ffn_hidden_size=m["ffn"],
                           num_attention_heads=m["heads"], num_query_groups=m["groups"], kv_channels=m["kv"],
                           padded_vocab_size=152064 if model_name == "8b" else vocabulary(target),
                           recompute_granularity=None if model_name == "8b" else "full",
                           seq_length=2048, micro_batch_size=1, impl="local")


def e1_shape(model_name):
    dims = model_dims(model_name)
    return qwen3_8b_shape(hidden_size=dims.hidden_size, num_attention_heads=dims.num_attention_heads,
                          num_query_groups=dims.num_query_groups, kv_channels=dims.kv_channels,
                          ffn_hidden_size=dims.ffn_hidden_size, vocab_size=dims.padded_vocab_size,
                          recompute_full=dims.recompute_granularity == "full",
                          learned_positions=2048 if model_name.removesuffix("-control") in DENSE_GPT else 0)


def reduced_layout(name):
    """Pack a single replica with no cross-node TP groups."""
    chain_model = CHAIN_MODEL.get(name)
    stages = (CHAIN_GRIDS[chain_model] if chain_model else REDUCED)[name]
    ranks = {}
    start = 0
    # Each TP8 group fills one node. Pack the remaining node
    # in stage order so the first stage leads on rank zero even for TP1.
    order = (sorted(enumerate(stages), key=lambda r: (r[1][0] == 8) != (stages[0][0] == 8))
             if chain_model else sorted(enumerate(stages), key=lambda r: -r[1][0]))
    for i, (tp, _) in order:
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
    return layout_from_spec([(0, 16 if chain_model else 32, spec)])


def generate_reduced(root, hbm_gib, model_name="8b"):
    """Check the model's activation envelope with zero prior-state residency."""
    paths = []
    target = model_name.removesuffix("-control")
    for name in (REDUCED if model_name == "8b" else CHAIN_GRIDS[target]):
        layout = reduced_layout(name)
        replica, = layout.replicas
        estimator = replica_stage_memory_estimator(
            e1_shape(model_name), MODELS[target]["layers"], source=layout, resident_fraction=0)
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
    model_name = CHAIN_MODEL.get(layout.parent.name)
    reduced = bool(model_name) or layout.parent.name in REDUCED
    spec = dict(model_name=model_name, model=dict(MODELS[model_name or "8b"], tp=1, pp=1),
                gbs=16 if model_name else 32, method="soft",
                recompute=bool(model_name), mode="smoke", diagnostic=True, seed=1234, faults=[],
                train_iters=iters, recovery_calibration_mode="build",
                recovery_mtti_seconds=1800 * 256 // (8 * nodes))
    if model_name:
        spec["env"] = {"NU_DISABLE_GRAD_OVERLAP": "1"}
    if reduced:
        check()
        if raw != reduced_layout(layout.parent.name).to_dict() or iters != 10:
            raise ValueError("reduced E1 requires the designated layout and ten iterations")
        spec["index_cache_policy"] = os.environ.setdefault("SOFT_INDEX_CACHE_POLICY", "require")
    args = train_argv(spec, layout.parent, run)
    if layout.parent.name in REDUCED:
        args += ["--nonuniform-overlap-grad-reduce", "on"]
    if reduced:
        args += ["--nonuniform-parallel-profile-timers-warmup", "3"]
    # The normal tokenizer pads to the layout's TP LCM. Keep the 8b anchor
    # fixed even when calibration deliberately varies that LCM.
    if model_name != "14b" and model_name not in DENSE_GPT:
        args += ["--padded-vocab-size", "152576" if model_name else "152064"]
    args[args.index("--nonuniform-parallel-profile-timers-output") + 1] = str(run / "profile.jsonl")
    run.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ["SLURM_PROCID"])
    if rank == 0:
        context = dict(hw_digest=hw_digest(seq_length=2048, micro_batch_size=1),
                       compile_disable=os.environ["TORCH_COMPILE_DISABLE"], nodes=nodes,
                       layout=layout.parent.name, argv=args, image=IMAGE)
        if reduced:
            context["stages"] = raw["replicas"][0]["stages"]
        if model_name:
            context.update(model_name=model_name, num_microbatches=spec["gbs"],
                           hardware_env={k: os.environ.get(k, "") for k in
                                         ("HSA_OVERRIDE_GFX_VERSION", "DTK_VERSION", "TORCH_COMPILE_DISABLE")})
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
    grid.add_argument("--model", choices=("8b", "14b", "8b-control", "32b-control",
                                          *(f"{m}-control" for m in DENSE_GPT)), default="8b")
    launch = sub.add_parser("worker")
    launch.add_argument("layout", type=Path)
    launch.add_argument("run", type=Path)
    launch.add_argument("--iters", type=int, default=10)
    opts = parser.parse_args()
    if opts.cmd == "generate":
        if opts.model != "8b" and not opts.reduced:
            parser.error("chain E1 requires --reduced")
        paths = (generate_reduced(opts.root.resolve(), opts.hbm_gib, opts.model) if opts.reduced
                 else generate(opts.root.resolve(), opts.hbm_gib))
        (opts.root.parent / "layouts.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
    else:
        worker(opts.layout.resolve(), opts.run.resolve(), opts.iters)
