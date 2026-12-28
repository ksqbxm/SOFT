"""Experiment contract and deterministic configurations (standard library only)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
from pathlib import Path


# SOFT 14B historical outside-allocator observations. Source topology and the
# actual selected layout are recorded separately: these are not per-PG tariffs.
def chain_hbm_profile(world):
    """Use the original allocation size, never the shrinking count of survivors."""
    reserve, source, observed = {
        16: (10, "2a29498-smoke-tp4-pp2", [7.556640625, 6.133, 7.469]),
        56: (10, "supplement-64-card-prior", []),
        64: (10, "2a29498-split64-commit", [6, 7.45703125, 28.24]),
        128: (10, "2a29498-w128-A11-faults1-11", [7.751953125, 20.96, 31.5, 32.456]),
        256: (10, "8e4e1f3-w256-A11-faults1-17", [7.705078125, 36.8]),
    }[world]
    return dict(version="bounded-transfer-v1", world_size=world, source=source,
                reserve_bytes=round(reserve * 2**30), historical_gib=observed,
                split_disabled=True, wave_mib=32)


SCHEMA_VERSION = 3
ATOMIC = "atomic256"
ATOMIC_VERSION = 4
# Independent, uncalibrated 64-card t0 pair. No override for production modes.
SPLIT_T0 = {"split64-1": "1", "split64-0": "0"}
_DENSE_GPT_RAW = (Path(__file__).parent / "faults/burst_v5.json").read_bytes()
BURST_V5_SHA256 = "452b107c9bf618cc8b0589e9a55e56e9694cfde0ade622119433df0f85585bd7"
if hashlib.sha256(_DENSE_GPT_RAW).hexdigest() != BURST_V5_SHA256:
    raise ValueError("changed Dense GPT contract")
DENSE_GPT = json.loads(_DENSE_GPT_RAW)["model_specs"]
GPT_ARCH = json.loads(_DENSE_GPT_RAW)["architecture"]
T0_MODELS = {"t0-14b": "14b", "t0-8b": "8b", "t0-32b": "32b"}
T0_MODELS.update({"t0-" + name: name for name in DENSE_GPT})
CHAIN_NO_FAULT = (*T0_MODELS, "reference-14b", "loss116-14b", *SPLIT_T0)
P3_MODES = {"p3-pp4": 4, "p3-pp8": 8, **dict.fromkeys(CHAIN_NO_FAULT, 8)}
# Same horizon for t0, reference and both fault families at a given scale.
LR_DECAY_ITERS = {64: 92, 128: 164, 256: 308}
CONTROL_PATH = {64: "A-11-w64", 128: "A-11-w128", 256: "A-11"}
PAPER_CKPT_INTERVAL = 20
ROOT = Path(__file__).resolve().parents[2]
IMAGE = "42.228.13.241:5000/jenkins/model_test_env/megatron:0.19.2-ubuntu22.04-dtk2610-py3.12-sf_b075-20261204-1146"
INDEX_CACHE = "/public/home/qianyj1/harry/lxh/e2e_runs/data_cache"
TOKENIZER = "/public/home/qianyj1/yuhui/models/Qwen3-8B"
DATA = "/public/home/qianyj1/yuhui/data/qwen-alpaca/alpaca_text_document"
MODELS = {
    "8b": dict(layers=36, hidden=4096, ffn=12288, heads=32, groups=8, kv=128, tp=4, pp=4),
    "14b": dict(layers=40, hidden=5120, ffn=17408, heads=40, groups=8, kv=128, tp=4, pp=4),
    "32b": dict(layers=64, hidden=5120, ffn=25600, heads=64, groups=8, kv=128, tp=8, pp=4),
}
QWEN_MODELS = tuple(MODELS)
for _model, _spec in DENSE_GPT.items():
    MODELS[_model] = dict({k: _spec[k] for k in ("layers", "hidden", "ffn", "heads", "groups", "kv")},
                          tp=4, pp=8)


def vocabulary(name):
    return DENSE_GPT[name]["padded_vocab_size"] if name in DENSE_GPT else 152576


def gpt_shape(name, world, tp, pp):
    dims = MODELS[name]
    if (DENSE_GPT[name]["world_size"] != world or tp not in (1, 2, 4, 8) or pp < 1
            or dims["layers"] % pp or world % (tp * pp) or world // (tp * pp) < 2):
        raise ValueError("invalid Dense GPT topology")
    return dict(dims, tp=tp, pp=pp)


CHAIN_SMOKE_MODEL = dict(MODELS["14b"], layers=8, tp=4, pp=2)
WORLD_SIZES = (32, 64, 128, 256)
TOPOLOGY_256 = {"8b": (8, 4), "14b": (4, 8), "32b": (8, 8)}
ENV = dict(
    PYTHONUNBUFFERED="1", LAUNCH_BACKEND="torchrun", NU_DISABLE_SPLIT_GROUP="1",
    CUDA_DEVICE_MAX_CONNECTIONS="1", HSA_FORCE_FINE_GRAIN_PCIE="1", OMP_NUM_THREADS="1",
    TOKENIZERS_PARALLELISM="false", NCCL_IB_HCA="shca_0:1,shca_1:1,shca_2:1,shca_3:1",
    NCCL_PXN_DISABLE="0", NCCL_PLUGIN_P2P="ib", NCCL_SOCKET_IFNAME="eno1",
    GLOO_SOCKET_IFNAME="eno1", NCCL_NET_PLUGIN="shca", RCCL_PXN_GPU_BALANCE="1",
    SHCA_DEBUG_MASK="0", SHCA_CMR_LOG_LEVEL="1", UCX_IB_NUM_PATHS="1",
    TORCH_COMPILE_DISABLE="1", NU_RECOVERY_WAVE_MB="64", NU_RECOVERY_SYNC_WAVES="0", NU_PREALLOC_VRAM_GB="36", NCCL_DEBUG="WARN", RCCL_DELAY_UNLINK_SHM="1",
)
CASES = ("no_fault", "single_gpu", "same_node_double", "cross_node_double", "node_failure", "continuous4")
METHODS = ("soft",)
CALIBRATION_ROOT = ROOT / "experiments/e2e_eval/calibration"
INTERVALS = (600, 1800, 3600, 7200, 30960, 78480)


RECOVERY_PROBE_ENV = ("NU_DISABLE_GRAD_OVERLAP", "NU_B7_REPLAY_RANK13", "NU_RECOVERY_KINETO", "NU_RECOVERY_REUSE_GROUPS",
                      "NU_RECOVERY_DEFER_ABORT", "NU_RECOVERY_SERIAL_ABORT", "NU_RECOVERY_SERIAL_WARMUP")


def cyclic_samples(spec: dict) -> bool:
    """Use the shared 14B cache in blocks of 128 rows per initial replica."""
    return spec.get("mode") in ("chain", *CHAIN_NO_FAULT) and spec.get("gbs") in (256, 512, 1024)


def actual_intervals(world):
    return tuple(d * (256 // world) for d in INTERVALS)


def fault_ranks(world):
    candidates = [rank for rank in range(8, world) if rank != 13]
    return [13, *random.Random(1234).sample(candidates, world // 32 - 1)]


def weak_trace(ranks):
    return [dict(event_id=i, kill_ranks=[rank]) for i, rank in enumerate(ranks)]


def atomic_case(world, name, case):
    if world == 256:
        return name == "14b" or case in ("no_fault", "single_gpu")
    return name == "8b" and case in ("no_fault", "single_gpu")


def digest(value: object) -> str:
    """Hash canonical JSON, independent of formatting."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number: {text}")
    return value


def parse_json(text: str):
    return json.loads(text, parse_float=_finite_float, parse_constant=_finite_float)


def read_json(path: str | Path) -> dict:
    """Read UTF-8 JSON."""
    return parse_json(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value: object, *, fsync: bool = False) -> None:
    """Atomically replace a JSON artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    data = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(data)
        if fsync:
            stream.flush()
            os.fsync(stream.fileno())
    temp.replace(path)


def external_dir(value: str | Path) -> Path:
    """Reject relative paths and resolved paths inside the repository."""
    path = Path(value)
    if not path.is_absolute():
        raise ValueError("--output-dir must be absolute")
    path = path.resolve()
    if path == ROOT or ROOT in path.parents:
        raise ValueError("--output-dir must be outside the repository (including symlinks)")
    return path


def run_window(mode, case, world=None):
    if mode == "loss116-14b" and case == "no_fault":
        if world != 128:
            raise ValueError("loss116-14b requires 128 cards")
        return [], 116, 0
    if mode == "reference-14b" and case == "no_fault":
        return [], LR_DECAY_ITERS[world], 0
    if mode in P3_MODES and case == "no_fault":
        return [], 20, 0
    if mode == ATOMIC and case in CASES:
        # Native iteration counts already committed steps.
        if case == "continuous4":
            return [2, 6, 10, 14], 18, PAPER_CKPT_INTERVAL
        return ([], 5, PAPER_CKPT_INTERVAL) if case == "no_fault" else ([2], 7, PAPER_CKPT_INTERVAL)
    if mode not in ("formal", "smoke") or case not in CASES:
        raise ValueError("unknown experiment mode or case")
    formal = mode == "formal"
    times = [6, 14, 22, 30] if formal else [3, 7, 11, 15]
    if case != "continuous4":
        times = times[:int(case != "no_fault")]
    end = times[-1] + (6 if formal else 11) if times else (8 if formal else 20)
    return times, end, 4 if formal else 2


def fault_trace(model: dict, world: int, case: str, mode: str, seed: int) -> list[dict]:
    """Generate one shared physical trace, excluding the controller node."""
    fixed = {"single_gpu": [13], "same_node_double": [12, 13],
             "cross_node_double": [13, 29], "node_failure": list(range(8, 16))}
    if case == "no_fault":
        return []
    times, _, _ = run_window(mode, case)
    kills = [fixed[case]] if case != "continuous4" else []
    if case == "continuous4":
        rng, used = random.Random(seed), set()
        width = model["tp"] * model["pp"]
        for i in range(4):
            replica = i % (world // width)
            candidates = [r for r in range(replica * width, (replica + 1) * width) if r >= 8 and r not in used]
            rank = rng.choice(candidates)
            used.add(rank)
            kills.append([rank])
    return [dict(event_id=i, iteration=times[i], kill_ranks=ranks,
                 **({"inject_step": times[i] + 1} if mode == ATOMIC else {})) for i, ranks in enumerate(kills)]


def initial_layer_ranges(model: dict) -> list[list[int]]:
    """Minimize the heaviest stage, preferring full earlier stages on ties."""
    count, stages = model["layers"], model["pp"]
    # T4 estimates the 8b head at 1.5 transformer layers. Other models await calibration.
    head = 1.5 if model["hidden"] == 4096 and count == 36 else 0
    width = math.ceil((count + head) / stages)
    bounds = [min(p * width, count - (stages - p)) for p in range(stages)] + [count]
    return [list(pair) for pair in zip(bounds, bounds[1:])]


def layout(model: dict, world: int, *, ranges=None, gbs=None) -> dict:
    """Emit the production v2 schema with contiguous physical replicas."""
    tp, pp = model["tp"], model["pp"]
    ranges = ranges or initial_layer_ranges(model)
    replicas = world // (tp * pp)
    if gbs is not None and (gbs <= 0 or gbs % replicas):
        raise ValueError("initial GBS must divide evenly across replicas")
    return {"version": 2, "replicas": [
        {"replica_id": d, "num_microbatches": 16 if gbs is None else gbs // replicas, "stages": [
            {"layers": ranges[p], "tp_size": tp,
             "ranks": list(range(d * tp * pp + p * tp, d * tp * pp + (p + 1) * tp))}
            for p in range(pp)]}
        for d in range(world // (tp * pp))]}


def atomic_window(case, stage):
    if case == "no_fault":
        return [3, 4, 5]
    if stage == 0:
        return []
    if case == "continuous4":
        # Validation only: the two ordinary commits after recovery/warmup.
        end = 4 * stage + 2
        return [end - 1, end]
    return [5, 6, 7]


def snapshot_dir(spec):
    return Path(spec["output_dir"]).parent / f"ckpt_restart-{spec['model_name']}-no_fault-r0" / "checkpoints"


def chain_model(name: str, world: int) -> dict:
    """Dense GPT starts at TP8 × DP2. Qwen chains keep TP4 × PP8."""
    if world not in LR_DECAY_ITERS or name not in MODELS:
        raise ValueError("wrong no-fault model or device count")
    if name in DENSE_GPT:
        return gpt_shape(name, world, 8, world // 16)
    return dict(MODELS[name], tp=4, pp=8)


def model_preset(name: str, world: int, mode="formal") -> dict:
    model = MODELS[name]
    if mode in P3_MODES:
        if mode in CHAIN_NO_FAULT:
            if name != T0_MODELS.get(mode, "14b") or (mode == "reference-14b" and world == 256):
                raise ValueError("wrong no-fault model or device count")
            return chain_model(name, world)
        if name != "32b" or world != 256:
            raise ValueError("wrong no-fault model or device count")
        return dict(model, tp=8, pp=P3_MODES[mode])
    if world == 256:
        tp, pp = (4, 4) if mode == ATOMIC and name == "8b" else TOPOLOGY_256[name]
        return dict(model, tp=tp, pp=pp)
    return dict(model)


def spec_ranges(spec):
    if "s15_overlap" in spec:
        if (spec["mode"], spec["model_name"], spec["world_size"], spec["case_id"], spec["diagnostic"]) != (
                "smoke", "8b", 32, "no_fault", True) or spec["s15_overlap"] not in ("on", "off"):
            raise ValueError("S15 requires an 8b/32 no_fault diagnostic")
        if spec["method"] == "soft" and (("NU_DISABLE_GRAD_OVERLAP" in spec["env"]) != (spec["s15_overlap"] == "off")):
            raise ValueError("S15 overlap disagrees with the SOFT environment")
        return [[9*i, 9*(i+1)] for i in range(4)]
    return initial_layer_ranges(spec["model"])


def rank_mapping(raw: dict, world: int) -> list:
    """Index physical ranks, retaining the TP slot order of the v2 layout."""
    slots = [None] * world
    for replica in raw["replicas"]:
        for index, stage in enumerate(replica["stages"]):
            if len(stage["ranks"]) != stage["tp_size"]:
                raise ValueError("invalid TP width")
            for tp_rank, rank in enumerate(stage["ranks"]):
                if type(rank) is not int or not 0 <= rank < world or slots[rank] is not None:
                    raise ValueError("duplicate or invalid rank in execution contract")
                slots[rank] = [replica["replica_id"], index, tp_rank]
    return slots


def _fingerprints(contract):
    base = {k: v for k, v in contract.items() if k not in ("rank_mapping", "initial_layout")}
    return dict(workload_id=digest(base), execution_contract_digest=digest(contract))


def _kill_plan(run, table):
    """Freeze a prefix of the admitted table. Validate targets against the pre-fault layout."""
    smoke = table["sequence_id"] == "smoke"
    domains = ("tp",) if smoke else ("tp", "pp", "dp")
    if (table["sequence_id"] not in ("smoke", "A-11-w64") or table["fault_stream_version"] != 2
            or len(table["events"]) != len(domains) or table["world_size"] != (16 if smoke else 64)):
        raise ValueError("unexpected communication kill schedule")
    layout = table["initial_layout"]
    events = []
    for i, (domain, event) in enumerate(zip(domains, table["events"]), 1):
        target, = event["active_victims"]
        owners = [(r, s) for r in layout["replicas"] for s in r["stages"] if target in s["ranks"]]
        if (not target or len(owners) != 1 or event["failed_ranks"] != [target]
                or event["fault_index"] != i or target in event["active_ranks"]):
            raise ValueError(f"invalid kill target at event {i}")
        replica, stage = owners[0]
        if ((domain == "tp" and len(stage["ranks"]) < 2)
                or (domain == "pp" and (stage["ranks"][0] != target or len(replica["stages"]) < 2))
                or (domain == "dp" and len(layout["replicas"]) < 2)):
            raise ValueError(f"rank {target} cannot participate in {domain} at event {i}")
        events.append(dict(index=i, domain=domain, step=21+6*(i-1), target=target, survivors=event["active_ranks"]))
        if domain == "dp":
            events[-1]["min_nbytes"] = 20 * 1024**2
        layout = event["layout"]
    return dict(run_id=digest([str(run), digest(table)]), directory=str(run / "measurements/kill"),
                world_size=table["world_size"], events=events)


def chain_spec(run: Path, table: dict, library: Path) -> dict:
    """Derive an elastic schedule. Iterations here are lower bounds before CV extensions."""
    if "supplement_case" in table:
        from experiments.e2e_eval.supplement_soft import supplement_spec

        return supplement_spec(table["supplement_case"], run, table, library)
    smoke = table["sequence_id"] == "smoke"
    name = table["sequence_id"]
    model = table.get("model", "14b")
    if __package__:
        from .faults.gen_sequences import BURST_NAMES, registered_burst
    else:
        from faults.gen_sequences import BURST_NAMES, registered_burst

    burst = name in BURST_NAMES
    if burst:
        trace = registered_burst(table)
        expected, = trace["events"]
        if (table.get("fault_stream_version") != (5 if model in DENSE_GPT else 3) or len(table["events"]) != 1
                or table["events"][0]["failed_ranks"] != expected["target_ranks"]
                or any(table["events"][0].get(k) != v for k, v in expected.items())):
            raise ValueError("wrong physical burst")
    elif not (smoke and model in DENSE_GPT) and model != "14b" and (model not in ("8b", "32b") or name != CONTROL_PATH.get(table["world_size"])):
        raise ValueError("model controls require the matching A-11 stream")
    scale = {f"T4-{n}": n for n in LR_DECAY_ITERS}
    multi = {f"{family}-11-w{n}": n for n in (64, 128) for family in ("A", "B")}
    if burst:
        multi[name] = table["world_size"]
    world = 16 if smoke else scale.get(name, multi.get(name, 256))
    dims = dict(CHAIN_SMOKE_MODEL) if smoke else chain_model(model, world)
    prefix = 20
    if model in DENSE_GPT:
        dims = (dict(MODELS[model], tp=4, pp=2, layers=8) if smoke else
                gpt_shape(model, world, table["tp"], table["pp"]))
        prefix = 6
    gbs = 256 if smoke else 1024 if name in scale else 4 * world
    mtti = 600 * (256 // world) if name in multi else 600
    timed = name == "A-11-short"
    if (table.get("interval_s") != (600 if timed else None)
            or (timed and len(table["events"]) != 4)
            or (name in scale and [e["failed_ranks"] for e in table["events"]] != [[34]])):
        raise ValueError("invalid T4/T5 schedule")
    if (table["initial_layout"] != layout(dims, world, gbs=gbs) or table["budget_gib"] != 30.6
            or table["gbs"] != gbs or table.get("padded_vocab_size") != vocabulary(model)
            or table.get("world_size", world) != world or table["mtti_s"] != mtti
            or bool(table["calibration_digest"]) == smoke):
        raise ValueError("invalid chain topology or calibration")
    events = table["events"]
    faults = [dict(event_id=i, iteration=prefix+6*i, kill_ranks=e["failed_ranks"], offset=e["offset"])
              for i, e in enumerate(events)]
    spec = dict(schema_version=SCHEMA_VERSION, run_id=run.name, method="soft", model_name=model,
                model=dims, world_size=world, gbs=gbs, repeat_id=0, mode="chain", case_id=table["sequence_id"],
                seed=1234, faults=faults, checkpoint_interval=0, train_iters=1500 if timed else prefix+9*len(events),
                recompute=True, image=IMAGE, env=dict(_mode_env("chain", world),
                    SOFT_CHAIN_TABLE=str(run / "table.json"),
                    NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT", TORCH_CPP_LOG_LEVEL="INFO",
                    NU_RECOVERY_WAVE_MB=str(chain_hbm_profile(world)["wave_mib"])),
                output_dir=str(run), recovery_mtti_seconds=table["mtti_s"], recovery_calibration_root=str(library),
                recovery_calibration_mode="build" if smoke else "require", overlap_grad_reduce=False,
                diagnostic=False, index_cache_policy="build", table_digest=digest(table),
                initial_layer_ranges=initial_layer_ranges(dims))
    if table.get("kill_windows"):
        # The independent per-rank supervisor owns the deadlines. An automatic
        # abort of the whole worker would defeat the in-process recovery test.
        spec["env"].update(SOFT_KILL_PLAN=json.dumps(_kill_plan(run, table), separators=(",", ":")),
                           TORCH_NCCL_ASYNC_ERROR_HANDLING="0")
    if smoke:
        spec["env"]["SOFT_EXCHANGE_TIMEOUT_S"] = "10"
    spec["env"]["SOFT_CHAIN_NODE0_RECEIPT"] = str(
        Path(INDEX_CACHE).parent / "soft_chain_20261214_p1/node0-check/verified.json")
    spec["contract"] = contract(spec)
    spec.update(_fingerprints(spec["contract"]))
    spec["config_id"] = digest(spec)
    return spec


def _mode_env(mode: str, world: int) -> dict:
    # Limit RCCL XDP allocations for the 256-rank chain and its matching t0.
    if world == 256 and (mode in T0_MODELS or mode == "chain"):
        return dict(ENV, NCCL_MAX_NCHANNELS="16")
    if mode in SPLIT_T0:
        if world != 64:
            raise ValueError("split64 needs 64 cards")
        return dict(ENV, NU_DISABLE_SPLIT_GROUP=SPLIT_T0[mode])
    return dict(ENV)


def validate_spec(spec: dict, *, historical: bool = False) -> None:
    """Check batch, head, layer and fault invariants without GPU imports."""
    if spec["mode"] == "chain":
        run = external_dir(spec["output_dir"])
        table = read_json(run / "table.json")
        if spec != chain_spec(run, table, Path(spec["recovery_calibration_root"])):
            raise ValueError("chain spec differs from its frozen table")
        return
    if "supplement_case" in spec:
        from experiments.e2e_eval.supplement_soft import supplement_spec

        if spec != supplement_spec(spec["supplement_case"], external_dir(spec["output_dir"])):
            raise ValueError("supplement t0 differs from its fixed configuration")
        return
    atomic = spec["mode"] == ATOMIC
    m, world = spec["model"], spec["world_size"]
    feasibility = spec["mode"] in P3_MODES
    expected_env = _mode_env(spec["mode"], world)
    if feasibility and (spec["method"] != "soft" or spec["case_id"] != "no_fault" or spec["faults"]
                        or spec.get("diagnostic") is not False or spec.get("overlap_grad_reduce") is not False
                        or spec.get("recovery_calibration_mode") != "build" or spec.get("image") != IMAGE
                        or spec.get("repeat_id") != 0 or spec.get("env") != expected_env
                        or "reference_mtti_s" not in spec or "index_cache_policy" not in spec):
        raise ValueError("P3 only permits one uncalibrated no-fault feasibility run with production flags")
    if world not in WORLD_SIZES or (world == 32 and spec["mode"] == "formal") or spec["method"] not in ("soft", "ckpt_restart"):
        raise ValueError("unsupported world size or method")
    if spec["model_name"] in DENSE_GPT:
        if spec["mode"] != "t0-" + spec["model_name"] or m != gpt_shape(
                spec["model_name"], world, m["tp"], m["pp"]):
            raise ValueError("wrong Dense GPT t0")
    elif m != model_preset(spec["model_name"], world, spec["mode"]):
        raise ValueError("model differs from the reference topology or dimensions")
    # Preserve the frozen v4 examples and old measurements without inferring
    # their overlap policy. Only specs with the explicit policy can launch.
    if "overlap_grad_reduce" in spec and (
            spec["mode"] == "smoke" or spec["overlap_grad_reduce"] is not False
            or spec.get("comparison_overlap", "off") != "off"):
        raise ValueError("formal evaluation requires gradient overlap off")
    comparison = "comparison_overlap" in spec
    if "donor_report" in spec and not (
            spec["donor_report"] is True and comparison and world == 32 and spec["case_id"] == "single_gpu"
            and "pin_resihp" not in spec and spec.get("overlap_grad_reduce") is False):
        raise ValueError("donor report requires a production 32-card single GPU failure")
    if comparison or "pin_resihp" in spec or "recovery_calibration_root" in spec:
        if (spec.get("comparison_overlap") not in ("off", "on") or not atomic
                or world not in (32, 64) or spec["method"] != "soft"
                or spec["model_name"] != "8b" or spec["case_id"] not in ("no_fault", "single_gpu")
                or spec.get("diagnostic") or not Path(spec.get("recovery_calibration_root", "")).is_absolute()
                or spec.get("reference_mtti_s") != 1800):
            raise ValueError("invalid ResiHP comparison configuration")
        if "pin_resihp" in spec and (world != 32 or spec["case_id"] != "single_gpu"
                                     or spec["pin_resihp"] not in ("equal", "optimal", "top1")):
            raise ValueError("invalid ResiHP layout pin")
    if spec.get("index_cache_policy", "require") != "require" and not (
            spec["index_cache_policy"] == "build" and (feasibility or comparison or (spec.get("diagnostic") and spec["mode"] == "smoke"))):
        raise ValueError("building missing indices requires an explicit smoke diagnostic or ResiHP comparison")
    legacy = historical and "reference_mtti_s" not in spec
    if spec.get("diagnostic") and not legacy and spec["mode"] == "smoke" and spec["method"] == "soft":
        expected_env.update({key: "1" for key in RECOVERY_PROBE_ENV if key in spec["env"]})
        if "NU_DISABLE_GRAD_OVERLAP" in spec["env"] and spec["case_id"] != "no_fault":
            raise ValueError("disabling gradient overlap is restricted to no_fault diagnostics")
        if "NU_B7_REPLAY_RANK13" in spec["env"] and (world, spec["model_name"], spec["case_id"]) != (32, "8b", "single_gpu"):
            raise ValueError("B7 replay requires a 32-card 8b single_gpu diagnostic")
    if legacy:
        if "TORCH_COMPILE_DISABLE" not in spec["env"]:
            expected_env.pop("TORCH_COMPILE_DISABLE")
        wave = tuple(spec["env"].get(k) for k in ("NU_RECOVERY_WAVE_MB", "NU_RECOVERY_SYNC_WAVES"))
        if wave not in (("32", "1"), ("64", "0")):
            raise ValueError("unrecognized historical wave settings")
        expected_env.update(NU_RECOVERY_WAVE_MB=wave[0], NU_RECOVERY_SYNC_WAVES=wave[1])
    else:
        d = spec.get("reference_mtti_s")
        if (type(d) is not int or d <= 0 or spec.get("recovery_mtti_seconds") != d * (256 // spec["world_size"])
                or spec.get("initial_layer_ranges") != spec_ranges(spec)
                or type(spec.get("diagnostic")) is not bool):
            raise ValueError("invalid MTTI or initial layer ranges")
        if spec.get("recovery_calibration_mode") not in ("require", "build") or (
                not feasibility and spec["mode"] != "smoke" and (spec["recovery_calibration_mode"] != "require" or spec.get("diagnostic"))):
            raise ValueError("formal evaluation requires calibration and timers off")
        if not atomic and spec["env"] != expected_env:
            raise ValueError("worker environment differs from evaluation settings")
    if atomic:
        if (spec["repeat_id"] != 0 or spec["image"] != IMAGE
                or spec["env"] != dict(expected_env, NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT")
                or not atomic_case(spec["world_size"], spec["model_name"], spec["case_id"])):
            raise ValueError("invalid atomic256 topology, environment or matrix")
    if spec.get("schema_version") != (ATOMIC_VERSION if atomic else SCHEMA_VERSION):
        raise ValueError("regenerate experiment configuration for the selected protocol")
    tp, pp = m["tp"], m["pp"]
    if any(x % tp for x in (m["heads"], m["groups"], m["hidden"], m["ffn"])):
        raise ValueError("model dimensions must divide TP")
    gbs = 4 * world if spec["mode"] in CHAIN_NO_FAULT else 128 if feasibility else 16 * world // (tp * pp)
    # The explicit 36-layer SOFT layout uses seven 5-layer stages and a 1-layer output stage.
    if (m["layers"] % pp and spec["mode"] != "t0-8b") or world % (tp * pp) or spec["gbs"] != gbs:
        raise ValueError("invalid initial layout / batch")
    _, end, interval = run_window(spec["mode"], spec["case_id"], world)
    if spec["train_iters"] != end or spec["checkpoint_interval"] != interval:
        raise ValueError("configuration differs from experiment window")
    if spec["recompute"] is not (spec["model_name"] in ("14b", "32b", *DENSE_GPT) or spec["mode"] == "t0-8b"):
        raise ValueError("configuration differs from required recompute policy")
    if atomic and (spec.get("workload_id") != digest(spec.get("contract")) or spec["fault_seed"] != 1234):
        raise ValueError("atomic workload fingerprint or shared fault seed differs")
    expected = contract(spec)
    if spec["mode"] in CHAIN_NO_FAULT and any(spec.get(k) != v for k, v in _fingerprints(expected).items()):
        raise ValueError("invalid no-fault execution contract")
    if atomic and spec["contract"].get("mtbf_s") == list(INTERVALS):
        # Small-scale manifests from 3033b3a signed the six reference intervals.
        expected["mtbf_s"] = list(INTERVALS)
    if spec.get("contract") != expected:
        raise ValueError("configuration differs from workload contract")
    expected_faults = fault_trace(m, world, spec["case_id"], spec["mode"], spec["fault_seed"])
    if digest(expected_faults) != spec["contract"]["fault_trace_hash"]:
        raise ValueError("physical fault trace differs from the configured case and seed")


def contract(spec: dict) -> dict:
    """Comparable workload fields plus a separately signed execution layout for the new chain."""
    workload = dict(model={k: v for k, v in spec["model"].items() if k not in ("tp", "pp")},
                model_name=spec["model_name"], world_size=spec["world_size"],
                gbs=spec["gbs"], mbs=1, seq_length=2048, dtype="bf16", seed=spec["seed"],
                tokenizer=TOKENIZER, data_path=DATA, split="98,1,1",
                recompute=(dict(granularity="full", method="uniform", num_layers=1) if spec["recompute"] else None),
                steady_window=dict(skip=2, take_last=5, minimum=3) if spec["mode"] == "formal" else None,
                fault_trace_hash=digest(spec["faults"]),
                architecture=dict(position="rope", rotary_base=1000000, attention="GQA",
                                  activation="swiglu", normalization="RMSNorm", qk_layernorm=True,
                                  bias_linear=False, tied_embeddings=False, attention_softmax_in_fp32=True),
                optimizer=dict(name="adam", lr=1e-5, min_lr=1e-6, betas=[0.9, 0.999],
                               eps=1e-8, weight_decay=0.01, clip_grad=1, decay="cosine",
                               warmup_iters=0, init_std=0.02, hidden_dropout=0.1, attention_dropout=0.1),
                measurement_semantics="compact-committed-batch-v3")
    if spec["mode"] == ATOMIC:
        workload.update(measurement_semantics=ATOMIC, lr_decay_iters=18, dataset_iters=18,
                        continuous_trace=fault_trace(spec["model"], spec["world_size"], "continuous4", ATOMIC, spec["fault_seed"]),
                        projection_checkpoint_interval=PAPER_CKPT_INTERVAL, mtbf_s=list(actual_intervals(spec["world_size"])),
                        steady_window=[atomic_window(spec["case_id"], i) for i in range(len(spec["faults"]) + 1)])
    if spec["mode"] in ("chain", *CHAIN_NO_FAULT):
        special = spec["case_id"] in ("smoke", "A-11-short") or spec["case_id"].startswith("T4-")
        scale = 64 if spec.get("supplement_case") and spec["world_size"] == 56 else spec["world_size"]
        workload["lr_decay_iters"] = spec["train_iters"] if special else LR_DECAY_ITERS[scale]
        raw = layout(spec["model"], spec["world_size"], ranges=spec["initial_layer_ranges"], gbs=spec["gbs"])
        workload.update(padded_vocab_size=152576, rank_mapping=rank_mapping(raw, spec["world_size"]),
                        initial_layout=raw, sample_cycle=192000, measurement_semantics="soft-chain-v2")
        if spec["mode"] == "chain":
            workload["steady_window"] = dict(skip=3, minimum=3, maximum=6, cv_limit=.03)
    if spec["model_name"] in DENSE_GPT:
        profile = DENSE_GPT[spec["model_name"]]
        workload.update(padded_vocab_size=profile["padded_vocab_size"], tokenizer="NullTokenizer",
                        data_path=profile["cache"], model_id=profile["hub"])
        workload["architecture"] = GPT_ARCH.copy()
    return workload


def surviving_ranks(spec: dict, active: list[int], killed: list[int]) -> list[int]:
    """Keep the lowest numbered complete replicas at the largest legal DP."""
    width = spec["model"]["tp"] * spec["model"]["pp"]
    damaged = {rank // width for rank in killed}
    replicas = sorted({r // width for r in active} - damaged)
    legal = [d for d in range(1, len(replicas) + 1) if spec["gbs"] % d == 0]
    if not legal:
        return []
    keep = set(replicas[:max(legal)])
    return [r for r in active if r // width in keep]


def parallel_identity(spec):
    m = spec["model"]
    return dict(tp=m["tp"], pp=m["pp"], dp=spec["world_size"] // (m["tp"] * m["pp"]),
                recompute=spec["recompute"])


def generate(output: Path, world: int = 128, repeats: int = 3, mode: str = "formal",
             models: tuple = QWEN_MODELS, methods: tuple = METHODS, cases: tuple = CASES,
             seed: int = 1234, fault_seed: int = 1234, reference_mtti_s: int = 1800,
             calibration_mode: str = "require", diagnostic: bool = False, s15_overlap=None,
             index_cache_policy: str = "require", comparison_library: Path | None = None,
             comparison_overlap: str | None = None, pin_resihp: str | None = None,
             donor_report: bool = False, topology=None) -> Path:
    """Generate a de-duplicated matrix; JSON files are also valid YAML."""
    output = external_dir(output)
    if world not in WORLD_SIZES or repeats < 1 or mode not in ("formal", "smoke", ATOMIC, *P3_MODES):
        raise ValueError("invalid world size, repeats or mode")
    if (output / "manifest.json").exists():
        raise FileExistsError("manifest already exists; choose a new output directory")
    env = _mode_env(mode, world)
    if diagnostic and mode == "smoke":
        env.update({key: "1" for key in RECOVERY_PROBE_ENV if os.environ.get(key) == "1"})
    version = SCHEMA_VERSION
    if mode == ATOMIC:
        if repeats != 1:
            raise ValueError("atomic v4 requires one repeat")
        env = dict(ENV, NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT")
        version = ATOMIC_VERSION
    manifest = dict(schema_version=version, output_dir=str(output), world_size=world, mode=mode,
                    image=IMAGE, env=env, runs=[])
    for name in models:
        m = gpt_shape(name, world, *topology) if topology else model_preset(name, world, mode)
        for method in methods:
            for case in cases:
                if name != "14b" and case in ("same_node_double", "cross_node_double", "node_failure"):
                    continue
                if mode == ATOMIC and not atomic_case(world, name, case):
                    continue
                _, end, interval = run_window(mode, case, world)
                for repeat in range(repeats):
                    run_id = f"{method}-{name}-{case}-r{repeat}"
                    faults = fault_trace(m, world, case, mode, fault_seed)
                    spec = dict(schema_version=version, run_id=run_id, method=method, model_name=name,
                                model=m, world_size=world,
                                gbs=4 * world if mode in CHAIN_NO_FAULT else 128 if mode in P3_MODES else 16 * world // (m["tp"] * m["pp"]),
                                repeat_id=repeat, mode=mode, case_id=case, seed=seed, faults=faults,
                                fault_seed=fault_seed, checkpoint_interval=interval, train_iters=end,
                                recompute=name in ("14b", "32b", *DENSE_GPT) or mode == "t0-8b",
                                image=IMAGE, env=env, output_dir=str(output / run_id),
                                reference_mtti_s=reference_mtti_s, recovery_mtti_seconds=reference_mtti_s * (256 // world),
                                recovery_calibration_mode=calibration_mode, diagnostic=diagnostic,
                                index_cache_policy=index_cache_policy)
                    if mode != "smoke":
                        spec["overlap_grad_reduce"] = False
                    if comparison_library is not None:
                        spec.update(comparison_overlap="off" if comparison_overlap is None else comparison_overlap,
                                    recovery_calibration_root=str(comparison_library))
                    if donor_report:
                        spec["donor_report"] = True
                    if pin_resihp is not None:
                        spec["pin_resihp"] = pin_resihp
                    if s15_overlap is not None:
                        spec["s15_overlap"] = s15_overlap
                    spec["initial_layer_ranges"] = spec_ranges(spec)
                    spec["contract"] = contract(spec)
                    if mode in CHAIN_NO_FAULT:
                        spec.update(_fingerprints(spec["contract"]))
                    if mode == ATOMIC:
                        spec["workload_id"] = digest(spec["contract"])
                    validate_spec(spec)
                    spec["config_id"] = digest(spec)
                    directory = output / "configs" / run_id
                    write_json(directory / "spec.json", spec)
                    write_json(directory / "layout.json", layout(m, world, ranges=spec["initial_layer_ranges"], gbs=spec["gbs"]))
                    if faults:
                        write_json(directory / "faults.json", {"inject_faults": True, "faults": [
                            {"iteration": e["iteration"], "kill_ranks": e["kill_ranks"]} for e in faults]})
                    manifest["runs"].append(str(directory / "spec.json"))
    if not manifest["runs"]:
        raise ValueError("the requested model and case are not in the paper matrix")
    if mode == ATOMIC:
        manifest["runs"].sort(key=lambda p: Path(p).parent.name != "soft-14b-single_gpu-r0")
    write_json(output / "manifest.json", manifest)
    return output / "manifest.json"


def train_argv(spec: dict, config_dir: Path, run_dir: Path, load: bool = False) -> list[str]:
    """Build exact Megatron arguments; the caller supplies distributed arguments."""
    m = spec["model"]
    args = """--use-mcore-models --transformer-impl local --no-persist-layer-norm --no-data-sharding
    --seq-length 2048 --max-position-embeddings 2048 --position-embedding-type rope --rotary-base 1000000
    --swiglu --normalization RMSNorm --disable-bias-linear --qk-layernorm
    --untie-embeddings-and-output-weights --group-query-attention --num-query-groups 8 --kv-channels 128
    --attention-softmax-in-fp32 --no-masked-softmax-fusion --no-gradient-accumulation-fusion
    --bf16 --micro-batch-size 1 --context-parallel-size 1 --eval-iters 0 --eval-interval 100000 --log-interval 1
    --no-align-grad-reduce --optimizer adam --lr 1e-5 --min-lr 1e-6 --lr-decay-style cosine
    --lr-warmup-iters 0 --adam-beta1 0.9 --adam-beta2 0.999 --adam-eps 1e-8
    --weight-decay 0.01 --clip-grad 1 --init-method-std 0.02 --attention-dropout 0.1
    --hidden-dropout 0.1 --tokenizer-type HuggingFaceTokenizer --split 98,1,1
    --use-tp-pp-dp-mapping""".split()
    values = {"num-layers": m["layers"], "hidden-size": m["hidden"], "ffn-hidden-size": m["ffn"],
              "num-attention-heads": m["heads"], "tensor-model-parallel-size": m["tp"],
              "pipeline-model-parallel-size": m["pp"], "global-batch-size": spec["gbs"],
              "train-iters": spec["train_iters"], "seed": spec["seed"], "tokenizer-model": TOKENIZER,
              "data-path": DATA,
              "data-cache-path": INDEX_CACHE if "index_cache_policy" in spec else run_dir / "data_cache"}
    if spec.get("model_name") in DENSE_GPT:
        profile = DENSE_GPT[spec["model_name"]]
        args.remove("--qk-layernorm")
        args.remove("--swiglu")
        args.remove("--group-query-attention")
        args[args.index("--num-query-groups")+1] = str(m["heads"])
        args[args.index("--position-embedding-type")+1] = "learned_absolute"
        args[args.index("--normalization")+1] = "LayerNorm"
        start = args.index("--rotary-base")
        del args[start:start + 2]
        args.append("--no-bias-gelu-fusion")
        args[args.index("--tokenizer-type")+1] = "NullTokenizer"
        del values["tokenizer-model"], values["data-path"]
        # Mock indices only. The evaluation hook verifies and serves frozen token rows.
        args += ["--mock-data", "--vocab-size", str(profile["padded_vocab_size"]),
                 "--padded-vocab-size", str(profile["padded_vocab_size"]), "--norm-epsilon", "1e-5"]
    for key, value in values.items():
        args += [f"--{key}", str(value)]
    if spec["recompute"]:
        args += ["--recompute-granularity", "full", "--recompute-method", "uniform", "--recompute-num-layers", "1"]
    if spec["mode"] in ("chain", *CHAIN_NO_FAULT):
        divisor = 1024 // m["tp"] if spec.get("supplement_case") else 256
        args += ["--make-vocab-size-divisible-by", str(divisor), "--lr-decay-iters", str(spec["contract"]["lr_decay_iters"])]
    if spec["mode"] == ATOMIC:
        args += ["--lr-decay-iters", "18"]
    if spec["method"] == "soft":
        args += ["--nonuniform-parallel-layout", str(config_dir / "layout.json"),
                 "--recovery-engine", "planner",
                 "--recovery-calibration-root", str(spec.get("recovery_calibration_root", CALIBRATION_ROOT)),
                 "--recovery-calibration-mode", spec["recovery_calibration_mode"],
                 "--recovery-mtti-seconds", str(spec["recovery_mtti_seconds"])]
        if spec.get("diagnostic"):
            output = run_dir / "measurements" / "nu_profile.jsonl"
            args += ["--timing-log-level", "2", "--timing-log-option", "all",
                     "--nonuniform-parallel-profile-timers",
                     "--nonuniform-parallel-profile-timers-output", str(output)]
        if spec.get("overlap_grad_reduce") is False or spec.get("env", {}).get("NU_DISABLE_GRAD_OVERLAP") == "1":
            args += ["--nonuniform-overlap-grad-reduce", "off"]
        if spec["faults"]:
            args += ["--nonuniform-parallel-prototype-elastic-config", str(config_dir / "faults.json")]
    elif "s15_overlap" in spec:
        # No checkpoint I/O in this no-fault compute comparison.
        args += ["--ckpt-format", "torch", "--timing-log-level", "2", "--timing-log-option", "all"]
        if spec["s15_overlap"] == "on":
            args += ["--overlap-grad-reduce"]
    elif spec["mode"] == ATOMIC:
        args += ["--ckpt-format", "torch"]
        if spec["case_id"] == "no_fault":
            args += ["--save", str(snapshot_dir(spec)), "--save-interval", "2"]
        if load:
            # Restore consumed samples from iter 2 using the fault run's longer scheduler horizon.
            args += ["--load", str(snapshot_dir(spec)), "--ckpt-step", "2", "--exit-on-missing-checkpoint",
                     "--override-opt_param-scheduler"]
    else:
        args += ["--ckpt-format", "torch", "--save", str(run_dir / "checkpoints"),
                 "--save-interval", str(spec["checkpoint_interval"])]
        if load:
            args += ["--load", str(run_dir / "checkpoints")]
    validate_train_argv(spec, args)
    return args


def validate_train_argv(spec: dict, args: list[str]) -> None:
    """Check actual worker argv, including --option=value spellings."""
    if "index_cache_policy" in spec:
        cache = [i for i, token in enumerate(args) if token.partition("=")[0] == "--data-cache-path"]
        if len(cache) != 1 or args[cache[0]:cache[0]+2] != ["--data-cache-path", INDEX_CACHE]:
            raise ValueError("evaluation requires the shared GPTDataset index cache")
    options = [token.partition("=")[0] for token in args]
    if spec.get("model_name") in DENSE_GPT:
        dims = DENSE_GPT[spec["model_name"]]
        expected = {"--position-embedding-type": "learned_absolute", "--normalization": "LayerNorm",
                    "--num-query-groups": str(dims["heads"]), "--padded-vocab-size": "51200",
                    "--ffn-hidden-size": str(dims["ffn"]), "--num-attention-heads": str(dims["heads"]),
                    "--hidden-size": str(dims["hidden"]), "--kv-channels": "128",
                    "--max-position-embeddings": "2048", "--tokenizer-type": "NullTokenizer"}
        if (any(options.count(k) != 1 or args[options.index(k):options.index(k)+2] != [k, v]
                for k, v in expected.items())
                or not {"--untie-embeddings-and-output-weights", "--disable-bias-linear"} <= set(options)
                or {"--rotary-base", "--swiglu", "--qk-layernorm", "--group-query-attention",
                    "--use-rotary-position-embeddings", "--sequence-parallel"} & set(options)):
            raise ValueError("Dense GPT architecture differs from the v5 contract")
    if spec["mode"] in ("chain", *CHAIN_NO_FAULT):
        if spec["checkpoint_interval"] or "--save" in options or "--load" in options:
            raise ValueError("SOFT chains and no-fault measurements must not use checkpoints")
        decay = "--lr-decay-iters"
        if (options.count(decay) != 1 or args[options.index(decay):options.index(decay)+2]
                != [decay, str(spec["contract"]["lr_decay_iters"])]):
            raise ValueError("learning rate schedule differs from the scale contract")
        flag = "--make-vocab-size-divisible-by"
        divisor = 1024 // spec["model"]["tp"] if spec.get("supplement_case") else 256
        if (options.count(flag) != 1 or args[options.index(flag):options.index(flag)+2] != [flag, str(divisor)]
                or spec["contract"]["padded_vocab_size"] != vocabulary(spec["model_name"])
                or ("--padded-vocab-size" in options) != (spec["model_name"] in DENSE_GPT)):
            raise ValueError("chain requires fixed padded vocabulary")
    overlap_option = "--nonuniform-overlap-grad-reduce"
    formal = spec["mode"] != "smoke"
    if spec["mode"] in P3_MODES:
        validate_spec(spec)
        if any(flag in options for flag in ("--nonuniform-parallel-prototype-elastic-config", "--save", "--load")):
            raise ValueError("P3 cannot inject faults or access checkpoints")
    if formal and (spec.get("overlap_grad_reduce") is not False or spec.get("comparison_overlap", "off") != "off"
                   or "--overlap-grad-reduce" in options):
        raise ValueError("regenerate the formal spec and launch with gradient overlap off")
    if spec["method"] != "soft":
        if formal and overlap_option in options:
            raise ValueError("nonuniform gradient overlap option is SOFT-only")
        return
    disabled = formal or spec.get("env", {}).get("NU_DISABLE_GRAD_OVERLAP") == "1"
    if options.count(overlap_option) != int(disabled):
        raise ValueError("gradient overlap option conflicts with spec")
    if disabled:
        i = options.index(overlap_option)
        if args[i:i+2] != [overlap_option, "off"] or "--overlap-grad-reduce" in options or (
                not formal and (not spec.get("diagnostic") or spec.get("faults"))):
            raise ValueError("invalid gradient overlap option")
    if "--disable-jit-fuser" in options:
        raise ValueError("unsupported --disable-jit-fuser")
    if spec["mode"] != "smoke" and any(
        option.startswith("--") and ("timing" in option or "timer" in option or "profil" in option)
        for option in options
    ):
        raise ValueError("diagnostic flags are forbidden during formal evaluation")
    for key, expected in (("--recovery-calibration-mode", spec["recovery_calibration_mode"]),
                          ("--recovery-mtti-seconds", str(spec["recovery_mtti_seconds"])),
                          ("--recovery-calibration-root", str(spec.get("recovery_calibration_root", CALIBRATION_ROOT)))):
        if options.count(key) != 1:
            raise ValueError(f"expected one {key}")
        i = options.index(key)
        value = args[i].split("=", 1)[1] if "=" in args[i] else (args[i + 1] if i + 1 < len(args) else None)
        if value != expected or (key == "--recovery-calibration-mode" and formal
                                 and spec["mode"] not in P3_MODES and value != "require"
                                 and not (spec["mode"] == "chain" and spec["world_size"] == 16 and value == "build")):
            raise ValueError(f"{key} conflicts with the evaluation spec")


def source_identity() -> dict:
    """Record source provenance without altering the Git index."""
    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()
    return dict(commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")))
