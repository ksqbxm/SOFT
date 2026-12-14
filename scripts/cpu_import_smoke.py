"""Cold import in the same device-free container as the requested CPU entry point."""
import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def check(entry: str) -> None:
    """Import the selected worker and its lazy dependencies, without evaluating a layout."""
    if any(os.environ.get(key) != "" for key in (
            "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")):
        raise RuntimeError("CPU import check requires all device masks to be empty")
    if any(Path(name).exists() for name in ("/dev/kfd", "/dev/mkfd", "/dev/nvidia0", "/dev/dri")):
        raise RuntimeError("device exposed to the CPU import check")
    if entry == "node0-check":
        importlib.import_module("check_node0_agent")
        importlib.import_module("torch.distributed.run")
        from torch.distributed import PrefixStore, TCPStore  # noqa: F401
    elif entry == "samples14":
        # Match the real worker's cold import order, including its CPU-only C++ helper.
        importlib.import_module("scripts.export_samples14")
        importlib.import_module("scripts.sample14_dataset").prepare()
    elif entry == "chain":
        for name in ("scripts.t3_fast", "experiments.e2e_eval.chain_planner",
                     "experiments.e2e_eval.planner_cpu.recovery_decision.online",
                     "experiments.e2e_eval.chain_report"):
            importlib.import_module(name)
    elif entry in ("t3-14b", "p3-cpu"):
        importlib.import_module("experiments.e2e_eval.chain_planner")
    elif entry in ("sync14-check", "sync14-fit"):
        importlib.import_module("sync14_probe").cpu_modules()
    elif entry in ("e1_grid", "e1_fit", "check_timer_diff", "build_calibration_library"):
        importlib.import_module(entry)
        if entry == "e1_fit":
            importlib.import_module("e1_grid")
            importlib.import_module("scipy.optimize")
            importlib.import_module("experiments.e2e_eval.planner_cpu.recovery_decision.stack")
    else:
        raise ValueError(f"unknown CPU entry {entry}")
    forbidden = ("flash_attn", "transformer_engine", "hcu_megatron", "apex", "triton")
    if entry != "samples14":
        forbidden += ("megatron",)
    if entry in ("node0-check", "samples14"):
        torch = sys.modules["torch"]
        if torch.cuda.is_initialized():
            raise RuntimeError(f"{entry} initialized the GPU on import")
        print("CPU torch import OK", torch.__version__, "GPU initialized=False", flush=True)
    else:
        forbidden += ("torch",)
    loaded = sorted(name for name in sys.modules if name.startswith(forbidden))
    if loaded:
        raise RuntimeError(f"{entry} loaded training modules: {loaded[:10]}")
    print("CPU import OK", entry, flush=True)


if __name__ == "__main__":
    check(sys.argv[1])
