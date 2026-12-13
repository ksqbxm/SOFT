"""Check the extension in the training image, before any distributed launch."""
import importlib
import subprocess
from pathlib import Path

DATASETS = Path(__file__).resolve().parents[2] / "Megatron-LM/megatron/core/datasets"


def check():
    module = importlib.import_module("megatron.core.datasets.helpers_cpp")
    path = Path(module.__file__).resolve()
    if path.parent != DATASETS.resolve():
        raise RuntimeError(f"unexpected helpers_cpp from {path}")
    for name in ("build_sample_idx_int32", "build_sample_idx_int64"):
        if not callable(getattr(module, name, None)):
            raise ImportError(f"helpers_cpp lacks {name}")
    print("Verified", path, flush=True)


def ensure_helpers():
    try:
        check()
    except (ImportError, OSError) as exc:
        print("Compiling worktree dataset helpers", exc, flush=True)
        subprocess.run(["make", "-B", "-C", str(DATASETS)], check=True)
        # Load the newly built library in a fresh interpreter, including on ABI mismatch.
        subprocess.run(["python3", "-c", "from dataset_helpers import check; check()"],
                       cwd=Path(__file__).resolve().parent, check=True)


if __name__ == "__main__":
    ensure_helpers()
