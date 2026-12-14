"""Load the checkout's native GPTDataset in a dedicated CPU export process."""

import importlib
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

from experiments.e2e_eval import dataset_helpers
from experiments.e2e_eval.config import INDEX_CACHE, ROOT, TOKENIZER


def prepare() -> ModuleType:
    """Skip training package initializers while retaining native dataset code and helpers."""
    if "megatron" in sys.modules:
        raise RuntimeError("Run the sample exporter in a fresh Python interpreter")

    def namespace(name):
        module = ModuleType(name)
        module.__path__ = [str((ROOT / "Megatron-LM").joinpath(*name.split(".")))]
        sys.modules[name] = module
        if "." in name:
            parent, attr = name.rsplit(".", 1)
            setattr(sys.modules[parent], attr, module)
        return module

    # The only core utility needed by the single-process dataset stack is logging.
    namespace("megatron")
    namespace("megatron.core")
    namespace("megatron.core.utils").log_single_rank = lambda logger, level, msg: logger.log(level, msg)
    tokenizers = namespace("megatron.core.tokenizers")
    tokenizers.MegatronTokenizerBase = importlib.import_module(
        "megatron.core.tokenizers.base_tokenizer"
    ).MegatronTokenizerBase
    module = importlib.import_module("megatron.core.datasets.gpt_dataset")
    module.torch.set_num_threads(1)
    try:
        dataset_helpers.check()
    except (ImportError, OSError):
        # Recheck here. A fresh, unisolated import would activate training extensions.
        subprocess.run(["make", "-B", "-C", str(dataset_helpers.DATASETS)], check=True)
        sys.modules.pop("megatron.core.datasets.helpers_cpp", None)
        importlib.invalidate_caches()
        dataset_helpers.check()
    if any(k.startswith(("flash_attn", "hcu_megatron", "transformer_engine")) for k in sys.modules):
        raise RuntimeError("training extensions imported in CPU exporter")
    return module


def training_set(module: ModuleType, data_prefix: str, count: int, index_dir: Path):
    """Build the native 98% train split for an already tokenized Qwen3 prefix."""
    import numpy as np

    if index_dir.resolve().is_relative_to(Path(INDEX_CACHE).resolve()):
        raise ValueError("Use a private export index directory")
    # No text is encoded. The caller verifies the source tokenizer and its special IDs.
    tokenizer = SimpleNamespace(
        vocab_size=151669, pad=151643, eos=151645, eod=151645,
        unique_identifiers=dict(tokenizer_path=TOKENIZER, pad=151643, eod=151645),
    )
    config = module.GPTDatasetConfig(
        random_seed=1234, sequence_length=2048, split="98,1,1", blend=([data_prefix], None),
        tokenizer=tokenizer, path_to_cache=str(index_dir), reset_attention_mask=False,
        reset_position_ids=False, eod_mask_loss=False, create_attention_mask=False,
        add_extra_token_to_sequence=True,
    )
    cls = module.GPTDataset
    data = cls.build_low_level_dataset(data_prefix, config)
    size = cls.numel_low_level_dataset(data)
    begin, end = config.split_matrix[module.Split.train.value]
    indices = np.arange(round(begin * size), round(end * size), dtype=np.int32)
    if not data.sequence_lengths[indices].sum():
        raise ValueError("Empty Qwen3 training split")
    return cls(data, data_prefix, indices, count, module.Split.train, config)
