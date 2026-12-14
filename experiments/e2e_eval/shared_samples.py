"""Read the common SOFT, ckpt, ResiHP and Chameleon 14B rows by global sample ID."""
import hashlib
from pathlib import Path

if __package__:
    from .config import DATA, TOKENIZER, read_json
else:
    from config import DATA, TOKENIZER, read_json

RUNS = Path("/public/home/qianyj1/harry/lxh/e2e_runs")
CACHE = RUNS / "soft_samples_14b_s1234_n192000_v1"
COUNT, SEQ, GBS, VOCAB = 192000, 2048, 128, 152576
COLUMNS = {"tokens": "<i8", "labels": "<i8", "loss_mask": "<f4", "position_ids": "<i8"}
TOKENIZER_SHA256 = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"


def applies(spec):
    """Include initial and recovered 14B evaluation layouts, independent of live DP."""
    return (spec["method"] == "soft" and spec["model_name"] == "14b" and spec["gbs"] == GBS
            and (spec.get("mode") == "chain" or (spec["model"]["tp"], spec["model"]["pp"]) == (8, 4)))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def witness(arrays, idx):
    """Match entrypoint.consumed_batches and the ckpt reader, including native dtypes."""
    h = hashlib.sha256()
    for name in ("tokens", "labels", "loss_mask"):
        h.update(arrays[name][idx].tobytes())
    return [idx, int(arrays["loss_mask"][idx].sum()), h.hexdigest()]


def verify(root, count=COUNT):
    """Verify all payloads once on the controller, outside training."""
    cache = read_json(root / "cache.json")
    sums = {name: value for value, name in (
        line.split() for line in (root / "SHA256SUMS").read_text().splitlines())}
    files = {name + ".npy" for name in (*COLUMNS, "sample_ids")}
    if set(sums) != files | {"samples.json", "effective.json", "cache.json", "manifest.json", "t0_diff.json"}:
        raise ValueError("incomplete shared cache checksum list")
    for name, expected in sums.items():
        path = root / name
        if path.is_symlink() or sha(path) != expected:
            raise ValueError(f"shared cache checksum mismatch: {name}")
    contract = cache["reference_contract"]
    if (cache["count"] != count or len(cache["batch_sha256"]) != count // GBS or cache["seq"] != SEQ or contract["seed"] != 1234
            or contract["gbs"] != GBS or contract["model_name"] != "14b"
            or contract["padded_vocab_size"] != VOCAB or contract["split"] != "98,1,1"
            or contract["tokenizer"] != TOKENIZER or contract["data_path"] != DATA
            or cache["evidence_identity"]["input_sha256"]["tokenizer.json"] != TOKENIZER_SHA256
            or cache["files"] != {name: sums[name + ".npy"] for name in (*COLUMNS, "sample_ids")}):
        raise ValueError("incompatible shared 14B cache")
    return sums["cache.json"]


class SharedRows:
    """Read-only mappings. Return private tensors so workers cannot mutate shared pages."""

    def __init__(self, root, expected_sha, count=COUNT):
        import numpy as np

        if sha(root / "cache.json") != expected_sha:
            raise ValueError("cache identity changed after launch")
        self.rows = {}
        for key, dtype in {**COLUMNS, "sample_ids": "<i8"}.items():
            a = np.load(root / (key + ".npy"), mmap_mode="r", allow_pickle=False)
            if a.dtype != dtype or a.shape != ((count,) if key == "sample_ids" else (count, SEQ)):
                raise ValueError(f"bad shared array {key}")
            self.rows[key] = a
        self.mask = None

    def get(self, dataset, idx):
        import torch

        if idx is None or not 0 <= idx < len(self.rows["sample_ids"]) or self.rows["sample_ids"][idx] != idx:
            raise ValueError(f"invalid shared sample ID {idx}")
        item = {k: torch.from_numpy(self.rows[k][idx].copy()) for k in COLUMNS}
        if dataset.config.create_attention_mask:
            if self.mask is None:
                self.mask = torch.ones((1, SEQ, SEQ), dtype=torch.bool).triu_(1)
            item["attention_mask"] = self.mask
        return item
