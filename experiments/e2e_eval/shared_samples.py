"""Read the common SOFT, ckpt, ResiHP and Chameleon 14B rows by global sample ID."""
import hashlib
from pathlib import Path

if __package__:
    from .config import (
        CONTROL_PATH,
        DATA,
        DENSE_GPT,
        TOKENIZER,
        cyclic_samples,
        digest,
        read_json,
        vocabulary,
    )
    from .faults.gen_sequences import burst_cases
else:
    from config import (
        CONTROL_PATH,
        DATA,
        DENSE_GPT,
        TOKENIZER,
        cyclic_samples,
        digest,
        read_json,
        vocabulary,
    )
    from faults.gen_sequences import burst_cases

RUNS = Path("/public/home/qianyj1/harry/lxh/e2e_runs")
CACHE = RUNS / "soft_samples_14b_s1234_n192000_v1"
COUNT, SEQ, GBS, VOCAB = 192000, 2048, 128, 152576
COLUMNS = {"tokens": "<i8", "labels": "<i8", "loss_mask": "<f4", "position_ids": "<i8"}
TOKENIZER_SHA256 = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"


def cache_for(spec):
    if spec["model_name"] in DENSE_GPT:
        return Path(DENSE_GPT[spec["model_name"]]["cache"])
    return CACHE


def applies(spec):
    """Model controls use the same immutable Qwen3 token rows as 14B."""
    if spec["method"] != "soft":
        return False
    if spec["model_name"] in DENSE_GPT and spec.get("case_id") == "smoke":
        return (spec["mode"], spec["world_size"], spec["gbs"]) == ("chain", 16, 256)
    if spec.get("supplement_case"):
        return (spec["model_name"] in ("8b", "14b", "32b") and spec["world_size"] in (56, 64, 128)
                and spec["mode"] in ("t0-" + spec["model_name"], "chain") and cyclic_samples(spec))
    if spec["model_name"] != "14b":
        world, mode = spec.get("world_size"), spec.get("mode")
        return (spec["model_name"] in ("8b", "32b", *DENSE_GPT) and world in (64, 128, 256)
                and spec["gbs"] == 4 * world
                and (mode == "t0-" + spec["model_name"] or
                     (mode == "chain" and (spec.get("case_id") == CONTROL_PATH[world]
                                           or spec.get("case_id") in burst_cases(world)))))
    mode = spec.get("mode")
    if spec["gbs"] == GBS:
        return mode == "chain" or (spec["model"]["tp"], spec["model"]["pp"]) == (8, 4)
    return cyclic_samples(spec)


def verify_batch(batch, step, gbs, hashes):
    """Compare one logical step (one-based) to the immutable 128-row cache blocks."""
    if step < 1 or gbs <= 0 or gbs % GBS or len(batch) != gbs:
        raise ValueError(f"invalid shared batch at step {step}")
    start = (step - 1) * gbs
    for offset in range(0, gbs, GBS):
        first = (start + offset) % COUNT
        rows = batch[offset:offset + GBS]
        if [row[0] for row in rows] != list(range(first, first + GBS)):
            raise ValueError(f"shared sample IDs or order differ at step {step}, offset {offset}")
        block = first // GBS
        if block >= len(hashes) or digest(rows) != hashes[block]:
            raise ValueError(f"shared cache content differs at step {step}, block {block}")
    return digest(batch)


def committed_rows(group, layout, vocab=VOCAB):
    """Check actual rank placement and concatenate witnesses by logical replica offset."""
    rows = {r["rank"]: r for r in group}
    samples = []
    expected = set()
    for replica in layout["replicas"]:
        for stage, segment in enumerate(replica["stages"]):
            for tp, rank in enumerate(segment["ranks"]):
                row = rows.get(rank)
                location = [replica["replica_id"], stage, tp]
                if not row or row.get("rank_location") != location or row.get("padded_vocab_size") != vocab:
                    raise ValueError(f"invalid rank mapping or vocabulary on rank {rank}")
                expected.add(rank)
                count = replica["num_microbatches"] if stage == tp == 0 else 0
                if len(row["samples"]) != count:
                    raise ValueError(f"wrong sample count on rank {rank}")
                samples.extend(row["samples"])
    if expected != rows.keys() or len(rows) != len(group):
        raise ValueError("unexpected input ranks")
    return samples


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


def verify(root, count=COUNT, model="14b"):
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
    if model in DENSE_GPT:
        match = (contract["tokenizer"] == "NullTokenizer" and contract["data_path"] == DENSE_GPT[model]["cache"]
                 and len(cache["evidence_identity"]["input_sha256"]["tokenizer.json"]) == 64)
    else:
        model = "14b"
        match = (contract["tokenizer"] == TOKENIZER and contract["data_path"] == DATA and
                 cache["evidence_identity"]["input_sha256"]["tokenizer.json"] == TOKENIZER_SHA256)
    if (cache["count"] != count or len(cache["batch_sha256"]) != count // GBS or cache["seq"] != SEQ or contract["seed"] != 1234
            or contract["gbs"] != GBS or contract["model_name"] != model
            or contract["padded_vocab_size"] != vocabulary(model) or contract["split"] != "98,1,1"
            or not match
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

    def physical_id(self, idx):
        if idx is None or idx < 0:
            raise ValueError(f"invalid logical sample ID {idx}")
        return idx % len(self.rows["sample_ids"])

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
