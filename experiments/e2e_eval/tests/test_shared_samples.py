"""CPU checks for the shared 14B export, witnesses and SOFT training adapter."""
import gc
import json
import stat
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.e2e_eval import shared_samples as shared
from experiments.e2e_eval.config import digest, read_json, write_json
from scripts import export_samples14 as export


def tokenizer(path):
    path.mkdir()
    write_json(path / "tokenizer.json", dict(model=dict(vocab={"a": 1}), added_tokens=[
        dict(content=k, id=v) for k, v in (("pad", 151643), ("eos", 151645), ("last", 151668))]))
    write_json(path / "tokenizer_config.json", dict(pad_token="pad", eos_token="eos"))


def test_tokenizer_fallback_and_byte_comparison(tmp_path, monkeypatch):
    a, b = tmp_path / "Qwen3-8B", tmp_path / "Qwen3-14B"
    tokenizer(a)
    monkeypatch.setattr(export, "TOKENIZER_SHA256", shared.sha(a / "tokenizer.json"))
    assert export.tokenizer_check(a)["all_identical"] is None
    tokenizer(b)
    assert export.tokenizer_check(a)["all_identical"] is True
    (b / "vocab.json").write_bytes(b"new")
    assert not export.tokenizer_check(a)["identical_by_file"]["vocab.json"]
    (a / "tokenizer.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        export.tokenizer_check(a)


def test_cache_training_and_verification(tmp_path, monkeypatch):
    import entrypoint
    import parse_logs
    import torch

    from scripts import sample14_dataset

    count = shared.GBS
    base = tmp_path / "stage"
    base.mkdir()
    out = base / "payload"
    prefix = tmp_path / "doc"
    for extension in (".bin", ".idx"):
        prefix.with_suffix(extension).write_bytes(b"synthetic")
    t = torch.arange(shared.SEQ + 1)

    class Source:
        indices = range(100)
        config = SimpleNamespace(tokenizer=SimpleNamespace(vocab_size=151669))

        def __getitem__(self, i):
            return dict(tokens=t[:-1] + i, labels=t[1:] + i, loss_mask=torch.ones(shared.SEQ),
                        position_ids=t[:-1])

        def _get_num_tokens_per_epoch(self):
            return 102400

        def _get_num_epochs(self, tokens):
            return 3

    def training_set(module, data, n, directory):
        assert n == count and data == str(prefix)
        return Source()

    monkeypatch.setattr(export, "DATA", str(prefix))
    monkeypatch.setattr(shared, "DATA", str(prefix))
    monkeypatch.setattr(export, "contract", lambda spec: dict(
        gbs=128, seed=1234, model_name="14b", split="98,1,1", tokenizer=shared.TOKENIZER,
        data_path=str(prefix)))
    monkeypatch.setattr(export, "BUILD", base)
    monkeypatch.setattr(export, "PENDING", out)
    monkeypatch.setattr(export, "COUNT", count)
    monkeypatch.setattr(export, "OLD", tmp_path / "old")
    monkeypatch.setattr(export, "tokenizer_check", lambda _: dict(
        files_sha256={"tokenizer.json": shared.TOKENIZER_SHA256}, vocab_size=151669))
    monkeypatch.setattr(sample14_dataset, "prepare", lambda: None)
    monkeypatch.setattr(sample14_dataset, "training_set", training_set)
    for key in export.cluster.CPU_ENV:
        monkeypatch.setenv(key, "")
    events = tmp_path / "old/measurements/events.jsonl"
    events.parent.mkdir(parents=True)
    samples = [[i, 2048, "0"*64] for i in range(count)]
    events.write_text(json.dumps(dict(event="commit", skipped=False, iteration=1, samples=samples))+"\n")
    compare = export.compare_events
    monkeypatch.setattr(export, "compare_events", lambda f, a, steps: compare(f, a, 1))
    export.export("fixture")
    assert all(not p.stat().st_mode & stat.S_IWUSR for p in out.iterdir())
    assert read_json(out / "t0_diff.json")["different"] == count
    checksum = shared.verify(out, count)
    with pytest.raises(ValueError, match="identity"):
        shared.SharedRows(out, "0"*64, count)
    cache = shared.SharedRows(out, checksum, count)
    assert all(not arr.flags.writeable for arr in cache.rows.values())

    class Train:
        index_split = SimpleNamespace(name="train")
        config = SimpleNamespace(create_attention_mask=False)

        def __getitem__(self, i):
            raise AssertionError("training fell back to the short dataset")

    entrypoint.tag_training_samples(Train, cache)
    batches = (torch.utils.data.default_collate([Train()[i]]) for i in range(count))
    samples = []
    for i, item in enumerate(entrypoint.consumed_batches(batches, samples)):
        assert torch.equal(item["tokens"][0], t[:-1] + i)
    expected = read_json(out / "cache.json")["batch_sha256"]
    assert expected == [digest(samples)]
    records = [dict(event="commit", attempt=0, iteration=1, rank=1, skipped=False, recovery=True,
                    duration_s=1, commit_interval_s=1, consumed_samples=count, samples=samples)]
    issues = []
    parse_logs.committed_batches(records, count, issues, expected)
    assert not issues
    samples[-1][-1] = "1"*64
    parse_logs.committed_batches(records, count, issues, expected)
    assert "shared cache content" in issues[0]
    del cache, Train
    gc.collect()
    out.chmod(0o755)
    for p in out.iterdir():
        p.chmod(0o644)
    (out/"manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        shared.verify(out, count)


def test_scope():
    args = dict(model_name="14b", method="soft", model=dict(tp=8, pp=4), gbs=128)
    assert shared.applies(dict(args, mode="t0-14b"))
    assert shared.applies(dict(args, mode="chain"))
    assert not shared.applies(dict(args, model_name="32b"))
    assert not shared.applies(dict(args, gbs=32))
