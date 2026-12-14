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

    count = 20 * shared.GBS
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
    monkeypatch.setattr(export, "COUNT", count)
    monkeypatch.setattr(export, "RUNS", tmp_path)
    monkeypatch.setattr(export, "tokenizer_check", lambda _: dict(
        files_sha256={"tokenizer.json": shared.TOKENIZER_SHA256}, vocab_size=151669))
    monkeypatch.setattr(sample14_dataset, "prepare", lambda: None)
    monkeypatch.setattr(sample14_dataset, "training_set", training_set)
    for key in export.cluster.CPU_ENV:
        monkeypatch.setenv(key, "")
    old = historical_run(tmp_path, "")
    old.write_bytes(b"")
    retry = historical_run(tmp_path, "_r2")
    export.export("fixture", base, out)
    assert read_json(out / "t0_diff.json")["origin"] == str(retry)
    assert read_json(out / "manifest.json")["t0_comparison"]["events_sha256"] == shared.sha(retry)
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
    wrapped = Train()[count + 7]
    assert wrapped["_e2e_sample_id"] == 7 and torch.equal(wrapped["tokens"], t[:-1] + 7)
    with pytest.raises(ValueError, match="logical sample"):
        Train()[-1]
    batches = (torch.utils.data.default_collate([Train()[i]]) for i in range(shared.GBS))
    samples = []
    for i, item in enumerate(entrypoint.consumed_batches(batches, samples)):
        assert torch.equal(item["tokens"][0], t[:-1] + i)
    expected = read_json(out / "cache.json")["batch_sha256"]
    assert len(expected) == 20 and expected[0] == digest(samples)
    records = [dict(event="commit", attempt=0, iteration=1, rank=1, skipped=False, recovery=True,
                    duration_s=1, commit_interval_s=1, consumed_samples=shared.GBS, samples=samples)]
    issues = []
    parse_logs.committed_batches(records, shared.GBS, issues, expected)
    assert not issues
    samples[-1][-1] = "1"*64
    parse_logs.committed_batches(records, shared.GBS, issues, expected)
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
    assert shared.applies(dict(args, mode="t0-14b", model=dict(tp=4, pp=8), gbs=1024))
    assert shared.applies(dict(args, mode="chain", model=dict(tp=4, pp=2), gbs=256))


def test_cyclic_blocks_and_per_replica_order():
    import parse_logs

    # The 188th commit wraps midway through the second replica.
    batch = [[i % 192000, 2048, "a" * 64] for i in range(187 * 1024, 188 * 1024)]
    hashes = [""] * 1500
    for j in range(0, 1024, 128):
        hashes[batch[j][0] // 128] = digest(batch[j:j+128])
    assert batch[511][0] == 191999 and batch[512][0] == 0
    assert shared.verify_batch(batch, 188, 1024, hashes) == digest(batch)
    assert shared.verify_batch(batch, 188 + 375, 1024, hashes) == digest(batch)
    with pytest.raises(ValueError, match="IDs or order"):
        shared.verify_batch(sorted(batch), 188, 1024, hashes)
    layout = dict(replicas=[dict(replica_id=r, num_microbatches=m, stages=[dict(ranks=[1-r])])
                            for r, m in enumerate((430, 594))])
    events = [dict(event="commit", attempt=0, iteration=188, skipped=False, recovery=False,
                   duration_s=1, commit_interval_s=1, consumed_samples=188*1024, samples=rows,
                   rank=r, rank_location=[1-r, 0, 0], padded_vocab_size=152576)
              for r, rows in enumerate((batch[430:], batch[:430]))]
    issues = []
    parse_logs.committed_batches(events, 1024, issues, hashes, layout)
    assert not issues
    batch[800][2] = "b" * 64
    parse_logs.committed_batches(events, 1024, issues, hashes, layout)
    assert "shared cache content" in issues[-1]
    events[0]["padded_vocab_size"] = 152064
    with pytest.raises(ValueError, match="vocabulary"):
        shared.committed_rows(events, layout)
    events[0].update(padded_vocab_size=152576, rank_location=[0, 0, 0])
    with pytest.raises(ValueError, match="rank mapping"):
        shared.committed_rows(events, layout)


def historical_run(root, suffix, status="ok"):
    folder = root / (export.T0 + suffix) / "t0-14b/soft-14b-no_fault-r0/measurements"
    folder.mkdir(parents=True)
    write_json(folder / "t0.json", dict(status=status, model="14b", steps=20, gbs=128, samples=2560))
    events = folder / "events.jsonl"
    with events.open("w", encoding="utf-8") as stream:
        for i in range(20):
            samples = [[j, 2048, "0"*64] for j in range(i*128, (i+1)*128)]
            stream.write(json.dumps(dict(event="commit", skipped=False, iteration=i+1, samples=samples))+"\n")
    return events


def test_select_t0_skips_failed_empty_and_incomplete(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "RUNS", tmp_path)
    assert export.select_t0() == (None, {})
    first = historical_run(tmp_path, "")
    retry = historical_run(tmp_path, "_r2")
    failed = historical_run(tmp_path, "_r11", "failed")
    historical_run(tmp_path, "_r12").write_bytes(b"")
    partial = historical_run(tmp_path, "_r13")
    partial.write_text(partial.read_text().splitlines()[0])
    assert export.select_t0()[0] == retry
    assert export.select_t0(first)[0] == first
    with pytest.raises(ValueError, match="receipt"):
        export.select_t0(failed)
    with pytest.raises(ValueError, match="expected 2560"):
        export.select_t0(partial)
    retry10 = historical_run(tmp_path, "_r10")
    assert export.select_t0()[0] == retry10


def test_retry_keeps_prior_builds_and_skips_stale_staging(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "CACHE", tmp_path / "cache")
    for name in ("cache_build", "cache_build_r2", "cache.partial_r2"):
        (tmp_path / name).mkdir()
    assert export.next_revision() == 3
    (tmp_path / "cache_build_r3_preview").mkdir()
    (tmp_path / "cache.partial_r4").mkdir()
    (tmp_path / "cache_build_r5.tar.gz.sha256").touch()
    (tmp_path / "cache_build_r6").mkdir()
    assert export.next_revision() == 7
    assert export.build_paths(7) == (tmp_path / "cache_build_r7", tmp_path / "cache.partial_r7")
    assert (tmp_path / "cache.partial_r2").is_dir()


def test_controller_pins_retry_and_t0_before_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "RUNS", tmp_path)
    monkeypatch.setattr(export, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(export, "source_identity", lambda: dict(commit="fixture", dirty=False))
    monkeypatch.setenv("SLURM_JOB_ID", "1234")
    monkeypatch.setattr("sys.argv", ["export_samples14.py", "--eval-iters", "0", "--eval-interval", "100000"])
    monkeypatch.setitem(export.cluster.NODE_COUNTS, "samples14", 1)
    monkeypatch.setitem(export.cluster.CHAIN_PARTS, "samples14", 1)
    (tmp_path / "cache_build_r3").mkdir()
    selected = historical_run(tmp_path, "_r2")
    collection = export.cluster.Collection

    def preview_only(args):
        if not args.dry_run:
            raise RuntimeError("end of preview")
        return collection(args)

    monkeypatch.setattr(export.cluster, "Collection", preview_only)
    with pytest.raises(RuntimeError, match="end of preview"):
        export.main()
    steps = read_json(tmp_path / "cache_build_r4_preview/collection.json")["steps"]
    argv = steps[-1]["argv"]
    assert argv[argv.index("--t0-events")+1] == str(selected)
    assert "SOFT_SAMPLE_BUILD_REVISION=4" in argv and "--gres=none" in argv
    assert all(argv.count(k) == 1 for k in ("--eval-iters", "--eval-interval"))
