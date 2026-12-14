"""Export one deterministic Megatron train horizon for all four 14B systems."""
import argparse
import filecmp
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.e2e_eval.config import (DATA, IMAGE, MODELS, TOKENIZER,
                                         contract, digest, read_json,
                                         source_identity, write_json)
from experiments.e2e_eval.shared_samples import (CACHE, COLUMNS, COUNT, GBS,
                                                 RUNS, SEQ, TOKENIZER_SHA256,
                                                 VOCAB, sha, verify, witness)
from scripts import batch4_cluster as cluster

BUILD = CACHE.with_name(CACHE.name + "_build_r2")
PENDING = CACHE.with_name(CACHE.name + ".partial_r2")
OLD = RUNS / "soft_chain_20261214_t0_14b/t0-14b"
TOKEN_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json")


def tokenizer_check(actual):
    """Compare the training tokenizer with its sibling and pin the token mapping."""
    other = actual.with_name("Qwen3-14B")

    def hashes(root):
        return {n: sha(root / n) for n in TOKEN_FILES if (root / n).is_file()}

    reference = hashes(other) if other.is_dir() else None
    files = hashes(actual)
    if files.get("tokenizer.json") != TOKENIZER_SHA256:
        raise ValueError("SOFT tokenizer.json differs from Qwen/Qwen3-14B")
    config = read_json(actual / "tokenizer_config.json")
    tokens = read_json(actual / "tokenizer.json")
    added = {t["content"]: t["id"] for t in tokens["added_tokens"]}
    size = max(max(tokens["model"]["vocab"].values()), max(added.values())) + 1
    if (size != 151669 or (size + 1023) // 1024 * 1024 != VOCAB or
            added[config["pad_token"]] != 151643 or added[config["eos_token"]] != 151645):
        raise ValueError("unexpected tokenizer vocabulary, pad or EOD")
    match = None
    if reference is not None:
        match = {n: n in files and n in reference and filecmp.cmp(actual/n, other/n, shallow=False)
                 for n in sorted(files.keys() | reference.keys())}
    print("Qwen3-14B tokenizer comparison", match if match is not None else "directory absent", flush=True)
    return dict(path=str(actual), files_sha256=files, qwen14_path=str(other), qwen14_files_sha256=reference,
                identical_by_file=match, all_identical=all(match.values()) if match else None,
                tokenizer_sha256=TOKENIZER_SHA256, vocab_size=size, padded_vocab_size=VOCAB,
                note="Qwen3 系列共用 tokenizer，模型词表填充到 152576")


def write_arrays(out, dataset, count):
    """Stream native GPTDataset rows into typed, memory-mappable NPY files."""
    import numpy as np

    arrays = {k: np.lib.format.open_memmap(out / (k + ".npy"), mode="w+", dtype=dtype, shape=(count, SEQ))
              for k, dtype in COLUMNS.items()}
    np.save(out / "sample_ids.npy", np.arange(count, dtype="<i8"), allow_pickle=False)
    for i in range(count):
        item = dataset[i]
        for k in COLUMNS:
            value = item[k].numpy()
            if value.shape != (SEQ,) or value.dtype != arrays[k].dtype:
                raise ValueError(f"bad {k} sample {i}")
            arrays[k][i] = value
        if (i + 1) % 10000 == 0:
            print("rows", i + 1, flush=True)
    for array in arrays.values():
        array.flush()
    return arrays


def validate_rows(arrays, count):
    """Check the entire export in bounded blocks, including the unmasked next-token shift."""
    import numpy as np

    total = 0
    for start in range(0, count, 1024):
        t, y, m, p = (arrays[k][start:start + 1024] for k in COLUMNS)
        if (min(t.min(), y.min()) < 0 or max(t.max(), y.max()) >= 151669 or
                not np.array_equal(t[:, 1:], y[:, :-1]) or not ((m == 0) | (m == 1)).all() or
                not (p == np.arange(SEQ)).all()):
            raise ValueError(f"invalid sample block starting at {start}")
        total += int(m.sum(dtype=np.int64))
    return total


def compare_events(events, arrays, steps):
    """Compare every committed sample, independent of the physical replica assignment."""
    seen, changes = set(), []
    with events.open(encoding="utf-8") as stream:
        for line in stream:
            e = json.loads(line)
            if e["event"] != "commit" or e["skipped"]:
                continue
            for row in e["samples"]:
                idx = row[0]
                if idx in seen or not 0 <= idx < steps * GBS or idx // GBS + 1 != e["iteration"]:
                    raise ValueError(f"invalid committed ID {idx}")
                seen.add(idx)
                current = witness(arrays, idx)
                if row != current:
                    changes.append(dict(id=idx, step=e["iteration"], old=row[1:], shared=current[1:]))
    if len(seen) != steps * GBS:
        raise ValueError(f"expected {steps * GBS} input witnesses, got {len(seen)}")
    return dict(checked=len(seen), equal=len(seen)-len(changes), different=len(changes),
                events_sha256=sha(events), changes=sorted(changes, key=lambda x: x["id"]))


def metadata(out, arrays, count, inputs, commit):
    """Publish the five arrays under the existing shared component contract."""
    dims = dict(MODELS["14b"], tp=8, pp=4)
    ref = contract(dict(model=dims, model_name="14b", world_size=256, gbs=GBS, seed=1234,
                        mode="t0-14b", faults=[], recompute=True))
    ref.update(dataset_iters=count // GBS, lr_decay_iters=18, padded_vocab_size=VOCAB)
    files = {k: sha(out / (k+".npy")) for k in (*COLUMNS, "sample_ids")}
    batches = [digest([witness(arrays, i) for i in range(start, start + GBS)])
               for start in range(0, count, GBS)]
    anchors = {str(i): witness(arrays, i)[2] for i in range(8)}
    dtypes = ("main_params_dtype", "main_grads_dtype", "exp_avg_dtype", "exp_avg_sq_dtype")
    model = dict(num_layers=dims["layers"], hidden_size=dims["hidden"], ffn_hidden_size=dims["ffn"],
                 num_attention_heads=dims["heads"], num_query_groups=8, kv_channels=128, padded_vocab_size=VOCAB,
                 layernorm_epsilon=1e-5, attention_dropout=.1, hidden_dropout=.1, global_batch_size=GBS,
                 seed=1234, recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1,
                 eod_mask_loss=False, reset_position_ids=False, reset_attention_mask=False,
                 init_method_std=.02, fp16=False, bf16=True, accumulate_allreduce_grads_in_fp32=True,
                 **dict.fromkeys(dtypes, "torch.float32"))
    optimizer = dict(adam_beta1=.9, adam_beta2=.999, adam_eps=1e-8, weight_decay=.01, lr=1e-5,
                     min_lr=1e-6, lr_decay_style="cosine", lr_warmup_iters=0, clip_grad=1.)
    write_json(out / "effective.json", dict(
        **optimizer, lr_decay_iters=18, init_method_std=.02, reset_position_ids=False, reset_attention_mask=False,
        eod_mask_loss=False, calculate_per_token_loss=False, decoupled_weight_decay=True, scaled_init=True,
        apply_wd_to_qk_layernorm=False, sample_arrays_sha256=files, **dict.fromkeys(dtypes, "fp32")))
    write_json(out / "samples.json", dict(schema_version=1, seq_length=SEQ, seed=1234, split="98,1,1",
        generator_version=commit, eod_mask_loss=False, input_sha256=inputs,
        arrays={k: dict(file=k+".npy", sha256=v) for k, v in files.items()}))
    evidence = dict(input_sha256=inputs, effective_model={k: str(v) for k, v in model.items()}, sample_anchors=anchors)
    write_json(out / "cache.json", dict(schema_version=1, source_commit=commit, reference_contract=ref,
        count=count, seq=SEQ, batch_sha256=batches, per_token=False, loss_scale=None, lr_decay_iters=18, files=files,
        optimizer=dict(**optimizer, optimizer="adam", use_distributed_optimizer=False),
        evidence_identity=evidence, generator_argv=sys.argv,
        metadata_sha256={k: sha(out/k) for k in ("effective.json", "samples.json")}))


def export(commit):
    """Use one 192000-row request. The older t0 horizon is comparison-only."""
    import numpy as np

    from scripts.sample14_dataset import prepare, training_set

    if any(os.environ.get(k) != "" for k in cluster.CPU_ENV):
        raise RuntimeError("export requires an isolated CPU step")
    info = tokenizer_check(Path(TOKENIZER))
    paths = [Path(DATA + ext) for ext in (".bin", ".idx")]
    inputs = {**info["files_sha256"], **{p.name: sha(p) for p in paths}}
    index = BUILD / "indices"
    index.mkdir()
    module = prepare()
    ds = training_set(module, DATA, COUNT, index)
    if ds.config.tokenizer.vocab_size != info["vocab_size"]:
        raise ValueError("unexpected vocabulary")
    out = PENDING
    out.mkdir()
    arrays = write_arrays(out, ds, COUNT)
    arrays.clear()
    arrays = {k: np.load(out / (k+".npy"), mmap_mode="r", allow_pickle=False) for k in COLUMNS}
    total = validate_rows(arrays, COUNT)
    ids = np.load(out / "sample_ids.npy", mmap_mode="r", allow_pickle=False)
    if not np.array_equal(ids, np.arange(COUNT)):
        raise ValueError("shared sample IDs are not contiguous")
    metadata(out, arrays, COUNT, inputs, commit)
    # Check actual t0 consumption on the controller's shared filesystem.
    events = list(OLD.glob("**/measurements/events.jsonl"))
    if len(events) > 1:
        raise ValueError("ambiguous historical t0 evidence")
    if events:
        diff = compare_events(events[0], arrays, 20)
        diff.update(status="compared", origin=str(events[0]))
    else:
        # No historic run on this mount. Report only native-horizon differences.
        short = training_set(module, DATA, 20 * GBS, BUILD / "short_indices")
        changes = []
        for i in range(20 * GBS):
            item = short[i]
            old = witness({k: item[k].numpy()[None, :] for k in COLUMNS}, 0)[1:]
            current = witness(arrays, i)[1:]
            if old != current:
                changes.append(dict(id=i, step=i//GBS+1, old=old, shared=current))
        diff = dict(status="reconstructed_no_historical_events", checked=20*GBS, different=len(changes),
                    equal=20*GBS-len(changes), changes=changes)
    diff["different_per_step"] = [sum(r["step"] == i for r in diff["changes"]) for i in range(1, 21)]
    write_json(out / "t0_diff.json", diff)
    print("Previous t0", {k:v for k,v in diff.items() if k!="changes"}, flush=True)
    tokens = int(ds._get_num_tokens_per_epoch())
    manifest = dict(schema_version=1, generator_commit=commit, image=IMAGE, model="Qwen3-14B",
        cache_sha256=sha(out/"cache.json"), tokenizer=info, data_prefix=DATA, input_sha256=inputs,
        split="98,1,1", seed=1234, seq_length=SEQ, padded_vocab_size=VOCAB, sample_count=COUNT,
        global_batch_size=GBS, steps=COUNT//GBS, token_count=COUNT*SEQ, unmasked_labels=total,
        train_sequences=len(ds.indices), train_tokens_per_epoch=tokens, full_samples_per_epoch=(tokens-1)//SEQ,
        equivalent_epochs=COUNT*SEQ/tokens, megatron_epochs=int(ds._get_num_epochs(tokens)),
        note="数据集约 2,552 条/轮，192,000 条约循环 75 轮。索引按 Megatron 规则向上取整，单次构建完整训练集。",
        index_sha256={p.name:sha(p) for p in sorted(index.glob("*train-*.npy"))},
        t0_comparison={k:v for k,v in diff.items() if k!="changes"})
    write_json(out/"manifest.json", manifest, fsync=True)
    with (out / "SHA256SUMS").open("x", encoding="ascii") as stream:
        hashes = read_json(out / "cache.json")["files"]
        for p in sorted(out.iterdir()):
            if p.name != "SHA256SUMS":
                checksum = hashes[p.stem] if p.suffix == ".npy" else sha(p)
                stream.write(f"{checksum}  {p.name}\n")
    for p in out.iterdir():
        p.chmod(0o444)
    out.chmod(0o555)


def main():
    """Render first, then run one CPU-only export and publish only after verification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", metavar="COMMIT")
    parser.add_argument("--eval-iters", choices=["0"], required=True)
    parser.add_argument("--eval-interval", choices=["100000"], required=True)
    args = parser.parse_args()
    if args.worker:
        export(args.worker)
        return
    source = source_identity()
    if source["dirty"] or os.path.lexists(CACHE) or os.path.lexists(PENDING):
        raise SystemExit("Require a clean worktree and unused shared cache path")
    job = os.getenv("SLURM_JOB_ID") or input("Existing allocation ID: ").strip()
    if not job.isdecimal():
        raise SystemExit("Invalid allocation ID")
    cluster.NODE_COUNTS["samples14"] = cluster.CHAIN_PARTS["samples14"] = 1
    for dry in (True, False):
        root = BUILD.with_name(BUILD.name + "_preview") if dry else BUILD
        suite = cluster.Collection(SimpleNamespace(output=root, dry_run=dry, jobid=job,
                                                   nodelist=None, only=("samples14",)))
        cluster.dataset_preflight(suite, ("samples14",))
        if not dry:
            print((root / "preflight/import-samples14.log").read_text(encoding="utf-8", errors="replace")[-1800:],
                  flush=True)
        suite.step(1, root / "export.log", "scripts/export_samples14.py", "--worker", source["commit"],
                   "--eval-iters", "0", "--eval-interval", "100000", env=cluster.CPU_ENV, timeout=3600)
        write_json(root / "collection.json", dict(dry_run=dry, steps=suite.plan))
        if dry:
            print("CPU preview", root, flush=True)
    checksum = verify(PENDING)
    if os.path.lexists(CACHE):
        raise FileExistsError(CACHE)
    PENDING.rename(CACHE)
    manifest = read_json(CACHE / "manifest.json")
    print("Tokenizer comparison", manifest["tokenizer"]["identical_by_file"], "actual", manifest["tokenizer"]["path"])
    print("Epochs", manifest["megatron_epochs"], "t0", manifest["t0_comparison"])
    print("CACHE_DIR", CACHE)
    print("CACHE_JSON_SHA256", checksum)
    print("SHA256SUMS_SHA256", sha(CACHE/"SHA256SUMS"))
    write_json(BUILD / "ckpt_handoff.json", dict(cache_dir=str(CACHE), cache_sha256=checksum,
                                                  generator=source["commit"], sample_count=COUNT))


if __name__ == "__main__":
    main()
