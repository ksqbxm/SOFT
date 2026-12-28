"""Publish an immutable Dense GPT token cache from the shared training corpus."""
import argparse
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.e2e_eval.config import DENSE_GPT, TOKENIZER, write_json
from experiments.e2e_eval.shared_samples import CACHE, COLUMNS, COUNT, SEQ, sha, verify
from scripts.export_samples14 import metadata


def fill(directory, stream, vocab, count=COUNT):
    import numpy as np

    tokens = np.asarray(stream, dtype="<i8")
    if len(tokens) < SEQ + 1 or tokens.min() < 0 or tokens.max() >= vocab:
        raise ValueError("short or out-of-range source")
    for key, dtype in COLUMNS.items():
        dst = np.lib.format.open_memmap(directory / (key + ".npy"), "w+", dtype=dtype, shape=(count, SEQ))
        if key in ("tokens", "labels"):
            for start in range(0, count, 128):
                rows = min(128, count - start)
                offset = start * SEQ + int(key == "labels")
                dst[start:start + rows] = tokens[np.arange(offset, offset + rows * SEQ) % len(tokens)].reshape(rows, SEQ)
        else:
            dst[:] = 1 if key == "loss_mask" else np.arange(SEQ)
        dst.flush()
    np.save(directory / "sample_ids.npy", np.arange(count, dtype="<i8"))
    return {k: np.load(directory / (k + ".npy"), mmap_mode="r") for k in COLUMNS}


def export(name, tokenizer, commit):
    import numpy as np
    from tokenizers import Tokenizer

    target = Path(DENSE_GPT[name]["cache"])
    if target.exists():
        raise FileExistsError(target)
    out = target.with_name(target.name + ".partial-" + str(os.getpid()))
    out.mkdir()
    original = verify(CACHE)
    source = Tokenizer.from_file(str(Path(TOKENIZER) / "tokenizer.json"))
    if sha(tokenizer) != "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6":
        raise ValueError("unexpected GPT-2 tokenizer digest")
    encoder = Tokenizer.from_file(str(tokenizer))
    encoder.no_padding()
    encoder.no_truncation()
    vocab = DENSE_GPT[name]["padded_vocab_size"]
    eos = encoder.token_to_id("<|endoftext|>")
    if eos != 50256 or encoder.get_vocab_size() != 50257 or vocab != 51200:
        raise ValueError("expected GPT-2 tokenizer with 50257 tokens and EOS 50256")
    # The first 20 x 128 rows are a fixed, pre-shuffled training-only sample.
    # Preserve row boundaries as document separators. Never reuse Qwen token IDs.
    stream = []
    for row in np.load(CACHE / "tokens.npy", mmap_mode="r")[:2560]:
        text = source.decode(row.tolist(), skip_special_tokens=True)
        stream.extend(encoder.encode(text, add_special_tokens=False).ids)
        stream.append(eos)
    arrays = fill(out, stream, vocab)
    inputs = {"tokenizer.json": sha(tokenizer), "source_cache": original}
    metadata(out, arrays, COUNT, inputs, commit, name)
    write_json(out / "manifest.json", dict(model=name, hub=DENSE_GPT[name]["hub"], tokenizer=str(tokenizer),
               source=str(CACHE), source_rows=2560, seed=1234, count=COUNT, seq=SEQ, sha256=inputs,
               stream_tokens=len(stream), repetitions=math.ceil((COUNT*SEQ+1)/len(stream)), commit=commit))
    write_json(out / "t0_diff.json", dict(comparable=False, reason="different vocabulary"))
    (out / "SHA256SUMS").write_text("".join(f"{sha(p)}  {p.name}\n" for p in sorted(out.iterdir())))
    checksum = verify(out, model=name)
    for p in out.iterdir():
        p.chmod(0o444)
    out.chmod(0o555)
    if target.exists():
        raise FileExistsError(target)
    out.rename(target)
    print("Verified", target, checksum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=DENSE_GPT)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("commit")
    args = parser.parse_args()
    export(args.model, args.tokenizer, args.commit)
