"""Launch and evidence contracts for a six-step Mistral prefix."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.e2e_eval import config as c
from experiments.e2e_eval import shared_samples as sh
from experiments.e2e_eval.faults.gen_sequences import burst_cases, burst_trace, resolve_event
from scripts import chain_run, mistral_burst, mistral_matrix, mistral_samples


@pytest.mark.parametrize("name,case", [(name, case) for name, model in c.MISTRAL.items()
                                        for case in burst_cases(model["world_size"])])
def test_mistral_launch(tmp_path, name, case):
    dims = c.MISTRAL[name]
    world = dims["world_size"]
    trace = burst_trace(world, name, case)
    event, = trace["events"]
    active = set(range(world))
    resolved = resolve_event(event, active, active, world, burst=True)
    assert len(resolved["failed_ranks"]) == int(case[1:])
    assert event == burst_trace(world, "14b", case)["events"][0]
    table = dict(sequence_id=case, model=name, world_size=world, gbs=4*world, tp=4, pp=8,
                 padded_vocab_size=dims["padded_vocab_size"], sequence_sha256=c.BURST_V4_SHA256,
                 fault_stream_version=4, mtti_s=trace["mtti_s"], budget_gib=30.6,
                 calibration_digest=c.digest("library"), events=[resolved],
                 initial_layout=c.layout(c.chain_model(name, world), world, gbs=4*world))
    with pytest.raises(ValueError):
        c.chain_spec(tmp_path, dict(table, sequence_sha256="0"*64), tmp_path)
    suite = SimpleNamespace(root=tmp_path, job="1234", nodes=[f"n{i}" for i in range(world//8)], dry=True)
    chain_run.measure(suite, case, table, tmp_path/"library")
    spec = c.read_json(tmp_path / case / "config/spec.json")
    assert sh.applies(spec) and str(sh.cache_for(spec)).replace(chr(92), "/") == dims["cache"]
    assert spec["faults"] == [dict(event_id=0, iteration=6, kill_ranks=event["target_ranks"], offset=event["offset"])]
    assert spec["train_iters"] == 15 and spec["checkpoint_interval"] == 0
    plan = c.read_json(tmp_path / case / "preview.json")
    argv = plan["training_argv"]
    assert "--mock-data" in argv and "--qk-layernorm" not in argv
    assert argv[argv.index("--kv-channels")+1] == "128"
    assert argv[argv.index("--padded-vocab-size")+1] == str(dims["padded_vocab_size"])
    assert argv[argv.index("--rotary-base")+1] == str(dims["rope_theta"])
    assert plan["environment"].get("NCCL_MAX_NCHANNELS") == ("16" if world == 256 else None)


@pytest.mark.parametrize("name", c.MISTRAL)
def test_smoke_and_reference(tmp_path, monkeypatch, name):
    monkeypatch.setattr(mistral_burst, "checked_probe", lambda _: True)
    mistral_burst.build_tables(name, tmp_path)
    table = c.read_json(tmp_path / "smoke.json")
    assert len(table["events"]) == 2 and "interval_s" not in table
    assert all(e["feasible"] and e["headroom_gib"] >= 1 for e in table["events"])
    path = chain_run.manifest(tmp_path, table, None)
    spec = c.read_json(path)
    c.validate_spec(spec)
    assert sh.applies(spec) and spec["faults"][0]["iteration"] == 6
    world = c.MISTRAL[name]["world_size"]
    manifest = c.generate(tmp_path / "reference", world, 1, "t0-" + name, models=(name,),
                          cases=("no_fault",), calibration_mode="build", topology=(8, 4))
    spec = c.read_json(Path(c.read_json(manifest)["runs"][0]))
    assert spec["train_iters"] == 20 and not spec["faults"] and sh.applies(spec)
    assert spec["model"]["tp"] == 8 and spec["contract"]["rank_mapping"][-1] == [world//32-1, 3, 7]
    with pytest.raises(ValueError):
        burst_trace(128 if world == 64 else 64, name, "S1")


def test_shared_rows(tmp_path):
    rows = mistral_samples.fill(tmp_path, range(sh.SEQ + 1), 32768, count=3)
    assert np.array_equal(rows["tokens"].ravel()[1:], rows["labels"].ravel()[:-1])
    assert np.all(rows["loss_mask"] == 1)
    assert np.array_equal(rows["position_ids"][2], np.arange(sh.SEQ))
    with pytest.raises(ValueError):
        mistral_samples.fill(tmp_path, range(sh.SEQ + 1), 2048, count=3)


@pytest.mark.parametrize("name", c.MISTRAL)
def test_matrix(tmp_path, name, monkeypatch):
    monkeypatch.setattr(mistral_matrix, "git", lambda *args: "1" * 40)
    jobs = mistral_matrix.matrix(name, "v4test", tmp_path)
    formal = mistral_matrix.selected(jobs, "formal")
    assert len(formal) == 16 and len(set(d for d, _ in jobs.values())) == 22
    for case in burst_cases(c.MISTRAL[name]["world_size"]):
        for system in mistral_matrix.SYSTEMS:
            directory, argv = jobs[f"{system}_{case}"]
            assert case in argv and name in argv
            assert str(directory) in argv or system == "ch"
    with pytest.raises(ValueError):
        mistral_matrix.selected(jobs, "soft_S1,soft_S1")


@pytest.mark.parametrize("name", c.MISTRAL)
def test_cache_roundtrip(tmp_path, name):
    rows = mistral_samples.fill(tmp_path, range(sh.SEQ + 1), c.vocabulary(name), count=128)
    mistral_samples.metadata(tmp_path, rows, 128, {"tokenizer.json": "a" * 64}, "b" * 40, name)
    for file in ("manifest.json", "t0_diff.json"):
        c.write_json(tmp_path / file, {})
    (tmp_path / "SHA256SUMS").write_text("".join(f"{sh.sha(p)}  {p.name}\n" for p in sorted(tmp_path.iterdir())))
    assert sh.verify(tmp_path, count=128, model=name) == sh.sha(tmp_path / "cache.json")
    assert c.read_json(tmp_path / "cache.json")["lr_decay_iters"] == c.LR_DECAY_ITERS[c.MISTRAL[name]["world_size"]]
