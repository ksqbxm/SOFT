"""Launch and evidence contracts for a six-step Dense GPT prefix."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.e2e_eval import config as c
from experiments.e2e_eval import shared_samples as sh
from experiments.e2e_eval.faults.gen_sequences import burst_cases, burst_trace, resolve_event
from scripts import chain_run, gpt_burst, gpt_matrix, gpt_samples


@pytest.mark.parametrize("name,case", [(name, case) for name, model in c.DENSE_GPT.items()
                                        for case in burst_cases(model["world_size"])])
def test_gpt_launch(tmp_path, name, case):
    dims = c.DENSE_GPT[name]
    world = dims["world_size"]
    trace = burst_trace(world, name, case)
    event, = trace["events"]
    active = set(range(world))
    resolved = resolve_event(event, active, active, world, burst=True)
    assert len(resolved["failed_ranks"]) == int(case[1:])
    assert event == burst_trace(world, "14b", case)["events"][0]
    tp, pp = 8, world // 16
    table = dict(sequence_id=case, model=name, world_size=world, gbs=4*world, tp=tp, pp=pp,
                 padded_vocab_size=dims["padded_vocab_size"], sequence_sha256=c.BURST_V5_SHA256,
                 fault_stream_version=5, mtti_s=trace["mtti_s"], budget_gib=30.6,
                 calibration_digest=c.digest("library"), events=[resolved],
                 initial_layout=c.layout(c.gpt_shape(name, world, tp, pp), world, gbs=4*world))
    with pytest.raises(ValueError):
        c.chain_spec(tmp_path, dict(table, sequence_sha256="0"*64), tmp_path)
    suite = SimpleNamespace(root=tmp_path, job="1234", nodes=[f"n{i}" for i in range(world//8)], dry=True)
    chain_run.measure(suite, case, table, tmp_path/"library")
    spec = c.read_json(tmp_path / case / "config/spec.json")
    assert spec["contract"]["rank_mapping"][-1] == [1, pp-1, 7]
    assert (spec["model"]["tp"], spec["model"]["pp"]) == (tp, pp)
    assert sh.applies(spec) and str(sh.cache_for(spec)).replace(chr(92), "/") == dims["cache"]
    assert spec["faults"] == [dict(event_id=0, iteration=6, kill_ranks=event["target_ranks"], offset=event["offset"])]
    assert spec["train_iters"] == 15 and spec["checkpoint_interval"] == 0
    plan = c.read_json(tmp_path / case / "preview.json")
    argv = plan["training_argv"]
    assert "--mock-data" in argv and "--qk-layernorm" not in argv
    assert argv[argv.index("--kv-channels")+1] == "128"
    assert argv[argv.index("--padded-vocab-size")+1] == str(dims["padded_vocab_size"])
    assert argv[argv.index("--position-embedding-type")+1] == "learned_absolute"
    assert argv[argv.index("--normalization")+1] == "LayerNorm"
    assert argv[argv.index("--num-query-groups")+1] == str(dims["heads"])
    assert not {"--swiglu", "--rotary-base", "--group-query-attention"} & set(argv)
    assert spec["contract"]["architecture"] == c.GPT_ARCH
    with pytest.raises(ValueError, match="architecture"):
        c.validate_train_argv(spec, argv + ["--swiglu"])
    assert plan["environment"].get("NCCL_MAX_NCHANNELS") == ("16" if world == 256 else None)


@pytest.mark.parametrize("name", c.DENSE_GPT)
def test_smoke_and_reference(tmp_path, monkeypatch, name):
    monkeypatch.setattr(gpt_burst, "checked_probe", lambda _: True)
    gpt_burst.build_tables(name, tmp_path)
    table = c.read_json(tmp_path / "smoke.json")
    assert len(table["events"]) == 2 and "interval_s" not in table
    assert all(e["feasible"] and e["headroom_gib"] >= 1 for e in table["events"])
    path = chain_run.manifest(tmp_path, table, None)
    spec = c.read_json(path)
    c.validate_spec(spec)
    assert sh.applies(spec) and spec["faults"][0]["iteration"] == 6
    world = c.DENSE_GPT[name]["world_size"]
    manifest = c.generate(tmp_path / "reference", world, 1, "t0-" + name, models=(name,),
                          cases=("no_fault",), calibration_mode="build")
    spec = c.read_json(Path(c.read_json(manifest)["runs"][0]))
    assert spec["train_iters"] == 20 and not spec["faults"] and sh.applies(spec)
    assert spec["model"]["tp"] == 8 and spec["contract"]["rank_mapping"][-1] == [1, world//16-1, 7]
    with pytest.raises(ValueError):
        burst_trace(128 if world == 64 else 64, name, "S1")


def test_shared_rows(tmp_path):
    rows = gpt_samples.fill(tmp_path, range(sh.SEQ + 1), 32768, count=3)
    assert np.array_equal(rows["tokens"].ravel()[1:], rows["labels"].ravel()[:-1])
    assert np.all(rows["loss_mask"] == 1)
    assert np.array_equal(rows["position_ids"][2], np.arange(sh.SEQ))
    with pytest.raises(ValueError):
        gpt_samples.fill(tmp_path, range(sh.SEQ + 1), 2048, count=3)


@pytest.mark.parametrize("name", c.DENSE_GPT)
def test_matrix(tmp_path, name, monkeypatch):
    monkeypatch.setattr(gpt_matrix, "git", lambda *args: "1" * 40)
    jobs = gpt_matrix.matrix(name, "v5test", tmp_path)
    formal = gpt_matrix.selected(jobs, "formal")
    world = c.DENSE_GPT[name]["world_size"]
    for label, (directory, argv) in jobs.items():
        assert "_common_" in directory.name
        if label in ("cal", "sync", "smoke", "samples"):
            continue
        if label.startswith("ch_"):
            assert int(argv[argv.index("--initial-pp")+1]) == world // 8
        else:
            prefix = "--initial-" if label.startswith("rh_") else "--"
            assert argv[argv.index(prefix+"tp")+1] == "8"
            assert int(argv[argv.index(prefix+"pp")+1]) == world // 16
    assert len(formal) == 16 and len(set(d for d, _ in jobs.values())) == 22
    for case in burst_cases(c.DENSE_GPT[name]["world_size"]):
        for system in gpt_matrix.SYSTEMS:
            directory, argv = jobs[f"{system}_{case}"]
            assert case in argv and name in argv
            assert str(directory) in argv or system == "ch"
    with pytest.raises(ValueError):
        gpt_matrix.selected(jobs, "soft_S1,soft_S1")


@pytest.mark.parametrize("phase", ["t3", "main"])
def test_common_start_rejects_old_t0(tmp_path, phase, monkeypatch, capsys):
    receipt = tmp_path / "dp_sync.json"
    c.write_json(receipt, {"tp": 4, "pp": 8})
    monkeypatch.setattr(gpt_burst.sys, "argv", [
        "gpt_burst.py", phase, "--model", "g30b", "--dp-sync", str(receipt),
        "--output", str(tmp_path / phase), "--library", str(tmp_path / "lib"),
    ])
    with pytest.raises(SystemExit):
        gpt_burst.main()
    assert "t0 evidence does not match" in capsys.readouterr().err
    assert not (tmp_path / phase).exists()


@pytest.mark.parametrize("name", c.DENSE_GPT)
def test_cache_roundtrip(tmp_path, name):
    rows = gpt_samples.fill(tmp_path, range(sh.SEQ + 1), c.vocabulary(name), count=128)
    gpt_samples.metadata(tmp_path, rows, 128, {"tokenizer.json": "a" * 64}, "b" * 40, name)
    for file in ("manifest.json", "t0_diff.json"):
        c.write_json(tmp_path / file, {})
    (tmp_path / "SHA256SUMS").write_text("".join(f"{sh.sha(p)}  {p.name}\n" for p in sorted(tmp_path.iterdir())))
    assert sh.verify(tmp_path, count=128, model=name) == sh.sha(tmp_path / "cache.json")
    assert c.read_json(tmp_path / "cache.json")["lr_decay_iters"] == c.LR_DECAY_ITERS[c.DENSE_GPT[name]["world_size"]]

@pytest.mark.parametrize("name,total", [("g6b7", 6870802432), ("g13b", 13118515200),
                                        ("g30b", 30345082880)])
def test_schema_and_tp_ownership(name, total):
    import math

    from experiments.e2e_eval import chain_planner as cp
    from experiments.e2e_eval.planner_cpu.recovery_decision.model_shape import stage_param_count
    from experiments.e2e_eval.planner_cpu.recovery_decision.qmodel import DPSync

    args = cp.model_args(name, 600)
    args.dp_sync = dict(bandwidth_bytes_per_s=13e9)
    schema = cp.parameter_schema(args)
    h, layers = args.hidden_size, args.num_layers
    assert sum(math.prod(v.logical_shape) for v in schema.values()) == total
    assert schema[cp.ParameterSemanticId("embedding", None, "position_embeddings.weight")] == (
        cp.ParameterSpec(None, 1, (2048, h)))
    assert schema[cp.ParameterSemanticId("decoder", 0, "mlp.linear_fc1.weight")] == (
        cp.ParameterSpec(0, 1, (4*h, h)))
    shape = cp.engine._gpt_model_shape(args)
    dp = DPSync.from_args(args, shape)
    for tp in (1, 2, 4, 8):
        rank = sum(math.prod(s.logical_shape) // (tp if s.partition_dim is not None else 1)
                   for s in schema.values())
        assert stage_param_count(layers, first=True, last=True, model=shape, tp=tp) == tp*rank
        assert dp.payload(layers, tp, True, True) == 4*rank


@pytest.mark.parametrize("name", c.DENSE_GPT)
def test_distinct_policy_runs(tmp_path, monkeypatch, name):
    monkeypatch.setattr(gpt_matrix, "git", lambda *args: "1"*40)
    main = gpt_matrix.matrix(name, "trial", tmp_path, "best-each")
    stress = gpt_matrix.matrix(name, "trial", tmp_path, "soft-favorable")
    assert {p for p, _ in main.values()}.isdisjoint({p for p, _ in stress.values()})
    for plans, policy in ((main, "best-each"), (stress, "soft-favorable")):
        _, cmd = plans["nx_S1"]
        assert policy in str(plans["rh_S1"][0])
        assert cmd[cmd.index("--tp") + 1] == (
            "8" if plans is stress else "4" if name == "g30b" else "2")
