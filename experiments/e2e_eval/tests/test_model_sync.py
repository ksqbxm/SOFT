"""DP2 calibration probes for the A-11 comparison models."""

from types import SimpleNamespace

import pytest

from experiments.e2e_eval import chain_planner as cp
from experiments.e2e_eval.config import (CHAIN_MODELS, digest, read_json,
                                         write_json)
from experiments.e2e_eval.dp_exposure import calibrate_dp
from experiments.e2e_eval.tests.test_chain_planner import _library
from scripts import batch4_cluster as cluster
from scripts import chain_run
from scripts import sync14_probe as probe
from scripts import t3_fast


@pytest.mark.parametrize("model,nodes", [("8b", 4), ("27b", 8), ("32b", 8)])
def test_model_probe_commands(tmp_path, model, nodes):
    suite = cluster.Collection(SimpleNamespace(
        dry_run=True, output=tmp_path / "preview", only=(f"sync{model}",),
        preview_nodes=[f"node{i}" for i in range(nodes)], calibration_root=tmp_path / "e1"))
    cluster.run_part(suite, f"sync{model}")
    check, *runs, fit = [row["argv"] for row in suite.plan]
    assert check[-1] == fit[-1] == model
    assert "--gres=none" in check and "--gres=none" in fit
    for argv, (name, repeat) in zip(runs, probe.RUNS, strict=True):
        folder = suite.root / f"sync{model}/raw" / name / f"r{repeat}"
        assert argv[argv.index("-N") + 1] == str(nodes)
        assert argv[argv.index("--num-layers") + 1] == str(CHAIN_MODELS[model]["layers"])
        assert argv[argv.index("--recompute-granularity") + 1] == "full"
        assert argv[argv.index("--nonuniform-overlap-grad-reduce") + 1] == "off"
        layout = cp.NonuniformParallelLayout.from_dict(read_json(folder / "layout.json"))
        assert set(layout.active_ranks) == set(range(nodes * 8))
        assert int(argv[argv.index("--make-vocab-size-divisible-by") + 1]) * layout.local_tp_lcm == 1024
        control, experiment = layout.replicas
        assert control.num_microbatches == experiment.num_microbatches == 16
        assert {s.tp_size for s in control.stages} == {4}
        assert {s.tp_size for s in experiment.stages} == ({4} if name == "control" else {1, 2, 4, 8})
        for replica in layout.replicas:
            assert replica.stages[-1].layer_end == CHAIN_MODELS[model]["layers"]
            assert all(len({r // 8 for r in s.tp_ranks}) == 1 for s in replica.stages)
        args = cp.model_args(model, 600)
        args.global_batch_size = 32
        assert cp._memory(layout, cp.engine._memory_estimator(args, layout, {}), 30.6)["headroom_gib"] >= 1


@pytest.mark.parametrize("model,nodes", [("8b", 4), ("27b", 8), ("32b", 8)])
def test_model_sync_fit_and_holdout(tmp_path, monkeypatch, model, nodes):
    data = read_json(_library(tmp_path / "fixture", monkeypatch))
    monkeypatch.setenv("DTK_VERSION", "test")
    args = cp.model_args(model, 600)
    data.update(model_name=model, model_fingerprint=cp.engine._model_fingerprint(args))
    data["workload"]["nodes"] = 2 if model == "8b" else 3
    data["comm"]["boundary_payload_bytes"] = args.hidden_size * 2048 * 2
    library = tmp_path / "base"
    write_json(library / f"calibration_{data['model_fingerprint']}_{data['hw_digest']}.json", data)
    with pytest.raises(ValueError):
        probe.base_data(library, "14b")
    out = tmp_path / "fit"
    for name, repeat in probe.RUNS:
        run = out / "raw" / name / f"r{repeat}"
        layout = probe.layout(name, model)
        write_json(run / "layout.json", layout)
        elapsed = {"control": .1, "narrow": .24, "holdout": .42}[name]
        for rank in range(nodes * 8):
            extra = elapsed if rank == nodes * 8 - 1 else .05
            steps = [dict(step=i, samples=i * 32, ready_s=1, done_s=1 + extra, step_s=2 + elapsed)
                     for i in range(1, 11)]
            write_json(run / f"rank-{rank}.json",
                       dict(rank=rank, steps=steps, base_digest=digest(data), layout=digest(layout)))
    probe.fit(out, library, model)
    report = read_json(out / "report.json")
    assert report["summary"]["narrow"]["fitted"]["cross_layout_sync_s"] == pytest.approx(.14)
    assert report["summary"]["holdout"]["exposed_delta_s"] == pytest.approx(.32)
    assert report["window"] == list(range(4, 11))
    result = cp.load_library(out / "library", model=model)
    assert result["provenance"]["cross_layout_sync"] == f"measured_{model}_dp2"
    assert result["sync_probe"]["nodes"] == nodes
    assert result["sync_probe"]["model"] == model
    for world in (64, 128, 256):
        with monkeypatch.context() as scoped:
            check_chain_preview(tmp_path / str(world), out / "library", result, model, scoped, world)
    bad = run / f"rank-{nodes * 8 - 1}.json"
    row = read_json(bad)
    row["steps"].pop()
    write_json(bad, row)
    with pytest.raises(ValueError, match="incomplete"):
        probe.summarize(run, name, model)


@pytest.mark.parametrize("model,nodes,size", [("8b", 2, 16), ("27b", 3, 20), ("32b", 3, 20)])
def test_model_calibration_commands(tmp_path, model, nodes, size):
    part = f"cal{model}"
    suite = cluster.Collection(SimpleNamespace(
        dry_run=True, output=tmp_path / part, only=(part,),
        preview_nodes=[f"node{i}" for i in range(nodes)]))
    cluster.run_part(suite, part)
    generate, *runs, fit, bw, pg, timer, build = [row["argv"] for row in suite.plan]
    assert generate[-1] == f"{model}-control"
    assert len(runs) == 9
    for argv in runs:
        assert argv[argv.index("-N") + 1] == str(nodes)
        assert f"-{nodes}n-{model}-" in argv[-4]
    assert int(bw[bw.index("--mbytes") + 1]) == size


def check_chain_preview(tmp_path, library, data, model, monkeypatch, world):
    mtti = 153600 // world
    commits = {i: {r: dict(dp_sync=dict(ready_s=1., done_s=1.25, grad_bytes=2000000000))
                   for r in range(world)} for i in range(1, 21)}
    dp = calibrate_dp(commits, world, model=model, commit="a"*40, cache_sha256="b"*64,
                      rank_mapping=[[r//32, r//4%8, r%4] for r in range(world)],
                      execution_contract_digest="c"*64)
    name = "A-11" if world == 256 else f"A-11-w{world}"
    trace, sha = t3_fast._trace(name)
    trace["events"] = trace["events"][:1]
    monkeypatch.setattr(t3_fast, "_trace", lambda _: (trace, sha))
    with pytest.raises(ValueError, match="same-model"):
        cp.replay(model, 8, trace, mtti, 30.6, data, global_uniform=True, dp_sync=dict(dp, model="14b"))
    paths = tmp_path / "paths"
    row = t3_fast._worker(paths, name, mtti, data, True, dp)
    assert row["gate_ok"]
    write_json(paths / "summary.json", dict(paths=[row], node0_verified=True, dp_sync_digest=digest(dp)))
    table = t3_fast.load_path(paths, name, mtti, library)
    assert (table["model"], table["tp"], table["pp"], table["dp"], table["gbs"]) == (model, 4, 8, world // 32, 4 * world)
    suite = SimpleNamespace(root=tmp_path, nodes=[f"n{i}" for i in range(world // 8)], job="1234", dry=True)
    chain_run.measure(suite, name, table, library)
    preview = read_json(tmp_path / name / "preview.json")
    argv = preview["training_argv"]
    for flag, value in (("--num-layers", str(CHAIN_MODELS[model]["layers"])), ("--global-batch-size", str(4 * world)),
                        ("--recompute-granularity", "full"), ("--nonuniform-overlap-grad-reduce", "off"),
                        ("--make-vocab-size-divisible-by", "256"), ("--recovery-calibration-root", str(library))):
        assert argv[argv.index(flag) + 1] == value
    assert preview["environment"].get("NCCL_MAX_NCHANNELS") == ("16" if world == 256 else None)
