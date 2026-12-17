"""Regression checks of scaled multievent planning, admission and worker isolation."""

import sys
from types import SimpleNamespace

import pytest

from experiments.e2e_eval import chain_planner as cp
from experiments.e2e_eval.config import IMAGE, read_json, write_json
from experiments.e2e_eval.dp_exposure import calibrate_dp, calibrate_dp8
from experiments.e2e_eval.planner_cpu.nonuniform_parallel_migration import \
    build_migration_plan
from experiments.e2e_eval.planner_cpu.recovery_decision.rmodel import \
    migration_bytes_by_phase
from experiments.e2e_eval.tests.test_chain_planner import _library
from scripts import chain_run, sync14_analysis
from scripts import t3_fast as fast


def test_recovery_staging_counts_only_temporary_storage():
    from experiments.e2e_eval.planner_cpu.recovery_decision.search import \
        _staging_bytes

    # Half the TP1 source, full TP2 destination. One donor, two folded layers.
    part = SimpleNamespace(partition_dim=1, logical_shape=(4, 16), partition_stride=2,
                           reduced_axis_length=4, semantic_id="gate", source_class="donor",
                           source_rank=1, target_rank=2)
    plan = SimpleNamespace(segments=[part])
    assert _staging_bytes(plan, {"gate": 2}, {1: 1}, {2: 2}) == {1: 32 * 14 * 2}
    assert _staging_bytes(plan, {}, {1: 2}, {2: 2}) == {}
    assert _staging_bytes(plan, {}, {1: 2}, {2: 1}) == {2: 32 * 14}
    part.target_rank = 1
    part.source_class = "self"
    assert _staging_bytes(plan, {"gate": 2}, {1: 1}, {1: 2}) == {1: 32 * 4}


def test_loss_accounting_and_signed_scaling():
    terms = sync14_analysis.breakdown(64, 8, 4, 55, 62)
    assert terms == dict(physical=2, idle_retire_and_layout=0, cross=7, idle_equivalent=1,
                         layout_residual=-1)
    assert sum(terms[k] for k in ("physical", "idle_retire_and_layout", "cross")) == 64 - 55


def test_path_averages_include_idle_and_final_intervals():
    path = dict(mtti_s=1200, events=[
        dict(feasible=True, status="selected", q_ratio=.5, R=60),
        dict(feasible=True, status="idle_only", q_ratio=.9, R=0),
    ])
    assert cp.path_averages(path) == pytest.approx(dict(
        mean_event_q_ratio=.7, mean_600s_q_ratio=.7, effective_600s_q_ratio=.675))
    path["events"][0]["R"] = 650
    assert cp.path_averages(path)["effective_600s_q_ratio"] == pytest.approx(.45)
    path["events"].append(dict(feasible=False))
    assert all(value is None for value in cp.path_averages(path).values())


def test_smoke_two_rebuilds_and_payload_bounds(tmp_path, monkeypatch):
    monkeypatch.setattr(fast, "checked_probe", lambda _: True)
    root = tmp_path / "smoke"
    summary = fast.run(root, None, None, True)
    assert fast.WORLD_MTTI == {64: 2400, 128: 1200, 256: 600}
    assert summary["gate_ok"] and summary["event_count"] == 2
    table = fast.load_path(root, "smoke", 600, None)
    row, = summary["paths"]
    ratios = [e["Q"] / table["Q0"] for e in table["events"]]
    assert row["mean_event_q_ratio"] == row["mean_600s_q_ratio"] == pytest.approx(sum(ratios) / 2)
    assert table["sequence_id"] == "smoke" and table["calibration_digest"] is None
    assert (table["layers"], table["tp"], table["pp"], table["dp"]) == (8, 4, 2, 2)
    assert table["gbs"] == 256 and table["events"][0]["strategy"] == "global_uniform_repair"
    assert table["events"][1]["strategy"] == "cost_repartition"
    args = cp.model_args("14b", 600, smoke=True)
    schema = cp.parameter_schema(args)
    source = cp.NonuniformParallelLayout.from_dict(table["initial_layout"])
    for row, victim in zip(table["events"], [7, 10], strict=True):
        assert row["active_victims"] == [victim] and 0 in row["idle_ranks"]
        target = cp.NonuniformParallelLayout.from_dict(row["layout"])
        assert len(target.replicas) == 3
        assert sum(r.num_microbatches for r in target.replicas) == 256
        plan = build_migration_plan(source, target, schema, set(source.active_ranks) - set(target.active_ranks))
        assert any(s.source_class == "donor" for s in plan.segments)
        traffic = migration_bytes_by_phase(plan)
        rank = row["recovery_peak_ranks"][0]
        components = row["recovery_peak_components"]
        wire = max(sum(phase.get(rank, {}).values()) for phase in traffic.values())
        assert 0 <= components["transfer_buffers_bytes"] <= wire
        assert components["transfer_buffers_bytes"] == 32 * 2**20
        assert components["source_after_grad_release_bytes"] == components["old_state_bytes"] // 18 * 14
        params = components["transfer_targets_bytes"] // 14
        assert params > 0 and components["new_state_bytes"] == 18 * params
        assert 0 <= 100 * components["install_peak_bytes"] - 2482 * params < 100
        assert components["self_alias_bytes"] > 0
        assert components["transfer_peak_bytes"] == (
            components["source_after_grad_release_bytes"] + components["transfer_targets_bytes"]
            - components["self_alias_bytes"] + components["transfer_buffers_bytes"])
        expected = max(components["old_state_bytes"], components["steady_bytes"],
                       components["transfer_peak_bytes"], components["install_peak_bytes"])
        assert row["predicted_recovery_peak_bytes"] == expected > row["predicted_peak_bytes"]
        assert table["recovery_external_bytes"] == 7 * cp.GIB
        assert row["recovery_headroom_bytes"] == cp.HARDWARE_BYTES - 7 * cp.GIB - expected
        assert table["recovery_limit_bytes"] == cp.HARDWARE_BYTES - 8 * cp.GIB
        assert row["hbm_layout"]["target_digest"] == cp.digest(row["layout"])
        assert row["hbm_layout"]["max_cross_node_peers"] > 0
        source = target
    # Steady and transient maxima may be on different events.
    first, second = table["events"]
    separate = dict(table, events=[dict(first, headroom_gib=1), dict(second, headroom_gib=2)])
    summary = cp._summary(separate, "unused", True)
    assert summary["worst_fault_index"] == 1 and summary["worst_recovery_fault_index"] == 2
    assert summary["max_recovery_peak_bytes"] == second["predicted_recovery_peak_bytes"]
    table["events"][1]["recovery_headroom_bytes"] = -1
    blocked = cp._summary(table, "unused", False)
    assert blocked["recovery_overflow_events"] == [2] and not blocked["gate_ok"]
    file = fast.path_file(root, "smoke", 600)
    write_json(file, table)
    with pytest.raises(ValueError, match="altered"):
        fast.load_path(root, "smoke", 600, None)
    with pytest.raises(FileExistsError):
        fast.run(root, None, None, True)


def test_fast_formal_grid_requires_sync14_and_frozen_events(tmp_path, monkeypatch):
    assert sum(len(fast._trace(name)[0]["events"]) for name in fast.FORMAL) == 114
    probe = tmp_path / "verified.json"
    write_json(probe, dict(test="agent-survives-nonzero-worker-exit-v1", image=IMAGE, status="ok", agents=2,
                           workers_per_agent=8, excluded_rank=7, survivors=[i for i in range(16) if i != 7],
                           store_roundtrip=True, cleanup_verified=True, pid_gone=True, excluded_pid=123))
    library = _library(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="sync14"):
        fast.run(tmp_path / "T3", library, probe, False)
    assert not (tmp_path / "T3").exists()
    with pytest.raises(ValueError, match="unknown T3"):
        fast.path_file(tmp_path, "A-11", 300)
    with pytest.raises(ValueError, match="sync14"):
        fast.run(tmp_path / "scale", library, probe, False, scale=True)


def _sync14_library(tmp_path, monkeypatch):
    library = _library(tmp_path, monkeypatch)
    data = cp.load_library(library)
    data["sync_probe"] = dict(model="14b", nodes=4, dp=2, global_batch_size=32,
                              fit="narrow", holdout="holdout", base_digest=cp.digest(data),
                              gradient_bytes_per_s=20e9, control_exposed_s=.2,
                              fit_exposed_s=.35, holdout_exposed_s=.31)
    data["provenance"]["cross_layout_sync"] = "measured_14b_dp2"
    data["comm"]["gradient_bytes_per_s"] = 20e9
    write_json(library, data)
    monkeypatch.setattr(fast, "checked_probe", lambda _: True)
    return library


def test_scale_replays_one_frozen_fault_at_each_world_size(tmp_path, monkeypatch):
    library = _sync14_library(tmp_path, monkeypatch)
    root = tmp_path / "scale"
    with pytest.raises(ValueError, match="DP sync"):
        fast.run(root, library, None, False, scale=True)
    path = tmp_path / "dp_sync.json"
    commits = {i: {r: dict(dp_sync=dict(ready_s=1., done_s=1.25, grad_bytes=2432926720))
                   for r in range(256)} for i in range(1, 21)}
    evidence = calibrate_dp8(commits, commit="a"*40, cache_sha256="b"*64,
                              rank_mapping=[[r//32, r//4%8, r%4] for r in range(256)],
                              execution_contract_digest="c"*64)
    write_json(path, evidence)
    summary = fast.run(root, library, None, False, scale=True, dp_sync=path)
    assert summary["gate_ok"] and summary["event_count"] == summary["path_count"] == 3
    trace, sha = fast._trace("T4-256")
    for world in (64, 128, 256):
        name = f"T4-{world}"
        table = fast.load_path(root, name, 600, library)
        suite = SimpleNamespace(root=tmp_path, nodes=[f"n{i}" for i in range(32)], job="1234", dry=True)
        chain_run.measure(suite, name, table, library)
        preview = read_json(tmp_path / name / "preview.json")
        srun = preview["srun"]
        assert srun[srun.index("-w")+1].split(",") == suite.nodes[:world // 8]
        assert len(preview["attempt"]["physical_ranks"]) == world
        assert table["sequence_sha256"] == sha
        assert (table["tp"], table["pp"], table["dp"]) == (4, 8, world // 32)
        source = cp.NonuniformParallelLayout.from_dict(table["initial_layout"])
        assert len(source.active_ranks) == world
        assert all(rep.num_microbatches == 1024 // table["dp"] for rep in source.replicas)
        row, = table["events"]
        assert table["provenance"]["dp_gradient_sync"] == "peak_bytes_ring"
        reserved = round({64: 8, 128: 31.5, 256: 36.8}[world] * cp.GIB)
        assert table["recovery_limit_bytes"] == cp.HARDWARE_BYTES - cp.GIB - reserved
        assert table["recovery_profile"]["world_size"] == world
        assert row["hbm_layout"]["reserve_bytes"] == reserved
        assert table["dp_sync"] == evidence
        dp = len(row["microbatches"])
        peak = row["dp_gradient"]["max_grad_bytes"]
        assert row["Q_components"]["baseline_sync_s"] == pytest.approx(
            peak * 2 * (dp-1) / dp / evidence["bandwidth_bytes_per_s"])
        assert row["active_victims"] == [34] and row["lost_fraction"] == 1 / world
        assert row["positions"] == [{"node_index": 4, "local_gpu": 2}]
        assert row["offset"] == trace["events"][0]["offset"]
        assert set(row["active_ranks"] + row["idle_ranks"]) == set(range(world)) - {34}
        with pytest.raises(ValueError, match="unknown T3"):
            fast.path_file(root, name, 1200)


def test_ablation_t3_and_64_card_preview(tmp_path, monkeypatch):
    import chain_report

    library = _sync14_library(tmp_path, monkeypatch)
    name, level = "A-11-w64", "drop_group_heuristic"
    path = tmp_path / "dp_sync.json"
    write_json(tmp_path / "cache.json", {})
    monkeypatch.setattr(chain_run, "CACHE", tmp_path)
    monkeypatch.setattr(chain_run, "source_identity", lambda: dict(commit="a"*40, dirty=False))
    commits = {i: {r: dict(dp_sync=dict(ready_s=1., done_s=1.25, grad_bytes=2432926720))
                   for r in range(64)} for i in range(1, 21)}
    evidence = calibrate_dp(commits, 64, commit=fast.ABLATION_BASE,
                            cache_sha256=chain_run.sha(tmp_path / "cache.json"),
                            rank_mapping=[[r//32, r//4%8, r%4] for r in range(64)],
                            execution_contract_digest="c"*64)
    write_json(path, evidence)
    (tmp_path / "SHA256SUMS").write_text(f"{chain_run.sha(path)}  dp_sync.json\n")
    with pytest.raises(ValueError, match="commit"):
        chain_run.checked_dp(path, ablation=level)
    monkeypatch.setattr(chain_run, "W64_DP", (fast.ABLATION_BASE, chain_run.sha(path)))
    assert chain_run.checked_dp(path, ablation=level) == evidence

    root = tmp_path / "report"
    summary = fast.run(root, library, None, False, dp_sync=path, world_size=64, ablation=level)
    assert summary["gate_ok"] and summary["path_count"] == 1 and summary["event_count"] == 8
    table = chain_run.chain_jobs(root, library, world_size=64, ablation=level)[name]
    assert table["ablation"] == level and table["dp_sync"] == evidence
    assert table["events"][0]["dropped_group_ranks"] == [8, 9, 10, 11]
    for other in (None, "drop_group_planner", "flex_heuristic"):
        with pytest.raises(ValueError, match="wrong T3 ablation"):
            fast.load_path(root, name, 2400, library, ablation=other)
    with pytest.raises(ValueError, match="only supports"):
        chain_run.chain_jobs(root, library, "B-11-w64", 64, ablation=level)
    with pytest.raises(ValueError, match="only supports"):
        fast.run(root, library, None, False, dp_sync=path, world_size=128, ablation=level)

    write_json(tmp_path / "inputs.json", dict(library=str(tmp_path), dp_sync=str(path), ablation=level))
    write_json(tmp_path / "source.json", dict(source=dict(commit="a"*40)))
    proof = tmp_path / "smoke/run"
    write_json(proof / "shared_samples.json", dict(cache_sha256=evidence["cache_sha256"]))
    monkeypatch.setattr(chain_run, "RUNS", tmp_path)
    monkeypatch.setattr(chain_run, "verify_smoke_exchange", lambda _: None)
    monkeypatch.setattr(chain_report, "verify", lambda _: dict(status="ok", faults=[1, 2]))
    monkeypatch.setitem(chain_run.batch.NODE_COUNTS, "chain", 8)
    monkeypatch.setitem(chain_run.batch.CHAIN_PARTS, "chain", 8)
    monkeypatch.setattr(sys, "argv", ["chain_run", "main", "--paths", str(root), "--world-size", "64",
                                     "--smoke", str(tmp_path), "--ablation", level, "--output", "soft_chain_a",
                                     "--dry-run"])
    write_json(proof / "provenance.json", dict(source=dict(commit="b"*40)))
    with pytest.raises(ValueError, match="two-node smoke"):
        chain_run.main()
    write_json(proof / "provenance.json", dict(source=dict(commit="a"*40)))
    chain_run.main()
    output = tmp_path / "soft_chain_a" / name
    preview = read_json(output / "preview.json")
    assert len(preview["attempt"]["physical_ranks"]) == 64
    assert preview["environment"]["NU_RECOVERY_WAVE_MB"] == "32"
    assert preview["environment"]["NU_RECOVERY_SYNC_WAVES"] == "0"
    assert preview["environment"]["NU_DISABLE_SPLIT_GROUP"] == "1"
    assert preview["environment"]["LAUNCH_BACKEND"] == "torchrun"
    faults = read_json(output / "config/faults.json")["faults"]
    assert len(faults) == 8 and faults[0]["kill_ranks"] == [9]

    # Even a self-consistent old export cannot authorize an unbounded transfer.
    del table["recovery_profile"]
    write_json(fast.path_file(root, name, 2400), table)
    summary["paths"][0]["digest"] = cp.digest(table)
    write_json(root / "summary.json", summary)
    with pytest.raises(ValueError, match="regenerate T3"):
        fast.load_path(root, name, 2400, library, ablation=level)
