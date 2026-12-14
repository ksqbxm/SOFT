"""Regression checks of scaled multievent planning, admission and worker isolation."""

from types import SimpleNamespace

import pytest

from experiments.e2e_eval import chain_planner as cp
from experiments.e2e_eval.config import IMAGE, read_json, write_json
from experiments.e2e_eval.planner_cpu.nonuniform_parallel_migration import \
    build_migration_plan
from experiments.e2e_eval.planner_cpu.recovery_decision.rmodel import \
    migration_bytes_by_phase
from experiments.e2e_eval.tests.test_chain_planner import _library
from scripts import chain_run, sync14_analysis
from scripts import t3_fast as fast


def test_loss_accounting_and_signed_scaling():
    terms = sync14_analysis.breakdown(64, 8, 4, 55, 62)
    assert terms == dict(physical=2, idle_retire_and_layout=0, cross=7, idle_equivalent=1,
                         layout_residual=-1)
    assert sum(terms[k] for k in ("physical", "idle_retire_and_layout", "cross")) == 64 - 55


def test_smoke_two_rebuilds_and_payload_bounds(tmp_path):
    root = tmp_path / "smoke"
    summary = fast.run(root, None, None, True)
    assert chain_run.JOBS == {name: (name, 600) for name in fast.FORMAL}
    assert summary["gate_ok"] and summary["event_count"] == 2
    table = fast.load_path(root, "smoke", 600, None)
    assert table["sequence_id"] == "smoke" and table["calibration_digest"] is None
    assert (table["layers"], table["tp"], table["pp"], table["dp"]) == (8, 4, 2, 2)
    args = cp.model_args("14b", 600)
    args.num_layers = 8
    schema = cp.parameter_schema(args)
    source = cp.NonuniformParallelLayout.from_dict(table["initial_layout"])
    for row, victim in zip(table["events"], [13, 10], strict=True):
        assert row["active_victims"] == [victim] and 0 in row["active_ranks"]
        target = cp.NonuniformParallelLayout.from_dict(row["layout"])
        assert len(target.replicas) == 2 and source.replicas[0].stages == target.replicas[0].stages
        assert target.replicas[1].stages != source.replicas[1].stages
        plan = build_migration_plan(source, target, schema, set(source.active_ranks) - set(target.active_ranks))
        assert any(s.source_class == "donor" for s in plan.segments)
        traffic = migration_bytes_by_phase(plan)
        rank = row["recovery_peak_ranks"][0]
        components = row["recovery_peak_components"]
        assert components["transfer_buffers_bytes"] == max(
            sum(phase.get(rank, {}).values()) for phase in traffic.values()
        )
        expected = components["old_state_bytes"] + components["transfer_targets_bytes"] + max(
            components["new_state_bytes"], components["transfer_buffers_bytes"])
        assert row["predicted_recovery_peak_bytes"] == expected > row["predicted_peak_bytes"]
        assert row["recovery_headroom_bytes"] == cp.HARDWARE_BYTES - expected
        source = target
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
    assert sum(len(fast._trace(name)[0]["events"]) for name in fast.FORMAL) * len(fast.MTTIS) == 228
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


def test_scale_replays_one_frozen_fault_at_each_world_size(tmp_path, monkeypatch):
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
    root = tmp_path / "scale"
    summary = fast.run(root, library, None, False, scale=True)
    assert summary["gate_ok"] and summary["event_count"] == summary["path_count"] == 3
    trace, sha = fast._trace("A-11")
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
        assert (table["tp"], table["pp"], table["dp"]) == (8, 4, world // 32)
        source = cp.NonuniformParallelLayout.from_dict(table["initial_layout"])
        assert len(source.active_ranks) == world
        assert all(rep.num_microbatches == 128 // table["dp"] for rep in source.replicas)
        row, = table["events"]
        assert table["provenance"]["dp_gradient_sync"] == "measured_dp2_constant"
        assert table["recovery_limit_bytes"] == cp.HARDWARE_BYTES - 2**30
        assert row["Q_components"]["baseline_sync_s"] == (.2 if len(row["microbatches"]) > 1 else 0)
        assert row["active_victims"] == [34] and row["lost_fraction"] == 1 / world
        assert row["positions"] == [{"node_index": 4, "local_gpu": 2}]
        assert row["offset"] == trace["events"][0]["offset"]
        assert set(row["active_ranks"] + row["idle_ranks"]) == set(range(world)) - {34}
        with pytest.raises(ValueError, match="unknown T3"):
            fast.path_file(root, name, 1200)
