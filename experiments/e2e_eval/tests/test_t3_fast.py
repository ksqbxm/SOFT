"""Regression checks of scaled multievent planning, admission and worker isolation."""

import pytest

from experiments.e2e_eval import chain_planner as cp
from experiments.e2e_eval.config import IMAGE, write_json
from experiments.e2e_eval.planner_cpu.nonuniform_parallel_migration import \
    build_migration_plan
from experiments.e2e_eval.tests.test_chain_planner import _library
from scripts import t3_fast as fast


def test_smoke_two_rebuilds_and_payload_bounds(tmp_path):
    root = tmp_path / "smoke"
    summary = fast.run(root, None, None, True)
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
        traffic = cp.migration_bytes_by_phase(plan)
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
