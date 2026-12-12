"""Regression tests for per-rank overlapping transfers and commit boundaries."""
import pytest

from scripts.recovery_rank_path import rank_path


def test_transfer_union_and_commit_markers():
    events = []

    def add(event, ns, step=2, **fields):
        events.append(dict(event=event, iteration=step, monotonic_ns=ns, clock_id="host:pid", **fields))

    add("fault_start", 0)
    add("recovery_setup_start", 10)
    add("training_groups_end", 20)
    add("transfer_end", 28, duration_s=7e-9, local_work=False)
    add("recovery_diagnostic_span", 29, 3, name="report", start_ns=22, end_ns=27)
    add("recovery_diagnostic_span", 30, 3, name="coverage", start_ns=25, end_ns=30)
    add("transfer_end", 50, duration_s=20e-9)
    add("transfer_end", 60, duration_s=20e-9)
    add("transfer_end", 80, duration_s=10e-9)
    add("recovery_setup_end", 90)
    add("step_start", 100, 3)
    add("step_end", 110, 3)
    add("commit", 120, 3)
    add("recovery_commit", 125, 3)
    add("step_end", 200, 5)
    add("commit", 201, 5)
    result = rank_path(events, 2, [5])
    assert result["observed_prepare_components_union"] == 8e-9
    assert result["observed_device_tail"] is None
    assert result["transfer"] == 40e-9
    assert result["between_transfers"] == 10e-9
    assert result["wall"] == 120e-9
    assert result["fault_to_recovery_commit"] == 125e-9
    assert result["steady_post_step"] == 1e-9
    assert result["peak_next_commit"] is None
    no_transfer = rank_path([r for r in events if r["event"] != "transfer_end"], 2, [5])
    assert no_transfer["before_transfer"] is None
    assert no_transfer["no_transfer_setup"] == 70e-9
    events[-1]["clock_id"] = "different"
    with pytest.raises(ValueError, match="mixed rank-local clocks"):
        rank_path(events, 2, [5])
