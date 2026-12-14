"""Verify CPU recovery comparisons against synthetic chain evidence."""
import csv

import pytest

from experiments.e2e_eval.chain_cost_report import fault_row, write_report
from experiments.e2e_eval.chain_report import aggregate, synthetic
from experiments.e2e_eval.config import read_json


def test_cost_report_from_sealed_run_and_summary(tmp_path):
    run = tmp_path / "run"
    synthetic(run)
    table = read_json(run / "measurements/decision_table.json")
    for plan in table["events"]:
        plan.update(R=2., predicted_step_s=1.5, Q=256/1.5,
                    R_components=dict(abort_s=.25, world_s=.5, init_s=.75, transfer_s=.4,
                                      recovery_step_s=1.5, credit_s=1.5, overlap_s=0., extra_s=.1))
    report = aggregate(run, table)
    path = run / "chain_summary.json"
    saved = path.read_bytes()
    out = tmp_path / "out"
    write_report([run], out)
    write_report([path], tmp_path / "summary")
    assert path.read_bytes() == saved
    assert (out / "report.md").read_bytes() == (tmp_path / "summary/report.md").read_bytes()
    with (out / "faults.csv").open(encoding="utf-8-sig") as stream:
        first, second = csv.DictReader(stream)
    assert second["fault_index"] == "2"
    assert float(first["step_error_pct"]) == -25
    assert float(first["predicted_R_s"]) == 2
    assert float(first["observed_R_eq_s"]) == pytest.approx(5.1)
    assert float(first["R_error_s"]) == pytest.approx(-3.1)
    assert float(first["prefix_plus_R_eq_s"]) == pytest.approx(5.6)
    assert float(first["predicted_first_excess_s"]) == 0
    assert float(first["first_excess_s"]) == pytest.approx(.2 - 2.)
    assert float(first["unattributed_s"]) == pytest.approx(6.5 - 8*.2)
    assert float(first["charged_aftershock_s"]) == pytest.approx(.6)
    with pytest.raises(FileExistsError):
        write_report([path], out)

    event = report["faults"][0]
    event["actual_offset_s"] = .375
    assert fault_row(report, event)["before_timer_s"] == pytest.approx(.125)
    event["R_components"]["abort_s"] += 1
    with pytest.raises(ValueError, match="predicted R components"):
        fault_row(report, event)


def test_idle_hit_has_no_discard_or_recovery_charge(tmp_path):
    report = synthetic(tmp_path / "run")
    event = report["faults"][0]
    event.update(status="idle_only", strategy="unchanged", R=0., R_wall_s=0., R_eq_s=0.,
                 R_eq_base_s=0., G_rec=0, phases=dict.fromkeys(event["phases"], 0.),
                 wall_minus_phase_sum_s=0.)
    row = fault_row(report, event)
    assert row["discarded_timer_s"] == row["discarded_since_commit_s"] == 0.
    assert row["first_excess_s"] == row["charged_aftershock_s"] == row["prefix_plus_R_eq_s"] == 0.
    assert row["R_error_pct"] is None
    assert row["step_error_pct"] == 0.
