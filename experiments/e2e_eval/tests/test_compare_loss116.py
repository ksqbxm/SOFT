"""CPU tests for pre-fault bit equality and six-step descriptive windows."""

import csv
import json

import pytest

from experiments.e2e_eval.compare_loss116 import compare


def _layout(rank):
    return {"replicas": [{"stages": [{"ranks": [rank, rank + 1]}]}]}


def _step(i, rank, loss):
    return dict(iteration=i, samples=512, sample_start=(i - 1) * 512, cache_start=(i - 1) * 512,
                batch_verified=True, batch_sha256=f"{i:064x}", learning_rate=1 / (1 + i),
                loss=loss, loss_rank=rank, loss_agrees=True, loss_by_rank={str(rank): loss, str(rank + 1): loss})


@pytest.fixture
def reports(tmp_path):
    settings = dict(status="ok", model="14b", gbs=512, world_size=128, cache_sha256="a" * 64)
    ranks = [24] * 3 + [0] + [5] * 12
    baseline = dict(settings, sequence_id="A-11-w128", fault_injection={"synthetic": False},
                    initial_layout=_layout(28), total_samples=59392,
                    faults=[dict(iteration=21 + 6 * k, layout=_layout(r)) for k, r in enumerate(ranks)],
                    steps=[_step(i, 28 if i <= 20 else ranks[(i - 21) // 6], 2 if i <= 20 else i)
                           for i in range(1, 117)])
    reference = dict(settings, tp=4, pp=8, dp=4, steps=116, samples=59392, commit="test",
                     intervals=[_step(i, 28, 2.) for i in range(1, 117)])

    def run():
        (tmp_path / "chain_summary.json").write_text(json.dumps(baseline))
        (tmp_path / "reference.json").write_text(json.dumps(reference))
        return compare(tmp_path, tmp_path, tmp_path / "comparison")

    return baseline, reference, run


def test_six_step_windows_and_rank_changes(reports, tmp_path):
    _, _, run = reports
    result = run()
    assert result["status"] == "prefix_matched" and result["max_abs_delta"] == 114
    assert result["descriptive_steps"] == 96 and result["mean_abs_delta"] == 66.5
    with (tmp_path / "comparison/windows.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 16 and rows[0]["baseline_mean"] == "23.5" and rows[-1]["delta"] == "111.5"
    assert [int(r["start"]) for r in rows] == list(range(21, 117, 6))
    with (tmp_path / "comparison/steps.csv").open() as stream:
        steps = list(csv.DictReader(stream))
    assert [steps[i - 1]["baseline_rank"] for i in (20, 21, 39, 45)] == ["28", "24", "0", "5"]
    with pytest.raises(FileExistsError):
        run()


def test_one_bit_drift_stops_before_post_fault(reports, tmp_path):
    _, ref, run = reports
    ref["intervals"][19] = _step(20, 28, 2 + 2**-22)
    ref["intervals"][20] = {}  # The comparator must never inspect this step.
    result = run()
    mismatch = result["first_mismatch"]
    assert result["status"] == "prefix_mismatch" and mismatch["iteration"] == 20
    assert mismatch["baseline_fp32"] == "0x40000000" and mismatch["reference_fp32"] == "0x40000001"
    assert not (tmp_path / "comparison/windows.csv").exists()


@pytest.mark.parametrize("defect", ["missing_rank", "different_rank", "nonfinite", "batch", "lr", "window"])
def test_invalid_evidence(reports, defect):
    baseline, reference, run = reports
    step = reference["intervals"][38]
    if defect == "missing_rank":
        del step["loss_by_rank"]["29"]
    elif defect == "different_rank":
        step["loss_by_rank"]["29"] += 1
    elif defect == "nonfinite":
        step["loss"] = float("nan")
    elif defect == "batch":
        step["batch_sha256"] = "1" * 64
    elif defect == "lr":
        step["learning_rate"] *= 2
    else:
        baseline["faults"][3]["iteration"] += 1
    with pytest.raises(ValueError):
        run()
