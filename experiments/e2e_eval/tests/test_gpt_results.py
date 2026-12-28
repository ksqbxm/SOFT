"""Synthetic native summaries for the four burst-v5 implementations."""

import csv
import json

import pytest

from scripts import gpt_results as results


def save_run(root, system, model="g6b7", case="S8", factor=1, extended=False):
    world = results.MODELS[model]["world_size"]
    scale = results.CONTRACT["scales"][str(world)]
    gbs = scale["gbs"]
    steps = []
    start = 100.
    steady = [5, 4, 4, 4, 4, 4] if extended else [4]*3
    for i, t in enumerate([6, 6, 6, 1, 2, 3, 11, 6, 5, *steady], 1):
        steps.append(dict(iteration=i, samples=gbs, sample_start=(i-1)*gbs, batch_verified=True,
                          batch_sha256=f"{i:064x}", start_s=start, end_s=start+t*factor, duration_s=t*factor))
        start += t*factor
    fault = dict(scale["cases"][case][0], iteration=7, reference_step_s=2*factor, prefix_microbatches=1,
                 injection_s=steps[6]["start_s"]+factor, R_wall_s=10*factor, observed_step_s=4*factor,
                 Q_post=gbs/(4*factor), t_k=[t*factor for t in steady], high_cv=extended,
                 aftershock_s=[6*factor, 5*factor], status="ok" if system in ("resihp", "rcclx") else "selected")
    fault["failed_ranks"] = fault["target_ranks"]
    report = dict(system=system, status="ok", world_size=world, gbs=gbs, sequence_id=case,
                  sequence_sha256=results.BURST_V5_SHA256, cache_sha256="a"*64, steps=steps, faults=[fault],
                  total_wall_s=start-100, total_samples=len(steps)*gbs,
                  t0=dict(batch_verified=True, windows=dict(from_4=dict(n=3, median_s=2*factor))))
    report["model_name" if system in ("rcclx", "resihp") else "model"] = model
    if system != "rcclx":
        report["fault_stream_version"] = 5
    if system == "resihp":
        report["model"] = {"layers": 32}
    path = root / system / model / case / ("summary.json" if system == "rcclx" else "chain_summary.json")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(report))
    return path, report


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_grid_and_midpoint(tmp_path):
    for model, spec in results.MODELS.items():
        for case in results.CONTRACT["scales"][str(spec["world_size"])]["cases"]:
            for i, system in enumerate(results.SYSTEMS, 1):
                save_run(tmp_path, system, model, case, i)
    output = tmp_path / "csv"
    results.write_report(tmp_path, output, draw=False)
    measured = rows(output / "measured.csv")
    assert len(measured) == 48 and all(r["status"] == "ok" for r in measured)
    speedups = rows(output / "speedups.csv")
    assert len(speedups) == 36
    assert float(speedups[0]["soft_over_fastest"]) == 2 and speedups[0]["fastest_baseline"] == "resihp"
    assert float(speedups[0]["soft_over_chameleon"]) == 3 and float(speedups[0]["soft_over_rcclx"]) == 4
    replay = rows(output / "replay.csv")
    assert len(replay) == 48 and {r["case"] for r in replay} == {"S8", "S16", "S32"}
    assert {r["budget_s"] for r in replay} == {"7200", "3600", "2700", "1800"}
    expected = (3600-1)*128 + 3*256 + (3600-10-6-5)*64
    assert float(replay[0]["samples_per_s"]) == pytest.approx(expected/7200)


def test_incomplete_and_extended(tmp_path):
    save_run(tmp_path, "soft", extended=True)
    path, report = save_run(tmp_path, "resihp")
    path.write_text(json.dumps(dict(report, status="failed")))
    output = tmp_path / "csv"
    results.write_report(tmp_path, output, draw=False)
    data = [r for r in rows(output / "measured.csv") if r["case"] == "S8" and r["model"] == "g6b7"]
    assert [r["status"] for r in data] == ["ok", "failed", "missing", "missing"]
    assert not any(r["samples_per_s"] for r in data[1:])
    assert float(data[0]["samples_per_s_12"]) == pytest.approx(12*256/59)
    assert float(data[0]["samples_per_s"]) == pytest.approx(15*256/71)
    assert all(not row["soft_over_fastest"] for row in rows(output / "speedups.csv"))


@pytest.mark.parametrize("bad", ["cache", "sample", "sequence", "step", "world", "prefix", "duplicate"])
def test_mismatches_fail_closed(tmp_path, bad):
    save_run(tmp_path, "soft")
    path, report = save_run(tmp_path, "rcclx")
    if bad == "cache":
        report["cache_sha256"] = "b"*64
    elif bad == "sample":
        report["steps"][6]["batch_sha256"] = "f"*64
    elif bad == "sequence":
        report["sequence_sha256"] = "c"*64
    elif bad == "step":
        report["faults"][0]["iteration"] = 21
    elif bad == "world":
        report["world_size"] = 128
    elif bad == "prefix":
        report["faults"][0]["reference_step_s"] = 6
    else:
        save_run(tmp_path / "other", "rcclx")
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        results.collect(tmp_path)


def test_incomplete_half_window_and_contamination(tmp_path):
    save_run(tmp_path, "soft", factor=50)
    path, report = save_run(tmp_path, "rcclx")
    report["faults"][0]["contaminated"] = True
    path.write_text(json.dumps(report))
    measured = results.collect(tmp_path)
    observed = {row["horizon"]: row for row in results.replay(measured)
                if row["system"] == "soft" and row["model"] == "g6b7"}
    assert observed["45m"]["samples_per_s"] > 0
    assert observed["30m"]["status"] == "insufficient_window"
    assert "samples_per_s" not in observed["30m"]
    assert any(row["status"] == "contaminated" and "samples_per_s" not in row for row in measured)


def test_contaminated_retry_does_not_seal_ledger(tmp_path):
    from scripts.gpt_matrix import register

    ledger = tmp_path / "reports" / "g6b7"
    ledger.mkdir(parents=True)
    path, report = save_run(tmp_path / "raw", "soft")
    report["faults"][0]["contaminated"] = True
    path.write_text(json.dumps(report))
    with pytest.raises(RuntimeError, match="unusable"):
        register("soft_S8", path.parent, ledger)
    assert not (ledger / "soft_S8").exists()
    retry, _ = save_run(tmp_path / "retry", "soft")
    register("soft_S8", retry.parent, ledger)
    other, _ = save_run(tmp_path / "raw", "rcclx")
    register("nx_S8", other.parent, ledger)
    assert (ledger / "nx_S8" / "chain_summary.json").read_bytes() == other.read_bytes()

def test_no_mixed_policy_chart(tmp_path):
    for tag in ("best-each", "soft-favorable"):
        (tmp_path / tag).mkdir()
        (tmp_path / tag / "layout_policy.txt").write_text(tag)
    with pytest.raises(ValueError, match="separately"):
        results.collect(tmp_path)


@pytest.mark.parametrize("model", results.MODELS)
def test_common_start_check(tmp_path, model):
    world = results.MODELS[model]["world_size"]
    (tmp_path / "layout_policy.txt").write_text("common")
    for system in results.SYSTEMS:
        path, report = save_run(tmp_path, system, model, "S1")
        dims = results.chain_model(model, world)
        if system == "chameleon":
            dims.update(tp=1, pp=world//8)
        report["initial_layout"] = results.layout(dims, world, gbs=world*4)
        path.write_text(json.dumps(report))
    assert sum(row["status"] == "ok" for row in results.collect(tmp_path)) == 4
    report["initial_layout"]["replicas"][0]["stages"][0]["ranks"].reverse()
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="wrong common initial layout"):
        results.collect(tmp_path)
