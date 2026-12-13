"""CPU contract, accounting and real-CLI gates using synthetic measurements."""

import csv
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atomic_projection import continuous
from config import (ATOMIC, INTERVALS, WORLD_SIZES, actual_intervals, digest,
                    generate, parallel_identity, read_json, surviving_ranks,
                    write_json)
from eval import manifest_runs
from launcher import run_spec
from preflight import allocation, idle_nodes
from validate_contract import CONTRACT, validate_document
from weak_scaling import BASELINES, comparisons, fault_ranks, weak_rows


def synthetic(spec, method):
    m = read_json(CONTRACT / "examples/measurements.json")
    for k in ("world_size", "model_name", "case_id", "run_id", "contract", "workload_id", "config_id", "initial_layer_ranges"):
        m[k] = spec[k]
    world = spec["world_size"]
    batch = spec["gbs"]
    m.update(method=method, parallel_identity=parallel_identity(spec), source_run="synthetic-" + method,
             progress_highwater=spec["train_iters"], fault_steps=[f["inject_step"] for f in spec["faults"]])
    if method == "ckpt_restart":
        m["producer"] = "resihp"
    if method == "chameleon":
        m.update(applicable_intervals_s=list(actual_intervals(world)), decision_interval_s=1800)
    else:
        del m["applicable_intervals_s"]
    initial = m["stages"][0]
    t0 = {"soft": 2, "ckpt_restart": 3, "chameleon": 2.5, "resihp": 3}[method]
    save = 20 if method in ("ckpt_restart", "resihp") else None
    initial.update(t_s=t0, gbs=batch, initial_gpus=world, alive_gpus=world, active_gpus=world, save_s=save)
    sample = m["steps"][0]
    m["steps"] = [dict(sample, iteration=n, compute_s=t0, commit_interval_s=t0) for n in range(1, spec["train_iters"] + 1)]
    if spec["faults"]:
        active = sorted(set(range(world)) - {13})
        credit = int(method != "ckpt_restart")
        if method == "ckpt_restart":
            active = surviving_ranks(spec, list(range(world)), [13])
        if method in ("chameleon", "resihp"):
            m["continuous_policy"] = {"rule": "all_survivors"}
        m["recoveries"] = [dict(event_id=0, iteration=2, failed_ranks=[13], active_ranks=active, wall_s=12,
                                rollback_s=0, recovery_credit_steps=credit, detection_s=None, decision_s=None,
                                comm_rebuild_s=None, state_transfer_s=None, restart_init_s=None, load_s=None,
                                recovery_peak_bytes=None)]
        initial.update(t_s=None, window_iterations=[], valid_steps=2)
        m["stages"].append(dict(initial, t_s=4, valid_steps=5-credit, window_iterations=[5, 6, 7],
                                alive_gpus=world-1, active_gpus=len(active), gpu_retention_ratio=len(active)/(world-1),
                                active_fraction_of_initial=len(active)/world))
        for step in m["steps"][2:]:
            step.update(compute_s=4, commit_interval_s=4)
        if credit:
            m["steps"][2].update(compute_s=None, commit_interval_s=12)
    return m


@pytest.mark.parametrize("world", WORLD_SIZES)
def test_node_budget(world):
    n = world // 8
    table = f"9999 {n-1} small\n9 {n+1} older\n10 {n+1} newest\n100 {n} fewer"
    assert allocation(table, n) == ("10", n+1, "newest")
    with pytest.raises(ValueError, match="no eligible"):
        allocation(f"100 {n-1} small", n)
    hosts = [f"node{i:02}" for i in range(n+1)]
    states = [f"{h} TRUE_IDLE" for h in reversed(hosts)] + ["a12r1n09 TRUE_IDLE", "a FALSE_IDLE"]
    assert idle_nodes("\n".join(states), hosts + ["a12r1n09", "a"], n) == hosts[:n]
    with pytest.raises(ValueError, match="eligible idle"):
        idle_nodes("\n".join(states), hosts + ["a12r1n09", "a"], n+2)


def test_fixed_window_costs_and_missing_metrics(tmp_path):
    manifest = read_json(generate(tmp_path, 32, 1, ATOMIC))
    specs = [spec for _, spec in manifest_runs(manifest)]
    soft = [synthetic(s, "soft") for s in specs if s["method"] == "soft"]
    ckpt = [synthetic(s, "ckpt_restart") for s in specs]
    def first(records):
        return weak_rows(records, specs, [32])[0]
    row = first(soft)
    # 1195 ordinary commits before t=2400, one recovery commit, then 596 ordinary commits.
    assert row["committed_steps"] == 1792
    assert row["recovery_wall_s"] == 12
    assert row["effective_tokens_per_s"] == pytest.approx(1792 * 32 * 2047 / 4800)
    assert row["ettr"] == pytest.approx(1792 * 2 / 4800)
    row = next(comparisons(weak_rows(soft + ckpt, specs, [32])))
    period = (2 * 20 * 4800) ** 0.5 / 3
    steps = int(2390 / (3 + 20 / period)) + int((2398 - 12 - 2 * period) / (4 + 20 / period))
    assert row["baseline_recovery_wall_s"] == 12
    assert row["soft_over_baseline_effective_tokens_per_s"] == pytest.approx(1792 / steps)
    assert row["soft_over_baseline_ettr"] == pytest.approx(1792 * 2 / (steps * 3))
    soft[1]["recoveries"][0]["wall_s"] = 2500
    truncated = first(soft)
    assert truncated["recovery_wall_s"] == 2400 and truncated["committed_steps"] == 1195
    soft[1]["recoveries"][0]["wall_s"] = 12
    soft[1]["stages"][1]["effective_tokens_per_sample"] = None
    ckpt[0]["stages"][0]["effective_tokens_per_sample"] = ckpt[1]["stages"][1]["effective_tokens_per_sample"] = 0
    table = list(comparisons(weak_rows(soft + ckpt, specs, [32])))
    assert table[0]["soft_effective_tokens_per_s_reason"] == "missing_effective_token_count"
    assert table[0]["soft_over_baseline_ettr"] is not None
    soft[1]["stages"][1]["effective_tokens_per_sample"] = 2047
    table = list(comparisons(weak_rows(soft + ckpt, specs, [32])))
    assert table[0]["soft_over_baseline_effective_tokens_per_s_reason"] == "zero_baseline"
    missing = next(r for r in table if r["baseline"] == "chameleon")
    assert missing["baseline_recovery_wall_s"] is None and missing["baseline_recovery_wall_s_reason"]
    assert missing["soft_recovery_wall_s"] == 12


@pytest.mark.parametrize("method", ["chameleon", "resihp"])
def test_partial_interval_and_overlapping_recovery(tmp_path, method):
    manifest = read_json(generate(tmp_path, 64, 1, ATOMIC, methods=("soft",)))
    specs = [s for _, s in manifest_runs(manifest)]
    records = [synthetic(s, method) for s in specs]
    for record in records:
        record["applicable_intervals_s"] = [2400, 7200]
    records[1]["recoveries"][0]["wall_s"] = 2500
    rows = [r for r in weak_rows(records, specs, [64]) if r["method"] == method]
    assert rows[0]["reason"] == "unmeasured_overlapping_faults" and rows[0]["recovery_wall_s"] is None
    assert rows[1]["status"] == "ok" and rows[1]["recovery_wall_s"] == 5000
    assert rows[2]["reason"] == "interval_not_declared" and rows[2]["ettr"] is None
    records[1]["recoveries"] = []
    missing = next(r for r in weak_rows(records, specs, [64]) if r["method"] == method)
    assert missing["reason"] == "missing_atomic_stage_or_recovery" and missing["recovery_wall_s"] is None


def test_terminal_abort_preserves_progress(tmp_path):
    manifest = read_json(generate(tmp_path, 32, 1, ATOMIC, methods=("soft",)))
    specs = [s for _, s in manifest_runs(manifest)]
    records = [synthetic(s, "resihp") for s in specs]
    records[1].pop("continuous_policy")
    records[1].update(status="aborted", stages=records[1]["stages"][:1])
    records[1]["recoveries"][0].update(aborted=True, active_ranks=[], wall_s=None, recovery_credit_steps=0)
    row = next(r for r in weak_rows(records, specs, [32]) if r["method"] == "resihp")
    assert row["status"] == "aborted" and row["committed_steps"] == 597
    assert row["ettr"] == pytest.approx(597 * 3 / 4800)
    assert row["recovery_wall_s"] is None and row["recovery_wall_s_reason"] == "terminal_recovery_wall_unmeasured"


def test_four_scale_cli(tmp_path):
    cli = Path(__file__).resolve().parents[1] / "eval.py"
    def run(*args, fails=False):
        p = subprocess.run([sys.executable, "-B", str(cli), *map(str, args)], capture_output=True, text=True, encoding="utf-8")
        assert (p.returncode != 0) == fails, p.stderr
        return p.stderr

    paths = []
    for world in WORLD_SIZES:
        root = tmp_path / str(world)
        path = root / "manifest.json"
        paths.extend(["--manifest", path])
        run("generate", "--world-size", world, "--output-dir", root)
        manifest = read_json(path)
        assert manifest["schema_version"] == 4 and len(manifest["runs"]) == (10 if world == 256 else 2)
        preview = run_spec(Path(manifest["runs"][0]), None, None, dry_run=True)
        assert len(preview["nodes"]) == world//8 and preview["environment"]["LAUNCH_BACKEND"] == "torchrun"
        fingerprints = {}
        for _, spec in manifest_runs(manifest):
            validate_document("spec", spec)
            assert spec["contract"]["mtbf_s"] == list(actual_intervals(world))
            normalized = dict(spec, output_dir="/weak-scaling-fingerprint/" + spec["run_id"])
            del normalized["config_id"]
            # Check the two new settings separately, then compare every
            # pre-existing workload/config field to the original golden digest.
            assert normalized.pop("index_cache_policy") == "require"
            assert normalized.pop("overlap_grad_reduce") is False
            fingerprints[spec["run_id"]] = [spec["workload_id"], digest(normalized)]
            if spec["model_name"] != "8b":
                assert world == 256
                continue
            assert (spec["model"]["tp"], spec["model"]["pp"], spec["gbs"], spec["recompute"]) == (4, 4, world, False)
            assert spec["faults"] == ([] if spec["case_id"] == "no_fault" else
                                     [dict(event_id=0, iteration=2, inject_step=3, kill_ranks=[13])])
            local = synthetic(spec, spec["method"])
            write_json(Path(spec["output_dir"]) / "measurements/measurements.json", local)
            if spec["method"] == "soft":
                for method in ("chameleon", "resihp", "ckpt_restart"):
                    external = synthetic(spec, method)
                    if method == "resihp":
                        external["applicable_intervals_s"] = list(actual_intervals(world))
                        if spec["faults"]:
                            weak = [dict(event_id=i, kill_ranks=[r]) for i, r in enumerate(fault_ranks(world))]
                            primary = synthetic_rank_policy(weak, world)
                            if world == 256:
                                legacy = synthetic_rank_policy(spec["contract"]["continuous_trace"], world)
                                external["continuous_policies"] = {p["trace_hash"]: p for p in (primary, legacy)}
                                primary = legacy
                            external["continuous_policy"] = primary
                    record = root / f"synthetic-{method}-{spec['case_id']}.json"
                    write_json(record, external)
                    run("import-measurements", "--input", record, "--manifest", path)
                    if world == 32 and method == "chameleon" and spec["case_id"] == "single_gpu":
                        run("import-measurements", "--input", record, "--manifest", path)
                        write_json(record, dict(external, applicable_intervals_s=[4800]))
                        assert "duplicate" in run("import-measurements", "--input", record, "--manifest", path, fails=True)
                        write_json(record, dict(external, applicable_intervals_s=[600]))
                        assert run("import-measurements", "--input", record, "--manifest", path, fails=True)
                        write_json(record, external)
        if world == 256:
            assert digest(fingerprints) == "1a95ced1fa012a06ff9135d79cc8654b930c8af406799462a78ee4027b81110a"
    combined = tmp_path / "combined"
    run("simulate", *paths, "--output-dir", combined)
    before = read_json(combined / "simulation/results.json")
    run("report", *paths, "--output-dir", combined)
    assert read_json(combined / "simulation/results.json") == before
    validate_document("measurements", read_json(combined / "measurements.json"))
    with (combined / "simulation/weak_scaling.csv").open(encoding="utf8", newline="") as f:
        table = list(csv.DictReader(f))
    assert {(int(r["world_size"]), int(r["reference_mtbf_s"]), r["baseline"]) for r in table} == {
        (n, d, b) for n in WORLD_SIZES for d in INTERVALS for b in BASELINES}
    assert len(table) == 72 and len(before["rows"]) == 96
    for r in table:
        n, d = int(r["world_size"]), int(r["reference_mtbf_s"])
        assert int(r["total_time_s"]) == 8*d and int(r["interval_s"]) == d*256//n
        if d != 1800:
            assert r["soft_status"] != "ok" and r["soft_recovery_wall_s"] == ""
            continue
        assert float(r["soft_recovery_wall_s"]) == 12*n//32
        assert float(r["soft_over_baseline_ettr"]) == pytest.approx(float(r["soft_ettr"]) / float(r["baseline_ettr"]))
        assert float(r["soft_over_baseline_effective_tokens_per_s"]) == pytest.approx(
            float(r["soft_effective_tokens_per_s"]) / float(r["baseline_effective_tokens_per_s"]))
    for r in before["rows"]:
        n, delta = r["world_size"], r["interval_s"]
        assert r["fault_ranks"] == fault_ranks(n) and r["fault_ranks"][0] == 13
        assert len(set(r["fault_ranks"])) == r["fault_count"] == n//32
        for j, event in enumerate(r["events"]):
            assert event["time_s"] == (j+0.5)*delta and event["alive_gpus"] == n-j-1
        if n == 256 and r["method"] == "ckpt_restart":
            assert any(e["outcome"] == "idle_target" and e["recovery_wall_s"] == 0 for e in r["events"])
    for metric in ("ettr", "effective_tokens_per_s"):
        assert (combined / f"figures/weak_scaling_{metric}.png").read_bytes().startswith(b"\x89PNG")
        assert (combined / f"figures/weak_scaling_{metric}.pdf").read_bytes().startswith(b"%PDF")


def synthetic_rank_policy(trace, world):
    active = set(range(world))
    after = []
    for event in trace:
        active.difference_update(event["kill_ranks"])
        after.append(sorted(active))
    return dict(rule="rank_trace", trace_hash=digest(trace), active_after=after)


def test_trace_binding_and_legacy_contract(tmp_path):
    specs = [s for _, s in manifest_runs(read_json(generate(tmp_path, 64, 1, ATOMIC, methods=("soft",))))]
    ref, atom = (synthetic(s, "resihp") for s in specs)
    spec = specs[1]
    legacy = spec["contract"]["continuous_trace"]
    weak = [dict(event_id=i, kill_ranks=[r]) for i, r in enumerate(fault_ranks(64))]
    four, two = (synthetic_rank_policy(trace, 64) for trace in (legacy, weak))
    two["active_after"][1].remove(0)
    atom.update(continuous_policy=four, continuous_policies={digest(weak): two})
    validate_document("measurements", atom)
    assert continuous(spec, atom, ref)["recoveries"][-1]["active_ranks"] == four["active_after"][-1]
    assert continuous(spec, atom, ref, weak)["recoveries"][-1]["active_ranks"] == two["active_after"][-1]
    for bad in (dict(two, active_after=four["active_after"]), dict(two, trace_hash=digest(legacy))):
        with pytest.raises(ValueError, match="fingerprint|length"):
            validate_document("measurements", dict(atom, continuous_policies={digest(weak):bad}))
    old = dict(spec, contract=dict(spec["contract"], mtbf_s=list(INTERVALS)))
    old["workload_id"] = digest(old["contract"])
    old["config_id"] = digest({k:v for k,v in old.items() if k != "config_id"})
    validate_document("spec", old)
