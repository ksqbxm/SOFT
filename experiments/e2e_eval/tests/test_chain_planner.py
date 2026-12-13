"""CPU regressions for the two feasibility runs and T3 path accounting."""

from pathlib import Path

import pytest
from megatron.core.nonuniform_parallel_layout import ParameterSemanticId

from experiments.e2e_eval import chain_planner as cp
from experiments.e2e_eval.config import IMAGE, read_json, write_json
from experiments.e2e_eval.faults.gen_sequences import FROZEN, read_sequence


def test_initial_pp_and_32b_qwen_schema():
    for model, pp, dp, mb in (("14b", 4, 8, 16), ("32b", 4, 8, 16), ("32b", 8, 4, 32)):
        source = cp.initial_layout(model, pp)
        assert len(source.replicas) == dp
        assert all(rep.num_microbatches == mb and len(rep.stages) == pp for rep in source.replicas)
        assert len(source.active_ranks) == 256
        assert all(stage.tp_size == 8 for rep in source.replicas for stage in rep.stages)
    args = cp.model_args("32b", 600)
    schema = cp.parameter_schema(args)
    assert len(schema) == 64 * 8 + 3
    assert schema[ParameterSemanticId("decoder", 2, "self_attention.linear_proj.weight")].logical_shape == (5120, 8192)
    assert schema[ParameterSemanticId("decoder", 0, "mlp.linear_fc1.weight")].partition_stride == 2


def test_p3_uses_real_planner_and_prior(monkeypatch):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("NU_DISABLE_SPLIT_GROUP", "1")
    sequence = read_sequence(FROZEN / "A-11.json")
    sequence["events"] = sequence["events"][:3]
    path = cp.replay("32b", 4, sequence, 600, 30.6, {})
    assert path["calibration"] == "uncalibrated_prior"
    assert path["prediction_reliability"] == "unreliable_uncalibrated_32b"
    previous = set(range(256))
    for item in path["events"]:
        assert item["feasible"] and sum(item["microbatches"]) == 128
        assert set(item["active_ranks"]) <= previous - set(item["failed_ranks"])
        assert item["predicted_step_s"] == pytest.approx(128 / item["Q"])
        assert item["headroom_gib"] == pytest.approx(30.6 - item["predicted_peak_bytes"] / cp.GIB)
        assert item["headroom_gib"] >= 0
        assert item["Q_star"] == pytest.approx(item["J"] / 600)
        assert item["optimality_gap"] == pytest.approx(max(0., item["U"] / item["Q_star"] - 1))
        if item["status"] == "idle_only":
            assert item["proven_optimal"] is None and item["proof_scope"] == "no_decision"
        else:
            assert item["proof_scope"] == "template_pool" and item["proven_optimal"]
        if not previous.intersection(item["failed_ranks"]):
            assert item["status"] == "idle_only" and item["R"] == 0 and len(item["idle_victims"]) == 1
        previous = set(item["active_ranks"])


def test_budget_failure_is_terminal_and_diagnostic_has_no_effect():
    sequence = read_sequence(FROZEN / "A-11.json")
    path = cp.replay("32b", 4, sequence, 600, 1, {})
    first, *rest = path["events"]
    assert first["status"] == "memory_filtered" and first["feasible"] is False
    assert len(rest) == 31 and all(e["status"] == "not_run" for e in rest)
    assert all("layout" not in e for e in path["events"])
    summary = cp._summary(path, "bad.json", False)
    assert summary["first_failure"] == 1 and summary["runtime_blocked_events"] == [8]
    assert summary["gate_ok"] is False


def _library(root, monkeypatch):
    args = cp.model_args("14b", 600)
    args.recovery_calibration_root = str(root)
    hardware = {"HSA_OVERRIDE_GFX_VERSION": "", "DTK_VERSION": "test", "TORCH_COMPILE_DISABLE": "1"}
    for key, value in hardware.items():
        monkeypatch.setenv(key, value)
    file = Path(cp.engine.calibration_library_path_for_args(args))
    phase = {name: {str(w): 6000 / w for w in (1, 2, 4, 8)}
             for name in ("theta_us_per_layer", "delta_us", "delta_F_us", "delta_L_us")}
    data = dict(model_name="14b", image=IMAGE, version=1, hardware_env=hardware, hw_digest=file.stem.split("_")[-1],
                model_fingerprint=cp.engine._model_fingerprint(args), compute=dict(fwd=phase, bwd=phase),
                workload=dict(nodes=2, dp=1, global_batch_size=16, seq_length=2048, micro_batch_size=1,
                              overlap_grad_reduce=False, recompute_granularity="full"),
                comm=dict(boundary_payload_bytes=20 * 2**20, boundary_broadcast_us={"2": 3, "4": 5, "8": 8}),
                recovery={}, pipeline={}, bounds={}, provenance=dict(dp_gradient_sync="prior", cross_layout_sync="prior"))
    write_json(file, data)
    monkeypatch.setenv("DTK_VERSION", "cpu")
    return file


def test_model_and_hardware_mismatch(tmp_path, monkeypatch):
    file = _library(tmp_path, monkeypatch)
    data = cp.load_library(tmp_path)
    assert data == read_json(file)
    data["hardware_env"]["DTK_VERSION"] = "different"
    write_json(file, data)
    with pytest.raises(ValueError, match="fingerprint"):
        cp.load_library(file)
    data["hardware_env"]["DTK_VERSION"] = "test"
    data["compute"]["fwd"]["delta_us"].pop("8")
    write_json(file, data)
    with pytest.raises(ValueError, match="compute"):
        cp.load_library(file)
    with pytest.raises(ValueError):
        cp.replay("14b", 4, {}, 600, 30.6, {})


def test_t3_paths_and_node0_gate(tmp_path, monkeypatch):
    file = _library(tmp_path, monkeypatch)
    probe = tmp_path / "probe.json"
    receipt = dict(test="agent-survives-nonzero-worker-exit-v1", image=IMAGE, status="ok", agents=2,
                   workers_per_agent=8, excluded_rank=7, survivors=[i for i in range(16) if i != 7],
                   store_roundtrip=True, cleanup_verified=True, pid_gone=True, excluded_pid=123)
    write_json(probe, receipt)
    assert cp.checked_probe(probe)
    for change in (dict(cleanup_verified=False), dict(pid_gone=False), dict(excluded_pid=-1)):
        write_json(probe, dict(receipt, **change))
        with pytest.raises(ValueError, match="node 0"):
            cp.checked_probe(probe)
    monkeypatch.setattr(cp, "SEQUENCES", ("A-11",))
    monkeypatch.setattr(cp, "MTTIS", (300, 600))
    monkeypatch.setitem(cp.EXPECTED, "14b", (4, 4))
    trace = read_sequence(FROZEN / "A-11.json")
    monkeypatch.setattr(cp, "read_sequence", lambda path: dict(trace, events=trace["events"][:1]))
    out = tmp_path / "t3"
    summary = cp.run("14b", FROZEN, out, file)
    assert len(summary["paths"]) == 4 and summary["gate_ok"]
    diffs = read_json(out / "comparisons.json")
    assert len(diffs) == 4 and {d["kind"] for d in diffs} == {"budget", "mtti"}
    assert len((out / "events.csv").read_text().splitlines()) == 5
    with pytest.raises(FileExistsError):
        cp.run("14b", FROZEN, out, file)


def test_comparison_reports_direct_and_inherited_divergence():
    def path(budget, layout, q, headroom):
        return dict(budget_gib=budget, events=[
            dict(fault_index=i, failed_ranks=[i], feasible=True, layout=layout,
                 status="selected", headroom_gib=headroom, Q=q) for i in (1, 2)])
    a = path(30.6, "a", 100, 1)
    b = path(36, "b", 103, 4)
    result = cp.compare(a, b)
    assert result["first_fork"] == 1
    first, second = result["differences"]
    assert first["same_source_layout"] and first["other_exceeds_reference_budget"]
    assert first["delta_samples_s"] == 3 and first["delta_percent"] == pytest.approx(3)
    assert not second["same_source_layout"] and second["other_exceeds_reference_budget"] is None
    assert cp.compare(a, a) == {"first_fork": None, "differences": []}


def test_sync14_provenance_must_match_bandwidth_and_base(tmp_path, monkeypatch):
    file = _library(tmp_path, monkeypatch)
    data = read_json(file)
    base_digest = cp.digest(data)
    data["comm"]["gradient_bytes_per_s"] = 20e9
    write_json(file, data)
    with pytest.raises(ValueError, match="gradient sync"):
        cp.load_library(file)
    data["provenance"]["cross_layout_sync"] = "measured_14b_dp2"
    data["sync_probe"] = dict(model="14b", nodes=4, dp=2, global_batch_size=32,
                              fit="narrow", holdout="holdout", base_digest=base_digest,
                              gradient_bytes_per_s=20e9, control_exposed_s=.2,
                              fit_exposed_s=.35, holdout_exposed_s=.31)
    write_json(file, data)
    assert cp.load_library(file) == data
    data["comm"]["gradient_bytes_per_s"] = 1e12
    write_json(file, data)
    with pytest.raises(ValueError, match="gradient sync"):
        cp.load_library(file)
    data["comm"]["gradient_bytes_per_s"] = 20e9
    data["compute"]["fwd"]["theta_us_per_layer"]["8"] += 1
    write_json(file, data)
    with pytest.raises(ValueError, match="base calibration"):
        cp.load_library(file)
