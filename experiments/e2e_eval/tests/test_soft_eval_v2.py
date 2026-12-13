"""CPU checks for the evaluation protocol and historical phase accounting."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atomic_projection import continuous
from baseline_contract import initial_layout_issue
from config import (ATOMIC, CALIBRATION_ROOT, contract, digest, generate,
                    read_json, train_argv, validate_spec, validate_train_argv)
from parse_logs import soft_phase_account
from simulate import simulate


def test_runtime_contract_and_diagnostic_gate(tmp_path, monkeypatch):
    monkeypatch.setenv("NU_RECOVERY_WAVE_MB", "7")
    manifest = read_json(generate(tmp_path / "formal", 32, 1, ATOMIC, models=("8b",)))
    assert len(manifest["runs"]) == 2
    config = Path(manifest["runs"][1])
    spec = read_json(config)
    ranges = [[0, 10], [10, 20], [20, 30], [30, 36]]
    assert spec["initial_layer_ranges"] == ranges
    assert all([s["layers"] for s in r["stages"]] == ranges
               for r in read_json(config.with_name("layout.json"))["replicas"])
    assert spec["env"]["NU_RECOVERY_WAVE_MB"] == "64"
    assert spec["env"]["NU_RECOVERY_SYNC_WAVES"] == "0"
    assert spec["env"]["TORCH_COMPILE_DISABLE"] == spec["env"]["NU_DISABLE_SPLIT_GROUP"] == "1"
    assert spec["reference_mtti_s"] == 1800 and spec["recovery_mtti_seconds"] == 14400
    assert spec["contract"]["steady_window"] == [[], [5, 6, 7]]
    old = dict(spec, initial_layer_ranges=[[0, 9], [9, 18], [18, 27], [27, 36]])
    assert digest(contract(old)) == spec["workload_id"]
    assert digest({k: v for k, v in old.items() if k != "config_id"}) != spec["config_id"]
    assert initial_layout_issue({}, spec) == "initial_layout_undeclared"
    assert initial_layout_issue(old, spec) == "initial_layout_mismatch"
    assert not initial_layout_issue(spec, spec)
    argv = train_argv(spec, config.parent, tmp_path)
    assert str(CALIBRATION_ROOT) in argv and "--disable-jit-fuser" not in argv
    assert spec["index_cache_policy"] == "require"
    assert argv[argv.index("--data-cache-path") + 1] == "/public/home/qianyj1/harry/lxh/e2e_runs/data_cache"
    with pytest.raises(ValueError, match="shared GPTDataset"):
        validate_train_argv(spec, argv + ["--data-cache-path=/tmp/private"])
    with pytest.raises(ValueError, match="explicit smoke"):
        validate_spec(dict(spec, index_cache_policy="build"))
    for extra in ("--profile", "--timing-log-level=2", "--nonuniform-parallel-profile-timers",
                  "--recovery-calibration-mode=build", "--disable-jit-fuser"):
        with pytest.raises(ValueError):
            validate_train_argv(spec, [*argv, extra])
    for key, value in (("diagnostic", True), ("recovery_calibration_mode", "build"), ("recovery_mtti_seconds", None)):
        with pytest.raises(ValueError):
            validate_spec(dict(spec, **{key: value}))
    diag = read_json(generate(tmp_path / "diagnostic", 32, 1, "smoke", models=("8b",),
                              cases=("no_fault",), calibration_mode="build", diagnostic=True))
    spec = read_json(diag["runs"][0])
    args = train_argv(spec, tmp_path, tmp_path)
    assert "--nonuniform-parallel-profile-timers" in args and "build" in args


@pytest.mark.parametrize("mode", ["formal", ATOMIC])
def test_formal_grad_overlap_policy_and_history(tmp_path, mode):
    manifest = read_json(generate(tmp_path, 64, 1, mode, models=("8b",),
                                  cases=("no_fault", "single_gpu"), methods=("soft", "ckpt_restart")))
    for filename in manifest["runs"]:
        spec = read_json(filename)
        assert spec["overlap_grad_reduce"] is False
        args = train_argv(spec, Path(filename).parent, tmp_path)
        assert "--overlap-grad-reduce" not in args
        option = "--nonuniform-overlap-grad-reduce"
        if spec["method"] == "soft":
            index = args.index(option)
            assert args[index:index+2] == [option, "off"]
            for value in ([], [option, "on"], [option + "=on"], [option, "off", option, "off"]):
                with pytest.raises(ValueError, match="overlap"):
                    validate_train_argv(spec, args[:index] + value + args[index+2:])
        else:
            assert option not in args
        for extra in ("--overlap-grad-reduce", "--overlap-grad-reduce=true", option + "=on"):
            with pytest.raises(ValueError, match="overlap"):
                validate_train_argv(spec, args + [extra])
        with pytest.raises(ValueError, match="overlap"):
            validate_spec(dict(spec, overlap_grad_reduce=True))
        legacy = dict(spec)
        del legacy["overlap_grad_reduce"]
        legacy["config_id"] = digest({k: v for k, v in legacy.items() if k != "config_id"})
        validate_spec(legacy, historical=True)
        assert "overlap_grad_reduce" not in legacy and legacy["config_id"] != spec["config_id"]
        assert contract(legacy) == spec["contract"]
        with pytest.raises(ValueError, match="regenerate"):
            train_argv(legacy, Path(filename).parent, tmp_path)


def test_formal_comparison_defaults_to_off(tmp_path):
    manifest = read_json(generate(tmp_path, 32, 1, ATOMIC, models=("8b",), cases=("single_gpu",),
                                  comparison_library=tmp_path))
    spec = read_json(manifest["runs"][0])
    assert spec["comparison_overlap"] == "off"
    with pytest.raises(ValueError, match="overlap"):
        validate_spec(dict(spec, comparison_overlap="on"))
    legacy = dict(spec, comparison_overlap="on")
    del legacy["overlap_grad_reduce"]
    validate_spec(legacy, historical=True)
    assert legacy["comparison_overlap"] == "on"


def test_historical_compile_switch(tmp_path):
    manifest = read_json(generate(tmp_path, 32, 1, ATOMIC, models=("8b",)))
    spec = read_json(manifest["runs"][1])
    spec.pop("reference_mtti_s")
    validate_spec(spec, historical=True)
    del spec["env"]["TORCH_COMPILE_DISABLE"]
    validate_spec(spec, historical=True)
    spec["env"]["TORCH_COMPILE_DISABLE"] = "0"
    with pytest.raises(ValueError, match="environment"):
        validate_spec(spec, historical=True)


def test_overlapping_timestamped_phases_cannot_stack():
    start = dict(attempt=0, rank=0, clock_id="same", iteration=2, monotonic_ns=0)
    events = [dict(start, event="training_groups_end", monotonic_ns=3_000_000_000, duration_s=2),
              dict(start, event="transfer_end", monotonic_ns=4_000_000_000, duration_s=2)]
    rec = dict(wall_s=5, decision_s=None)
    assert not soft_phase_account(rec, start, events, {}, [])


def test_measured_first_ordinary_commit_counted_once():
    from test_e2e_eval import measured

    m = measured()
    m["recoveries"][0]["first_ordinary_step_s"] = 100.0
    for horizon, batches in ((11, 0), (12, 1), (111, 1), (112, 2), (114, 3)):
        row = simulate(m, horizon, False)
        assert row["samples_per_s"] == batches * 128 / horizon
    m["recovery_mtti_seconds"] = 1800
    assert simulate(m, 600)["status"] == "missing_D_measurement"


def test_idle_survivor_replayed_from_observed_decision():
    trace = [dict(event_id=0, kill_ranks=[13])]
    stage = dict(t_s=2)
    spec = dict(world_size=32, model_name="8b", contract=dict(continuous_trace=trace))
    active = [r for r in range(32) if r not in (13, 15)]
    atom = dict(method="soft", recoveries=[dict(failed_ranks=[13], active_ranks=active, idle_ranks=[15])],
                stages=[stage, stage])
    result = continuous(spec, atom, atom)
    assert result["recoveries"][0]["active_ranks"] == active

def test_diagnostic_pin_in_worker_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("NU_B7_REPLAY_RANK13", "1")
    manifest = read_json(generate(tmp_path / "b7", 32, 1, "smoke", models=("8b",), cases=("single_gpu",),
                                  diagnostic=True, calibration_mode="build"))
    spec = read_json(Path(manifest["runs"][0]))
    assert spec["env"]["NU_B7_REPLAY_RANK13"] == "1"
    validate_spec(spec)
    with pytest.raises(ValueError):
        validate_spec(dict(spec, diagnostic=False))
