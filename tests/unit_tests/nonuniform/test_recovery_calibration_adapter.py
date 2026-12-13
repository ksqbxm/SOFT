# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""CPU tests for the calibration-library consumer seam of the recovery engine.

The adapter loads ``calibration_<model>_<hw>.json`` at fault time and applies
its sections over the analytic cold-start stack. These tests pin the three
behaviors the design depends on: absent fields keep priors (empty library is
an identity), fitted values only override the tp entries they actually
measured (per-tp mixed provenance, §3-3), and the library filename is a pure
function of the architecture/workload fingerprint both the offline builder
and this adapter compute.
"""

from types import SimpleNamespace

import pytest

from hcu_megatron.features_manager.nonuniform.nonuniform_recovery_engine import (
    _apply_calibration_overrides, _cold_start_stack, _model_fingerprint,
    calibration_library_path_for_args)


def _args(**overrides):
    base = dict(
        num_layers=8,
        hidden_size=2048,
        ffn_hidden_size=8192,
        num_attention_heads=32,
        num_query_groups=8,
        padded_vocab_size=1000,
        seq_length=2048,
        decoder_seq_length=None,
        micro_batch_size=1,
        global_batch_size=64,
        recovery_calibration_root="exp/calibration",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_library_path_is_fingerprint_keyed():
    same = calibration_library_path_for_args(_args())
    assert same == calibration_library_path_for_args(_args())
    # Any architecture or workload dim shift must move the filename.
    assert calibration_library_path_for_args(_args(hidden_size=4096)) != same
    assert calibration_library_path_for_args(_args(seq_length=4096)) != same
    assert calibration_library_path_for_args(_args(micro_batch_size=2)) != same
    assert calibration_library_path_for_args(
        _args(recovery_calibration_root="other")) != same


def test_model_fingerprint_ignores_non_architecture_fields():
    assert _model_fingerprint(_args()) == _model_fingerprint(
        _args(seq_length=999, global_batch_size=32))


def test_empty_library_is_identity():
    stack = _cold_start_stack(_args(), survivors=8)
    calibrated, provenance = _apply_calibration_overrides(stack, {})
    assert set(provenance.values()) == {"cold-start"}
    assert calibrated.qmodel.tau_fwd.theta_us_per_layer == (
        stack.qmodel.tau_fwd.theta_us_per_layer)
    assert calibrated.qmodel.t_residual_s == stack.qmodel.t_residual_s
    assert calibrated.rmodel.w_const_s == stack.rmodel.w_const_s
    assert calibrated.bw_lb is stack.bw_lb


def test_overrides_apply_with_per_tp_fallback():
    stack = _cold_start_stack(_args(), survivors=8)
    prior_theta_tp1 = stack.qmodel.tau_fwd.theta_us_per_layer[1]
    lib = {
        "compute": {
            # Fit measured tp=2 only; tp=1 must keep its analytic prior.
            "fwd": {
                "theta_us_per_layer": {"2": 5.0},
                "delta_us": {"2": 7.0},
                "delta_F_us": 11.0,
                "delta_L_us": 13.0,
            },
        },
        "pipeline": {"t_residual_us": 9000.0},
        "comm": {"p2p_idle_bytes_per_s": 20.0e9},
        "recovery": {"w_const_s": 0.05, "z_i_s": 0.01, "rho_overlap": 1.5},
    }
    calibrated, provenance = _apply_calibration_overrides(stack, lib)
    assert set(provenance.values()) == {"library"}

    qm = calibrated.qmodel
    assert qm.tau_fwd.theta_us_per_layer[2] == pytest.approx(5.0)
    assert qm.tau_fwd.delta_us[2] == pytest.approx(7.0)
    assert qm.tau_fwd.delta_F_us == pytest.approx(11.0)
    assert qm.tau_fwd.delta_L_us == pytest.approx(13.0)
    # Unmeasured tp keeps the prior.
    assert qm.tau_fwd.theta_us_per_layer[1] == pytest.approx(prior_theta_tp1)
    # No bwd fit -> the bwd tau object is unchanged.
    assert qm.tau_bwd is stack.qmodel.tau_bwd
    # us -> s conversion for the residual prior.
    assert qm.t_residual_s == pytest.approx(9000.0 * 1e-6)

    assert calibrated.bw_lb.per_gpu_bytes_per_s == pytest.approx(20.0e9)
    assert calibrated.bw_lb.name == "idle"

    assert calibrated.rmodel.w_const_s == pytest.approx(0.05)
    assert calibrated.rmodel.z_i_s == pytest.approx(0.01)
    # Out-of-range rho_overlap clamps into the admissible band.
    assert calibrated.rmodel.rho_overlap == pytest.approx(1.0)

    # Source stack untouched (frozen dataclass semantics survive).
    assert stack.qmodel.tau_fwd.theta_us_per_layer[2] != 5.0
    assert stack.bw_lb.name == "spec"
    assert stack.rmodel.w_const_s == 0.0


def test_old_holdout_residual_is_cleared_after_payload_cost_is_added():
    stack = _cold_start_stack(_args(), survivors=8)
    pipeline = {"accounted_ratio_median": 0.8, "t_residual_us": 20_000}
    old, _ = _apply_calibration_overrides(stack, {"pipeline": pipeline})
    assert old.qmodel.t_residual_s == stack.qmodel.t_residual_s
    pipeline["boundary_transport_accounted"] = True
    previous, _ = _apply_calibration_overrides(stack, {"pipeline": pipeline})
    assert previous.qmodel.t_residual_s == stack.qmodel.t_residual_s
    pipeline["gradient_sync_accounted"] = True
    old_schedule, _ = _apply_calibration_overrides(stack, {"pipeline": pipeline})
    assert old_schedule.qmodel.t_residual_s == stack.qmodel.t_residual_s
    pipeline["rendezvous_accounted"] = True
    rebuilt, _ = _apply_calibration_overrides(stack, {"pipeline": pipeline})
    assert rebuilt.qmodel.t_residual_s == pytest.approx(0.02)


def test_partial_sections_keep_their_priors():
    stack = _cold_start_stack(_args(), survivors=8)
    lib = {"compute": {"fwd": {"theta_us_per_layer": {"1": 3.0}}}}
    calibrated, provenance = _apply_calibration_overrides(stack, lib)
    assert provenance == {
        "compute": "library",
        "pipeline": "cold-start",
        "comm": "cold-start",
        "recovery": "cold-start",
    }
    assert calibrated.bw_lb is stack.bw_lb
    assert calibrated.rmodel == stack.rmodel
    assert calibrated.qmodel.tau_fwd.theta_us_per_layer[1] == pytest.approx(3.0)
    # Fitted delta absent -> delta table keeps priors for every tp.
    assert calibrated.qmodel.tau_fwd.delta_us == (
        stack.qmodel.tau_fwd.delta_us)


def test_eval_startup_requires_matching_library_and_mtti(tmp_path):
    import json
    from pathlib import Path

    from hcu_megatron.features_manager.nonuniform.nonuniform_recovery_engine import \
        validate_recovery_startup

    args = _args(recovery_calibration_root=str(tmp_path), recovery_calibration_mode="build")
    validate_recovery_startup(args)
    args.recovery_calibration_mode = "require"
    with pytest.raises(ValueError, match="mtti"):
        validate_recovery_startup(args)
    args.recovery_mtti_seconds = 14400
    with pytest.raises(ValueError, match="unavailable"):
        validate_recovery_startup(args)
    path = Path(calibration_library_path_for_args(args))
    data = dict(version=1, model_fingerprint=_model_fingerprint(args), hw_digest=path.stem.rsplit("_", 1)[1],
                compute={"fwd": {"theta_us_per_layer": {"4": 1}}, "bwd": {"theta_us_per_layer": {"4": 2}}}, pipeline={}, recovery={}, comm={}, bounds={})
    path.write_text(json.dumps(data))
    validate_recovery_startup(args)
    assert args.recovery_calibration_data == data
    path.write_text(json.dumps(dict(data, hw_digest="different")))
    with pytest.raises(ValueError, match="fingerprint"):
        validate_recovery_startup(args)


def test_planner_applies_tp_link_recovery_and_hazard_inputs():
    args = _args(kv_channels=128, recovery_mtti_seconds=7200)
    stack = _cold_start_stack(args, survivors=31)
    shape = stack.workload.model_shape
    h = args.hidden_size
    expected = 2 * h * (args.num_attention_heads + args.num_query_groups) * 128
    assert shape.decoder_params_per_layer == expected + 3 * h * args.ffn_hidden_size + 2 * h
    assert stack.hazard.rate == pytest.approx(1 / 7200)
    lib = {"compute": {"fwd": {"delta_L_us": {"2": 11.5}}},
           "comm": {"link_intra_us": 2, "link_inter_us": 7, "p2p_idle_bytes_per_s": 30e9,
                    "p2p_intra_bytes_per_s": 20e9, "p2p_inter_bytes_per_s": 5e9},
           "recovery": {"group_create_s_by_size": {"8": 0.2}, "recovery_step_s": 6}}
    fitted, _ = _apply_calibration_overrides(stack, lib)
    assert fitted.qmodel.grad_bytes_per_s == stack.qmodel.grad_bytes_per_s
    assert fitted.qmodel.tau_fwd.delta_L_us[2] == 11.5
    assert fitted.qmodel.tau_fwd.delta_L_us[1] == stack.qmodel.tau_fwd.delta_L_us[1]
    assert (fitted.qmodel.link_latency_us, fitted.qmodel.inter_node_link_latency_us) == (2, 7)
    assert fitted.rmodel.group_create_s_by_size == {8: 0.2}
    assert fitted.rmodel.recovery_step_s == 6
    assert fitted.rmodel.transfer_track.inter_node_bytes_per_s == 5e9
    with pytest.raises(ValueError, match="mtti"):
        _cold_start_stack(_args(recovery_calibration_mode="require"), survivors=31)


def test_size_specific_recovery_costs_do_not_leak_between_scales():
    stack = _cold_start_stack(_args(), survivors=31)
    library = {"recovery": {"w_const_s": 1.3, "world_size": 16, "world_connect_s_by_size": {"31": 2.5},
                            "recovery_step_s": 5.9, "recovery_step_world_size": 32}}
    fitted, sources = _apply_calibration_overrides(stack, library, world_size=32, survivor_count=31)
    assert (fitted.rmodel.w_const_s, fitted.rmodel.recovery_step_s) == (2.5, 5.9)
    assert sources["world"] == sources["recovery_step"] == "library"
    fitted, sources = _apply_calibration_overrides(stack, library, world_size=64, survivor_count=63)
    assert (fitted.rmodel.w_const_s, fitted.rmodel.recovery_step_s) == (0.0, None)
    assert sources["world"] == sources["recovery_step"] == "cold-start"
