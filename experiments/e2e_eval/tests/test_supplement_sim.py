"""CPU accounting and blind validation of the supplementary experiments."""

import json

import pytest

from experiments.e2e_eval.supplement_sim import (freeze, project,
                                                 simulate_pair,
                                                 validate_holdout)


def _sample():
    soft = dict(q0=20, q_post=25, prefix_s=2, r_wall_s=18, g_rec=100, aftershock_s=[5, 3], transfer_s=3)
    hot = dict(q0=25, q_post=20, prefix_s=1, r_wall_s=35, g_rec=100, aftershock_s=[5, 5], save_s=6, load_s=12)
    half = dict(hot, q_post=10, r_wall_s=40, aftershock_s=[10, 10])
    return dict(gbs=100, soft=soft, hot=hot, half=half)


def test_measured_prefix_and_aftershocks_counted_once():
    out = simulate_pair(_sample(), 1200)
    assert out["status"] == "ok"
    soft = out["soft"]
    assert soft["r_eq_s"] == 15 and soft["display_loss_s"] == 17
    assert soft["q_post_ratio"] == 1.25 and soft["display_q_post_ratio"] == 1
    assert soft["throughput"] == pytest.approx(25 * (1200 - 17) / 1200)
    assert out["hot"]["display_slowdown_s"] == 0
    assert out["speedup"]["hot"] == pytest.approx(soft["throughput"] / out["hot"]["throughput"])
    assert out["speedup"]["hot"] != pytest.approx(soft["retention"] / out["hot"]["retention"])


def test_checkpoint_integer_minimum_and_half_speed_only_on_remaining_time():
    half = simulate_pair(_sample(), 1200)["half"]
    available = 1200 - 31
    best, k = min((available * 6 / (i * 10 + 6) + (i - 1) * 5, i) for i in range(1, 117))
    assert half["period_steps"] == k
    assert half["rollback_steps"] == (k - 1) / 2 > 0
    assert half["write_s"] + half["rollback_s"] == pytest.approx(best)
    assert half["loss_s"] == pytest.approx(31 + best + (available - best) * .6)
    assert half["throughput"] == pytest.approx(half["retention"] * 25)


def test_missing_saves_or_overlapping_recovery_leave_gaps():
    data = _sample()
    data["hot"].pop("save_s")
    data["half"]["r_wall_s"] = 1190
    out = simulate_pair(data, 1200)
    assert out["soft"] and out["status"] == "unavailable"
    assert out["speedup"] == {"hot": None, "half": None}
    assert "save_s" in out["unavailable"]["hot"]
    assert "overlap" in out["unavailable"]["half"]
    short = _sample()
    short["half"]["save_s"] = 30
    assert "period" in simulate_pair(short, 61)["unavailable"]["half"]


def _preview(case, world=64):
    return dict(case=case, world=world, model=case.split("-")[1], dp=2, safe_headroom=True,
                Q0=20, mtti=2400, gbs=100, default=dict(dp=2, Q=25, R=14, R_components=dict(transfer_s=3)))


def _blind():
    anchors = {k: _sample() for k in ("tp-8b", "tp-14b", "pp-32b", "dp-14b")}
    plans = {k: _preview(k) for k in ("tp-8b", "tp-14b", "tp-32b", "pp-8b", "pp-14b")}
    plans.update({k: _preview(k, 56) for k in ("pp-32b", "dp-8b", "dp-14b")})
    plans["alt-32b-128-p16"] = _preview("alt-32b-128-p16", 128)
    return anchors, plans


def test_blind_sources_are_independent_and_unknown_scale_is_blank():
    anchors, plans = _blind()
    anchors["tp-8b"]["hot"]["load_s"] = 13
    anchors["tp-14b"]["hot"]["r_wall_s"] = 60
    plans["pp-8b"]["default"].update(R=17, R_components=dict(transfer_s=6))
    frozen = json.loads(json.dumps(freeze(anchors, plans)))
    blind = frozen["targets"]["pp-8b"]
    assert blind["sources"] == dict(model=["tp-8b"], scale=["tp-14b", "tp-8b"], mechanism=["pp-32b"])
    assert blind["inputs"]["soft"]["r_wall_s"] == pytest.approx(21)
    assert blind["inputs"]["hot"]["load_s"] == 13
    bounds = blind["sensitivity"]["hot"]
    assert bounds["lower"] < blind["simulation"]["speedup"]["hot"] < bounds["upper"]
    assert bounds["verdict"] == "insufficient_range"
    assert set(blind["sensitivity"]["single_source"]) == {"model", "mechanism"}
    result = validate_holdout(frozen, dict(_sample(), case="pp-8b"))
    assert result["passed"]
    published = project(frozen, result)
    assert "pp-8b" not in published
    assert published["tp-32b"]["status"] == "estimate"
    assert published["alt-32b-128-p16"]["status"] == "unavailable"
    anchors["pp-8b"] = _sample()
    with pytest.raises(ValueError, match="exclude PP"):
        freeze(anchors, plans)


def test_failing_or_altered_blind_data_never_releases_estimates():
    frozen = freeze(*_blind())
    data = _sample()
    data["soft"]["q_post"] = 10
    failed = validate_holdout(frozen, data)
    assert not failed["passed"]
    with pytest.raises(ValueError, match="failed"):
        project(frozen, failed)
    failed["passed"] = True
    with pytest.raises(ValueError, match="failed"):
        project(frozen, failed)
    frozen["targets"]["pp-14b"]["simulation"]["speedup"]["half"] = 1.7
    with pytest.raises(ValueError, match="changed"):
        validate_holdout(frozen, data)


def test_matching_scale_and_mechanism_required_for_dp_estimate():
    anchors, plans = _blind()
    anchors["alt-14b-128-t4"] = anchors.pop("dp-14b")
    for key in ("alt-14b-128-t4", "alt-8b-128-p16", "alt-32b-128-p16"):
        plans[key] = _preview(key, 128)
        plans[key]["default"]["dp"] = 3
    estimates = freeze(anchors, plans)["targets"]
    for k in ("alt-8b-128-p16", "alt-32b-128-p16"):
        assert estimates[k]["status"] == "estimate"
        assert estimates[k]["sources"]["mechanism"] == ["alt-14b-128-t4"]
        assert estimates[k]["sensitivity"]["half"]["lower"] is None
        assert estimates[k]["sensitivity"]["half"]["verdict"] == "insufficient_range"
    plans["alt-14b-128-t4"]["default"]["dp"] = 2
    assert freeze(anchors, plans)["targets"]["alt-32b-128-p16"]["status"] == "unavailable"


def test_four_complete_cases_required_to_freeze():
    anchors, plans = _blind()
    anchors.pop("tp-14b")
    with pytest.raises(ValueError, match="anchors"):
        freeze(anchors, plans)
    anchors["tp-14b"] = dict(_sample(), case="pp-8b")
    with pytest.raises(ValueError, match="incompatible"):
        freeze(anchors, plans)
    anchors["tp-14b"] = _sample()
    anchors["tp-14b"]["soft"]["transfer_s"] = None
    with pytest.raises(ValueError, match="transfer_s"):
        freeze(anchors, plans)
