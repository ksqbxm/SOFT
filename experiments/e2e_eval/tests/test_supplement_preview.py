"""CPU checks for the single-event paper supplement."""

import math

import pytest

from experiments.e2e_eval import supplement_preview as sp


def test_nine_primary_cells_and_injection():
    primary = [c for c in sp.CASES if not c.name.startswith("alt-")]
    assert len(primary) == 9
    assert {c.name for c in primary} == {
        f"{kind}-{model}" for kind in ("tp", "pp", "dp") for model in ("8b", "14b", "32b")
    }
    for case in sp.CASES:
        src = sp._source(case)
        assert set(src.active_ranks) == set(range(case.world))
        assert src.total_num_microbatches == case.dp * 128
        assert sp.cp.minimum_copies(src, case.victims) == case.dp - 1
        for rep in src.replicas:
            assert rep.num_microbatches == 128
            assert len(rep.stages) == case.pp
            assert rep.stages[-1].layer_end == sp.cp.MODELS[case.model]["layers"]
            for s in rep.stages:
                assert len({r // 8 for r in s.tp_ranks}) == 1
        if case.tp == 2:
            assert case.victims == frozenset(src.replicas[0].stages[4].tp_ranks)
        if case.name == "tp-8b":
            assert [s.num_layers for s in src.replicas[0].stages] == [5] * 7 + [1]


def test_tp2_examples_preserve_survivors_and_layer_coverage():
    for case in sp.CASES:
        if not case.compare_pp:
            continue
        src = sp._source(case)
        for depth in (0, case.compare_pp):
            rows = sp._tp2_example(src, case.victims, depth)
            assert len(rows) == ((case.world - 2) // (2 * depth) if depth else case.dp)
            seen = []
            for rid, _, stages in rows:
                assert len(stages) == (depth or case.pp - int(rid == 0))
                assert [i for lo, hi, _, _ in stages for i in range(lo, hi)] == list(range(src.num_layers))
                for lo, hi, tp, group in stages:
                    assert tp == len(group) == 2
                    if case.model == "32b":
                        assert hi - lo <= 6
                    seen.extend(group)
            assert sorted(seen) == sorted(set(src.active_ranks) - case.victims)


def test_diagnostics_do_not_change_default_or_hide_costs(monkeypatch):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("NU_DISABLE_SPLIT_GROUP", "1")
    case = next(c for c in sp.CASES if c.name == "dp-8b")
    library = {"model_name": case.model}
    sync = {"model": case.model, "bandwidth_bytes_per_s": 20e9}
    report = sp.preview(case, library, sync)
    target = report["default"]
    assert target["proven_optimal"] and report["safe_headroom"]
    assert target["J"] == max(report[mode]["J"] for mode in ("keep_dp", "change_dp"))
    assert report["tp2_example"]["in_pool"] is False
    assert report["tp2_example"]["proof_scope"] == "single_layout"
    assert report["tp2_example"]["dp"] == 3
    assert report["keep_dp"]["dp"] == 2 and report["change_dp"]["dp"] != 2
    for mode in ("default", "change_dp", "keep_dp", "local_recut", "tp2_example"):
        row = report[mode]
        assert sum(row["microbatches"]) == 256
        assert len(row["idle"]) + row["active"] == 54
        assert not case.victims.intersection(row["transfer_ranks"])
        assert row["predicted_recovery_peak_bytes"] <= report["recovery_limit_bytes"]
        assert row["J"] == pytest.approx(row["Q"] * 2400 * math.exp(-row["R"] / 2400))
    with pytest.raises(ValueError, match="wrong calibration"):
        sp.preview(case, library, dict(sync, model="14b"))
