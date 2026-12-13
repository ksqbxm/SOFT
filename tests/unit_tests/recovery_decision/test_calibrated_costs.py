"""CPU priors derived from the T1–T5 handoff; this is not a measured library."""

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from megatron.core.nonuniform_parallel_layout import (NonuniformParallelLayout,
                                                      ParameterSemanticId)
from megatron.core.nonuniform_parallel_migration import ParameterSpec
from megatron.core.recovery_decision.compiler import decide
from megatron.core.recovery_decision.model_shape import (
    QWEN3_8B_SHAPE, replica_stage_memory_estimator)
from megatron.core.recovery_decision.objective import ExponentialHazard
from megatron.core.recovery_decision.rmodel import (BwTrack, RModel,
                                                    segment_bytes, t_tr_cut)
from megatron.core.recovery_decision.search import SearchConfig

from experiments.e2e_eval.config import MODELS, layout
from hcu_megatron.features_manager.nonuniform.nonuniform_recovery_engine import (
    _apply_calibration_overrides, _cold_start_stack)
from scripts.sweep_recovery_mtti import read_candidates, sweep


def fixture_decision(mtti=1800, *, universe=None, head_layers=1.5, tp_efficiency=None, boundary_ms=None, hbm_gib=64):
    fixture = json.loads((Path(__file__).parent / "fixtures" / "t1_t5_8b.json").read_text(encoding="utf-8"))
    for fit in fixture["compute"].values():
        for width in fit["theta_us_per_layer"]:
            fit["theta_us_per_layer"][width] /= (tp_efficiency or {}).get(int(width), 1.0)
            fit["delta_L_us"][width] = head_layers * fit["theta_us_per_layer"][width]
    args = SimpleNamespace(
        hidden_size=4096, num_attention_heads=32, num_query_groups=8, ffn_hidden_size=12288,
        padded_vocab_size=152064, kv_channels=128, global_batch_size=32, micro_batch_size=1,
        seq_length=2048, recovery_mtti_seconds=mtti, bf16=True,
    )
    stack, _ = _apply_calibration_overrides(_cold_start_stack(args, survivors=31), fixture)
    source = NonuniformParallelLayout.from_dict(layout(MODELS["8b"], 32))
    if boundary_ms is not None:
        # Replace the complete directional boundary cost (leader and fan-out)
        # with the requested fixed cost for this synthetic sensitivity experiment.
        stack.qmodel.link_latency_us = stack.qmodel.inter_node_link_latency_us = boundary_ms * 1000
        stack.qmodel.boundary_transport = None
    shape = stack.workload.model_shape
    # Compress the decoder's sharded weights to one representative tensor
    # per layer for CPU search; the fixture is intentionally topology-shaped.
    schema = {
        ParameterSemanticId(component, None, "weight"): ParameterSpec(0, 1, (152064, 4096))
        for component in ("embedding", "output")
    }
    for layer in range(36):
        semantic = ParameterSemanticId("decoder", layer, f"layers.{layer}.weight")
        schema[semantic] = ParameterSpec(0, 1, (int(shape.decoder_params_per_layer),))
    return decide(
        source=source, failed_ranks={13}, param_schema=schema, model_dims=stack.model_dims,
        gbs=32, mbs=1, qmodel=stack.qmodel, rmodel=stack.rmodel, hazard=stack.hazard,
        legal_tps=stack.legal_tps, bw_lb=stack.bw_lb, materialize_plan=False,
        stage_memory_bytes=replica_stage_memory_estimator(
            shape, 36, source=source, resident_fraction=fixture["memory"]["resident_fraction"]
        ),
        hbm_bytes_per_gpu=hbm_gib * 2**30, config=SearchConfig(budget_ms=2000, calibration="fixture:T1-T5"),
        universe=universe,
    )


def test_r_reduced_segments_price_all_strides_and_state_kinds():
    segment = SimpleNamespace(
        semantic_id=1, source_rank=0, target_rank=8, source_class="donor",
        partition_dim=0, partition_stride=2, logical_shape=(8, 4), reduced_axis_length=3,
    )
    plan = SimpleNamespace(segments=[segment])
    assert segment_bytes(segment) == 3 * 4 * 2 * 14
    assert t_tr_cut(plan, BwTrack(1e9, "fixture", inter_node_bytes_per_s=2e8), {1: 5}) == pytest.approx(
        3 * 4 * 2 * 14 * 5 / 2e8
    )


def test_calibrated_fixture_selects_largest_logged_j():
    decision = fixture_decision()
    records = decision.outcome.candidates
    assert len(records) >= 2
    for row in records:
        assert row["J"] == pytest.approx(row["Q"] * ExponentialHazard(rate=1 / row["MTTI"]).h(row["R"]))
        assert row["predicted_step_s"] == pytest.approx(32 / row["Q"])
        assert row["predicted_peak_bytes"] > 0
        assert sum(row["microbatches"]) == 32
        assert row["calibration"] == "fixture:T1-T5"
    assert decision.new_layout.to_dict() == max(records, key=lambda row: row["J"])["layout"]


def test_live_search_flips_at_analytic_mtti_and_log_replay_agrees(tmp_path):
    rows = fixture_decision().outcome.candidates
    # Starting at Δ -> 0, the first crossing with a faster layout is on
    # the upper envelope of log(Q) - R/Δ, not just an arbitrary pair.
    cheap = min(rows, key=lambda r: (r["R"], -r["Q"]))
    crossings = [
        ((row["R"] - cheap["R"]) / math.log(row["Q"] / cheap["Q"]), row)
        for row in rows if row["Q"] > cheap["Q"] and row["R"] > cheap["R"]
    ]
    crossing, fast = min(crossings, key=lambda pair: pair[0])
    log = tmp_path / "rank0.log"
    log.write_text(
        "".join("[rank0] " + json.dumps(dict(row, event="recovery_candidate")) + "\n" for row in rows)
        + '{"event": "recovery_search"}\n', encoding="utf-8",
    )
    batches = read_candidates(log)
    for mtti, expected in ((0.99 * crossing, cheap), (1.01 * crossing, fast)):
        direct = fixture_decision(mtti)
        assert direct.new_layout.to_dict() == expected["layout"]
        replay, = sweep(batches[0][0], 32, [mtti * 32 / 256], search_truncated=batches[0][1])
        assert replay["layout"] == direct.new_layout.to_dict()
        assert replay["J"] == pytest.approx(direct.outcome.best.j)


@pytest.mark.parametrize("reference_d", [600, 1800, 7200])
def test_live_8b_fixture_at_reference_intervals(reference_d):
    mtti = reference_d * 256 / 32
    decision = fixture_decision(mtti)
    rows = decision.outcome.candidates
    actual = max(rows, key=lambda row: row["J"])
    assert actual["MTTI"] == pytest.approx(mtti)
    assert actual["kind"] == "replica_rearrange"
    assert actual["Q_components"]["cross_layout_sync_s"] > 0
    assert sum(actual["Q_components"].values()) == pytest.approx(actual["predicted_step_s"])
    assert actual["layout"] == decision.new_layout.to_dict()
    assert actual["J"] == pytest.approx(decision.outcome.best.j)


def test_group_cost_uses_runtime_namespaces_and_reuse_policy():
    source = NonuniformParallelLayout.from_dict(layout(MODELS["8b"], 32))
    one_size = {size: 0.025 for size in (1, 2, 4, 8, 16, 32)}
    rebuilt = RModel(0, 0, 0, group_create_s_by_size=one_size)
    reused = RModel(0, 0, 0, group_create_s_by_size=one_size, reuse_groups=True)
    assert rebuilt.group_cost(source, source) > 0
    assert reused.group_cost(source, source) == 0
    spec = source.to_dict()
    spec["replicas"][0]["stages"][2]["layers"][1] -= 1
    spec["replicas"][0]["stages"][3]["layers"][0] -= 1
    changed = NonuniformParallelLayout.from_dict(spec)
    assert 0 < reused.group_cost(source, changed) < rebuilt.group_cost(source, changed)


def test_old_state_residency_applies_only_to_rebuilding_replicas():
    source = NonuniformParallelLayout.from_dict(layout(MODELS["8b"], 32))
    spec = source.to_dict()
    spec["replicas"][0]["stages"][2]["layers"][1] -= 1
    spec["replicas"][0]["stages"][3]["layers"][0] -= 1
    target = NonuniformParallelLayout.from_dict(spec)
    plain = replica_stage_memory_estimator(QWEN3_8B_SHAPE, 36)
    resident = replica_stage_memory_estimator(QWEN3_8B_SHAPE, 36, source=source, resident_fraction=0.5)
    for index, replica in enumerate(target.replicas):
        first = replica.stages[0]
        extra = resident.for_replica_stage(first, replica) - plain.for_replica_stage(first, replica)
        old_params = first.num_layers * QWEN3_8B_SHAPE.decoder_params_per_layer + QWEN3_8B_SHAPE.embedding_params
        assert extra == pytest.approx(old_params * 18 / first.tp_size * 0.5 if index == 0 else 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensitivity", action="store_true", help="re-search the 32-card fixture for each coefficient")
    parser.add_argument("--hbm-gib", type=float, default=64, help="fixture per-card planning budget in GiB")
    options = parser.parse_args()
    if options.sensitivity:
        scenarios = [("reference", {})]
        scenarios += [(f"head={cost}", {"head_layers": cost}) for cost in (1., 1.5, 2.)]
        scenarios += [(f"TP{width} efficiency={rate}", {"tp_efficiency": {width: rate}})
                      for width in (1, 2, 8) for rate in (.85, 1.15)]
        # Convert a TP8 speedup relative to TP1 to the fixture's TP8 efficiency multiplier.
        for speedup in (3.7, 8.0):
            scenarios.append((f"TP8 speedup={speedup}", {"tp_efficiency": {8: speedup / (12000 / 2600)}}))
        scenarios += [(f"TP1={a},TP2={b}", {"tp_efficiency": {1: a, 2: b}})
                      for a in (.85, 1.15) for b in (.85, 1.15)]
        scenarios += [(f"boundary={ms}ms", {"boundary_ms": ms}) for ms in (0, 20, 50)]
        for label, coefficients in scenarios:
            result = fixture_decision(hbm_gib=options.hbm_gib, **coefficients).outcome
            if result.truncated:
                raise RuntimeError(f"{label}: incomplete fixture search")
            rows = sorted(result.candidates, key=lambda row: -row["J"])
            print(json.dumps(dict(scenario=label, candidates=rows)))
        raise SystemExit(0)
    outcome = fixture_decision(hbm_gib=options.hbm_gib).outcome
    for candidate in outcome.candidates:
        print(json.dumps(dict(candidate, event="recovery_candidate"), sort_keys=True))
    print(json.dumps(dict(event="recovery_search", truncated=outcome.truncated, evaluated=outcome.evaluated)))
