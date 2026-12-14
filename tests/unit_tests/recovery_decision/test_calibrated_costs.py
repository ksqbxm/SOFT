"""CPU priors derived from the T1–T5 handoff; this is not a measured library."""

import argparse
import json
import math
import tarfile
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import pytest
from experiments.e2e_eval.config import INTERVALS, MODELS, layout
from hcu_megatron.features_manager.nonuniform.nonuniform_recovery_engine import (
    _apply_calibration_overrides,
    _cold_start_stack,
)

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout, ParameterSemanticId
from megatron.core.nonuniform_parallel_migration import ParameterSpec
from megatron.core.recovery_decision.compiler import decide
from megatron.core.recovery_decision.model_shape import (
    QWEN3_8B_SHAPE,
    replica_stage_memory_estimator,
)
from megatron.core.recovery_decision.objective import ExponentialHazard
from megatron.core.recovery_decision.rmodel import BwTrack, RModel, segment_bytes, t_tr_cut
from megatron.core.recovery_decision.search import SearchConfig
from scripts.sweep_recovery_mtti import read_candidates, sweep

DEFAULT_MTTI = 1800 * 256 / 32


def fixture_stack(mtti, *, head_layers=1.5, tp_efficiency=None, timing_log_level=0):
    fixture = json.loads((Path(__file__).parent / "fixtures" / "t1_t5_8b.json").read_text(encoding="utf-8"))
    for fit in fixture["compute"].values():
        for width in fit["theta_us_per_layer"]:
            fit["theta_us_per_layer"][width] /= (tp_efficiency or {}).get(int(width), 1.0)
            fit["delta_L_us"][width] = head_layers * fit["theta_us_per_layer"][width]
    args = SimpleNamespace(
        hidden_size=4096, num_attention_heads=32, num_query_groups=8, ffn_hidden_size=12288,
        padded_vocab_size=152064, kv_channels=128, global_batch_size=32, micro_batch_size=1,
        seq_length=2048, recovery_mtti_seconds=mtti, bf16=True,
        timing_log_level=timing_log_level, overlap_grad_reduce=True, sequence_parallel=False,
    )
    stack, _ = _apply_calibration_overrides(_cold_start_stack(args, survivors=31), fixture)
    return stack, fixture


def fixture_schema(shape):
    # Compress the decoder's sharded weights to one representative tensor
    # per layer for CPU search; the fixture is intentionally topology-shaped.
    schema = {
        ParameterSemanticId(component, None, "weight"): ParameterSpec(0, 1, (152064, 4096))
        for component in ("embedding", "output")
    }
    for layer in range(36):
        semantic = ParameterSemanticId("decoder", layer, f"layers.{layer}.weight")
        schema[semantic] = ParameterSpec(0, 1, (int(shape.decoder_params_per_layer),))
    return schema


def fixture_decision(mtti=DEFAULT_MTTI, *, universe=None, head_layers=1.5, tp_efficiency=None,
                     boundary_ms=None, hbm_gib=36):
    stack, fixture = fixture_stack(mtti, head_layers=head_layers, tp_efficiency=tp_efficiency)
    source = NonuniformParallelLayout.from_dict(layout(MODELS["8b"], 32))
    if boundary_ms is not None:
        # Replace the complete directional boundary cost (leader and fan-out)
        # with the requested fixed cost for this synthetic sensitivity experiment.
        stack.qmodel.link_latency_us = stack.qmodel.inter_node_link_latency_us = boundary_ms * 1000
        stack.qmodel.boundary_transport = None
    shape = stack.workload.model_shape
    return decide(
        source=source, failed_ranks={13}, param_schema=fixture_schema(shape), model_dims=stack.model_dims,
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
        assert row["MTTI"] == 14400
        assert row["J"] == pytest.approx(row["Q"] * ExponentialHazard(rate=1 / row["MTTI"]).h(row["R"]))
        assert row["predicted_step_s"] == pytest.approx(32 / row["Q"])
        assert row["predicted_peak_bytes"] > 0
        assert sum(row["microbatches"]) == 32
        assert row["calibration"] == "fixture:T1-T5"
    assert decision.new_layout.to_dict() == max(records, key=lambda row: row["J"])["layout"]


def test_live_search_flips_at_analytic_mtti_and_log_replay_agrees(tmp_path):
    # At the deployment MTTI the bound can prune the cheapest layouts.
    # Collect the whole fixture before replaying at other MTTIs.
    outcome = fixture_decision(mtti=1.).outcome
    assert outcome.stop_reason == "exhausted" and outcome.evaluated == outcome.generated
    rows = outcome.candidates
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


@pytest.mark.parametrize("reference_d", INTERVALS)
def test_live_8b_fixture_at_reference_intervals(reference_d):
    mtti = reference_d * 256 / 32
    decision = fixture_decision(mtti)
    rows = decision.outcome.candidates
    actual = max(rows, key=lambda row: row["J"])
    assert actual["MTTI"] == pytest.approx(mtti)
    assert actual["Q"] == pytest.approx(max(row["Q"] for row in rows))
    assert actual["kind"] == "cost_repartition"
    assert actual["predicted_peak_bytes"] <= 36 * 0.85 * 2**30
    # The TP2 tail is hidden by the rest of backward on this layout.
    assert [s["tp_size"] for s in actual["layout"]["replicas"][0]["stages"]] == [4, 4, 4, 2]
    assert actual["Q_components"]["cross_layout_sync_s"] == 0
    assert any(row["Q_components"]["cross_layout_sync_s"] > 0 for row in rows)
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
    plain = replica_stage_memory_estimator(QWEN3_8B_SHAPE, 36, source=source, resident_fraction=0.0)
    resident = replica_stage_memory_estimator(QWEN3_8B_SHAPE, 36, source=source, resident_fraction=0.5)
    for index, replica in enumerate(target.replicas):
        first = replica.stages[0]
        extra = resident.for_replica_stage(first, replica) - plain.for_replica_stage(first, replica)
        old_params = first.num_layers * QWEN3_8B_SHAPE.decoder_params_per_layer + QWEN3_8B_SHAPE.embedding_params
        assert extra == pytest.approx(old_params * 18 / first.tp_size * 0.5 if index == 0 else 0)


def b7_holdout(path, *, mtti):
    """Replay frozen B7 and B4 layouts even if the memory filter now rejects them."""
    with tarfile.open(path) as bundle:
        root = "b7/soft-8b-single_gpu-r0/measurements/"
        spec = json.load(bundle.extractfile("b7/configs/soft-8b-single_gpu-r0/spec.json"))
        measured = json.load(bundle.extractfile(root + "measurements.json"))
        stage = measured["stages"][1]
        window = stage["window_iterations"]
        if (measured["status"] != "ok" or spec["model_name"] != "8b" or spec["world_size"] != 32
                or spec["recovery_mtti_seconds"] != spec["reference_mtti_s"] * 256 / 32
                or spec["gbs"] != 32 or spec["env"].get("NU_B7_REPLAY_RANK13") != "1"
                or measured["recoveries"][0]["failed_ranks"] != [13] or not window):
            raise ValueError("expected successful 32-card B7 rank-13 capture")
        rows = [json.loads(line) for line in bundle.extractfile(root + "events.jsonl")]
        duration = []
        commits = []
        for i in window:
            for kind in ("step_end", "commit"):
                events = [e for e in rows if e["event"] == kind and e["iteration"] == i]
                if len(events) != 31 or {e["rank"] for e in events} != set(range(32)) - {13}:
                    raise ValueError(f"incomplete {kind} at step {i}")
                if kind == "step_end":
                    duration.append(max(e["duration_s"] for e in events))
                else:
                    commits.append(max(e["wall_ns"] for e in events))

        source = NonuniformParallelLayout.from_dict(layout(MODELS["8b"], 32))
        layouts = {}
        for label, widths, ends in (
            ("b7", [2] * 7 + [1], [5, 10, 15, 20, 25, 30, 35, 36]),
            ("b4", [4, 4, 4, 2, 1], [10, 20, 30, 34, 36]),
        ):
            target = source.to_dict()
            target["replicas"][0]["num_microbatches"] = 15
            target["replicas"][1]["num_microbatches"] = 17
            stages = []
            ranks = [r for r in range(16) if r != 13]
            start = 0
            for tp, end in zip(widths, ends):
                stages.append(dict(layers=[start, end], tp_size=tp, ranks=ranks[:tp]))
                start = end
                ranks = ranks[tp:]
            target["replicas"][0]["stages"] = stages
            layouts[label] = NonuniformParallelLayout.from_dict(target)

        for replica in layouts["b7"].replicas:
            for stage_spec in replica.stages:
                for rank in stage_spec.tp_ranks:
                    profile = bundle.extractfile(root + f"nu_profile_rank{rank}.jsonl")
                    observed = [r for r in map(json.loads, profile) if r["kind"] == "step" and r["iter"] + 1 in window]
                    if (sorted(r["iter"] + 1 for r in observed) != window or any(
                        (r["rank"], r["num_microbatches"], r["tp"], r["layer_start"], r["layer_end"])
                        != (rank, replica.num_microbatches, stage_spec.tp_size, stage_spec.layer_start, stage_spec.layer_end)
                        for r in observed
                    )):
                        raise ValueError(f"unexpected B7 layout on rank {rank}")

    # Both stacks use identical, pre-existing fixture coefficients. B7 is
    # only used to verify the binding and form the denominator of each error.
    result = dict(window=window, measured_step_s=stage["t_s"], step_end_mean_s=mean(duration),
                  commit_span_s=(commits[-1] - commits[0]) * 1e-9, measured_q=32 / stage["t_s"])
    for mode, level in (("unprofiled", 0), ("timed", 2)):
        stack, fixture = fixture_stack(mtti, timing_log_level=level)
        memory = replica_stage_memory_estimator(
            stack.workload.model_shape, 36, source=source, resident_fraction=fixture["memory"]["resident_fraction"]
        )
        result[mode] = {}
        for name, target in layouts.items():
            step = stack.qmodel.t_hat(target)
            peak = max(memory.for_replica_stage(s, r) for r in target.replicas for s in r.stages)
            result[mode][name] = dict(step_s=step, q=32 / step, components=stack.qmodel.step_components(target),
                                      peak_gib=peak / 2**30, relative_q_error=stage["t_s"]/step-1 if name == "b7" else None)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensitivity", action="store_true", help="re-search the 32-card fixture for each coefficient")
    parser.add_argument("--hbm-gib", type=float, default=36, help="fixture per-card planning budget in GiB")
    parser.add_argument("--reference-mtti-seconds", type=float, default=1800)
    parser.add_argument("--b7-holdout", type=Path, help="B7 archive, scored without refitting")
    options = parser.parse_args()
    mtti = options.reference_mtti_seconds * 256 / 32
    if options.b7_holdout:
        print(json.dumps(b7_holdout(options.b7_holdout, mtti=mtti), indent=2))
        raise SystemExit(0)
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
            result = fixture_decision(mtti, hbm_gib=options.hbm_gib, **coefficients).outcome
            if result.truncated:
                raise RuntimeError(f"{label}: incomplete fixture search")
            rows = sorted(result.candidates, key=lambda row: -row["J"])
            print(json.dumps(dict(scenario=label, candidates=rows)))
        raise SystemExit(0)
    outcome = fixture_decision(mtti, hbm_gib=options.hbm_gib).outcome
    for candidate in outcome.candidates:
        print(json.dumps(dict(candidate, event="recovery_candidate"), sort_keys=True))
    print(json.dumps(dict(event="recovery_search", truncated=outcome.truncated, evaluated=outcome.evaluated)))
