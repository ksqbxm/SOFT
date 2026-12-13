"""Online planner deadlines on the atomic256 topology, using CPU cost fixtures."""

import time

import pytest
from megatron.core.nonuniform_parallel_layout import (NonuniformParallelLayout,
                                                      ParameterSemanticId)
from megatron.core.nonuniform_parallel_migration import ParameterSpec
from megatron.core.recovery_decision.compiler import decide
from megatron.core.recovery_decision.constraints import (
    ALL_RANKS_PLACED, COVERAGE_GAP, ModelDims, RecoveryConstraintChecker)
from megatron.core.recovery_decision.model_shape import (
    qwen3_8b_shape, replica_stage_memory_estimator)
from megatron.core.recovery_decision.qmodel import WorkloadSpec
from megatron.core.recovery_decision.rmodel import BwTrack, RModel
from megatron.core.recovery_decision.search import SearchConfig
from megatron.core.recovery_decision.templates import (canonical_spec,
                                                       cost_repartitions,
                                                       shrink_idle)
from recovery_decision_test_utils import QWEN3_8B_DIMS, layout_from_spec
from test_search import make_search, make_stack

from experiments.e2e_eval import config


def _qwen_schema(preset, vocab):
    """Qwen tensor metadata only. No tensors are allocated for this benchmark."""
    hidden, ffn, kv = preset["hidden"], preset["ffn"], preset["kv"]
    head_size = preset["heads"] * kv
    layer_weights = {
        "input_layernorm": ParameterSpec(None, 1, (hidden,)),
        "pre_mlp_layernorm": ParameterSpec(None, 1, (hidden,)),
        "self_attention.linear_qkv": ParameterSpec(0, 1, (head_size + 2 * preset["groups"] * kv, hidden)),
        "self_attention.q_layernorm": ParameterSpec(None, 1, (kv,)),
        "self_attention.k_layernorm": ParameterSpec(None, 1, (kv,)),
        "self_attention.linear_proj": ParameterSpec(1, 1, (hidden, head_size)),
        "mlp.linear_fc1": ParameterSpec(0, 2, (2 * ffn, hidden)),
        "mlp.linear_fc2": ParameterSpec(1, 1, (hidden, ffn)),
    }
    schema = {
        ParameterSemanticId("embedding", None, "word_embeddings.weight"): ParameterSpec(0, 1, (vocab, hidden)),
        ParameterSemanticId("output", None, "weight"): ParameterSpec(0, 1, (vocab, hidden)),
        ParameterSemanticId("final_norm", None, "weight"): ParameterSpec(None, 1, (hidden,)),
    }
    for i in range(preset["layers"]):
        for name, spec in layer_weights.items():
            schema[ParameterSemanticId("decoder", i, f"layers.{i}.{name}.weight")] = spec
    return schema


@pytest.mark.parametrize("name,failed,budget_ms,max_seconds", [
    ("8b", {13}, 100, 0.2), ("14b", {12, 13}, 450, 1.0),
])
def test_online_atomic256_decision_deadline(name, failed, budget_ms, max_seconds):
    # Identical topology, dimensions, GBS, world and fault ranks to the atomic
    # launch. Service, group cost and bandwidth are synthetic timing fixtures.
    # Transfer schema has sharded, strided and replicated weights per layer.
    world = 256
    preset = config.model_preset(name, world, config.ATOMIC)
    layers = preset["layers"]
    dims = ModelDims(preset["hidden"], preset["heads"], preset["ffn"], preset["groups"], 152064)
    source = NonuniformParallelLayout.from_dict(config.layout(preset, world))
    batch = source.total_num_microbatches
    shape = qwen3_8b_shape(hidden_size=dims.hidden_size, num_attention_heads=dims.num_attention_heads,
                           ffn_hidden_size=dims.ffn_hidden_size, num_query_groups=dims.num_query_groups,
                           kv_channels=preset["kv"], recompute_full=name == "14b", sequence_parallel=True,
                           flash_attention=True)
    qmodel, _, hazard = make_stack(layers, batch, 1, dims,
                                    theta_us_per_layer={1: 6700, 2: 4100, 4: 2400, 8: 1600})
    qmodel.tau_fwd.delta_us[8] = 60
    qmodel.workload = WorkloadSpec(2048, 1, shape)
    # Training has already imported the runtime before calling the planner.
    from megatron.core.nonuniform_parallel import NonuniformParallelRuntime
    assert NonuniformParallelRuntime is not None
    schema = _qwen_schema(preset, dims.padded_vocab_size)
    estimator = replica_stage_memory_estimator(shape, layers, source=source, resident_fraction=1.)
    track = BwTrack(per_gpu_bytes_per_s=12e9, name="timing fixture")
    model = RModel(w_const_s=.3, rho_overlap=0, z_i_s=0, group_create_s_by_size={2: .02, 8: .06},
                   recovery_step_s=5.9, transfer_track=track)
    start = time.perf_counter()
    decision = decide(source=source, failed_ranks=failed, param_schema=schema, model_dims=dims,
                      gbs=batch, mbs=1, qmodel=qmodel, rmodel=model, hazard=hazard,
                      bw_lb=track, legal_tps=(1, 2, 4, 8), stage_memory_bytes=estimator,
                      hbm_bytes_per_gpu=64 * 1024**3, materialize_plan=False,
                      config=SearchConfig(budget_ms=budget_ms, calibration="synthetic timing fixture"))
    elapsed = time.perf_counter() - start
    assert elapsed <= max_seconds, (elapsed, decision.outcome)
    assert decision.ok
    out = decision.outcome
    assert out.candidates and out.best.j == max(c["J"] for c in out.candidates)
    for record in out.candidates:
        assert record["predicted_peak_bytes"] <= 64 * 1024**3
        assert record["predicted_step_s"] == pytest.approx(batch / record["Q"])
        assert sum(record["microbatches"]) == batch
    print(f"{name}@256: {elapsed:.4f}s; evaluated={out.evaluated} truncated={out.truncated}"
          f" remaining={out.remaining_classes}")


def test_idle_coverage_and_locality_are_per_candidate():
    source = layout_from_spec([
        (0, 2, [(0, 4, 2, [0, 1])]), (1, 2, [(0, 4, 2, [8, 9])]),
    ])
    checker = RecoveryConstraintChecker(source=source, failed_ranks={0}, model_dims=QWEN3_8B_DIMS,
                                       global_batch_size=4, micro_batch_size=1)
    lost_slice = layout_from_spec([(0, 4, [(0, 4, 2, [1, 9])])])
    assert COVERAGE_GAP in checker.check(lost_slice).violation_codes
    assert "CROSS_NODE_TP" in checker.check(lost_slice).violation_codes
    store_idle = layout_from_spec([(0, 4, [(0, 4, 2, [8, 9])])])
    assert ALL_RANKS_PLACED in checker.check(store_idle).violation_codes


def test_idle_tp_shrink_and_endpoint_orders():
    source = NonuniformParallelLayout.from_dict(config.layout(config.model_preset("8b", 32, config.ATOMIC), 32))
    failed = frozenset({13})
    shrunk, = shrink_idle(source, failed, (1, 2, 4, 8), 8)
    repaired = layout_from_spec(shrunk)
    assert set(source.active_ranks) - set(repaired.active_ranks) == {13, 15}
    assert [s.tp_size for s in repaired.replicas[0].stages] == [4, 4, 4, 2]
    candidates = list(cost_repartitions(source, failed, (1, 2, 4), 8,
                       lambda n, tp, first, last: (n + 1.5 * last) / tp, lambda: False))
    assert any(spec[0][2][-1][2] > spec[0][2][0][2] for spec in candidates)
    assert all(spec == canonical_spec(spec) for spec in candidates)


def test_idle_survivors_cannot_donate():
    source = layout_from_spec([
        (0, 4, [(0, 4, 4, [0, 1, 2, 3])]), (1, 4, [(0, 4, 4, [8, 9, 10, 11])]),
    ])
    failed = frozenset({9})
    candidate, = shrink_idle(source, failed, (1, 2, 4), 8)
    search = make_search(source, failed, 4)
    result = search.evaluate(candidate)
    assert result is not None
    assert set(source.active_ranks) - set(result.layout.active_ranks) == {9, 11}
    assert {seg.source_rank for seg in result.migration_plan.segments}.isdisjoint({9, 11})
    assert result.recovery_microbatches == result.microbatches
    assert sum(result.recovery_microbatches) == 8 and len(result.recovery_microbatches) == 2
