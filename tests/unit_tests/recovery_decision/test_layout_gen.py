"""E1 grid layout generator tests (design doc §6 E1).

The generator's contract: every candidate it emits is a legal embeddable full
layout (structure by construction, divisibility/rank/microbatch/memory by
filter), the greedy cover actually covers every coverable grid point, mem-
infeasible points are reported (not silently dropped), output is
deterministic, and layouts round-trip through to_dict/from_dict.
"""

import pytest
from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout
from megatron.core.recovery_decision.layout_gen import (
    GRID_LAYER_CHOICES, StageGridPoint, enumerate_candidate_layouts,
    generate_e1_grid_layouts, grid_points)
from megatron.core.recovery_decision.model_shape import (QWEN3_8B_SHAPE,
                                                         ModelShape,
                                                         stage_memory_bytes,
                                                         stage_param_count)
from recovery_decision_test_utils import QWEN3_8B_DIMS, SMALL_DIMS

HBM_64GB = 64 * 2**30


class TestModelShape:
    def test_qwen3_8b_parameter_budget_close_to_doc_anchor(self):
        # Design doc anchor: 8.19B params (36L/h4096/ffn12288/32H/8KV/untied).
        total = (
            QWEN3_8B_SHAPE.decoder_params_per_layer * 36
            + QWEN3_8B_SHAPE.embedding_params
            + QWEN3_8B_SHAPE.output_params
            + QWEN3_8B_SHAPE.final_norm_params
        )
        assert 7.8e9 < total < 8.6e9

    def test_stage_param_count_roles(self):
        mid = stage_param_count(12, first=False, last=False, model=QWEN3_8B_SHAPE)
        first = stage_param_count(12, first=True, last=False, model=QWEN3_8B_SHAPE)
        last = stage_param_count(12, first=False, last=True, model=QWEN3_8B_SHAPE)
        assert first == mid + QWEN3_8B_SHAPE.embedding_params
        assert last == mid + QWEN3_8B_SHAPE.output_params + QWEN3_8B_SHAPE.final_norm_params

    def test_memory_scales_down_with_tp(self):
        mid = lambda tp: stage_memory_bytes(
            18, tp, first=False, last=False, model=QWEN3_8B_SHAPE
        )
        # Parameters and TP-sharded intermediates halve, while non-SP
        # activations keep a replicated 10 bytes per hidden unit per token.
        replicated = 18 * 2048 * QWEN3_8B_SHAPE.hidden_size * 10
        assert mid(1) - replicated == pytest.approx(2 * (mid(2) - replicated))


class TestGrid:
    def test_grid_contains_role_bits(self):
        points = grid_points(legal_tps=(1, 2, 4, 8))
        assert StageGridPoint(layers=18, tp=2, first=1, last=0) in points
        assert StageGridPoint(layers=36, tp=8, first=1, last=1) in points
        assert StageGridPoint(layers=4, tp=4, first=0, last=0) in points
        assert all(p.layers in GRID_LAYER_CHOICES for p in points)
        assert all(p.tp in (1, 2, 4, 8) for p in points)


class TestEnumeration:
    def test_every_candidate_is_legal(self):
        seen = set()
        for layout in enumerate_candidate_layouts(
            num_ranks=8,
            num_layers=36,
            model_dims=QWEN3_8B_DIMS,
            gbs=32,
            mbs=1,
            hbm_bytes=HBM_64GB,
            model_shape=QWEN3_8B_SHAPE,
        ):
            key = str(layout.to_dict())
            assert key not in seen
            seen.add(key)
            layout.validate_stage_local_model_dims(
                hidden_size=QWEN3_8B_DIMS.hidden_size,
                num_attention_heads=QWEN3_8B_DIMS.num_attention_heads,
                ffn_hidden_size=QWEN3_8B_DIMS.ffn_hidden_size,
                num_query_groups=QWEN3_8B_DIMS.num_query_groups,
                padded_vocab_size=QWEN3_8B_DIMS.padded_vocab_size,
            )
            assert layout.num_layers == 36
            placed = sorted(layout.active_ranks)
            assert placed == list(range(8))
            assert 1 * layout.total_num_microbatches == 32
            for replica in layout.replicas:
                assert replica.num_microbatches >= 1
                assert replica.stages[0].layer_start == 0
                assert replica.stages[-1].layer_end == 36

    def test_memory_infeasible_full_model_tp1_excluded(self):
        # A single tp1 stage holding all 36 layers needs far more than 64GB
        # (params+grads+optimizer at ~18 B/param planning factor).
        layouts = list(
            enumerate_candidate_layouts(
                num_ranks=8,
                num_layers=36,
                model_dims=QWEN3_8B_DIMS,
                gbs=32,
                mbs=1,
                hbm_bytes=HBM_64GB,
                model_shape=QWEN3_8B_SHAPE,
            )
        )
        for layout in layouts:
            for replica in layout.replicas:
                if len(replica.stages) == 1 and replica.stages[0].tp_size == 1:
                    assert replica.stages[0].num_layers < 36

    def test_at_least_one_pp1_tp8_layout_present(self):
        layouts = list(
            enumerate_candidate_layouts(
                num_ranks=8,
                num_layers=36,
                model_dims=QWEN3_8B_DIMS,
                gbs=32,
                mbs=1,
                hbm_bytes=HBM_64GB,
                model_shape=QWEN3_8B_SHAPE,
            )
        )
        assert any(
            len(replica.stages) == 1
            and replica.stages[0].tp_size == 8
            and len(layout.replicas) == 1
            for layout in layouts
            for replica in layout.replicas
        )


class TestGenerateE1:
    def test_cover_covers_every_coverable_point(self):
        result = generate_e1_grid_layouts(
            num_ranks=8,
            num_layers=36,
            model_dims=QWEN3_8B_DIMS,
            gbs=32,
            mbs=1,
            hbm_bytes=HBM_64GB,
            model_shape=QWEN3_8B_SHAPE,
        )
        all_points = grid_points(legal_tps=(1, 2, 4, 8))
        covered = set()
        for layout in result.fitting_layouts:
            for replica in layout.replicas:
                stages = replica.stages
                for idx, stage in enumerate(stages):
                    covered.add(
                        StageGridPoint(
                            layers=stage.num_layers,
                            tp=stage.tp_size,
                            first=int(idx == 0),
                            last=int(idx == len(stages) - 1),
                        )
                    )
        # Every grid point is either covered or explicitly reported uncovered,
        # and the memory-infeasible bucket is a subset of the uncovered set.
        assert covered | set(result.uncovered_points) == all_points
        assert set(result.mem_infeasible_points) <= set(result.uncovered_points)
        # Known memory-infeasible points at 64GB: full-model-width tp1/tp2
        # single stages and 18-layer tp1 stages.
        assert StageGridPoint(layers=36, tp=1, first=1, last=1) in result.mem_infeasible_points
        assert StageGridPoint(layers=36, tp=2, first=1, last=1) in result.mem_infeasible_points
        assert StageGridPoint(layers=18, tp=1, first=1, last=0) in result.mem_infeasible_points
        # Structurally unreachable: a 36-layer stage can never be middle/one-sided.
        assert StageGridPoint(layers=36, tp=8, first=1, last=0) in (
            result.uncovered_points - result.mem_infeasible_points
        )

    def test_deterministic(self):
        kwargs = dict(
            num_ranks=8,
            num_layers=36,
            model_dims=QWEN3_8B_DIMS,
            gbs=32,
            mbs=1,
            hbm_bytes=HBM_64GB,
            model_shape=QWEN3_8B_SHAPE,
        )
        first = generate_e1_grid_layouts(**kwargs)
        second = generate_e1_grid_layouts(**kwargs)
        assert [str(l.to_dict()) for l in first.fitting_layouts] == [
            str(l.to_dict()) for l in second.fitting_layouts
        ]
        assert first.num_calibration_layouts == second.num_calibration_layouts

    def test_yaml_round_trip(self):
        result = generate_e1_grid_layouts(
            num_ranks=8,
            num_layers=36,
            model_dims=QWEN3_8B_DIMS,
            gbs=32,
            mbs=1,
            hbm_bytes=HBM_64GB,
            model_shape=QWEN3_8B_SHAPE,
        )
        for layout in result.fitting_layouts[:3]:
            reborn = NonuniformParallelLayout.from_dict(layout.to_dict())
            assert reborn == layout

    def test_calibration_layouts_disjoint_from_fitting(self):
        result = generate_e1_grid_layouts(
            num_ranks=8,
            num_layers=36,
            model_dims=QWEN3_8B_DIMS,
            gbs=32,
            mbs=1,
            hbm_bytes=HBM_64GB,
            model_shape=QWEN3_8B_SHAPE,
        )
        fitting_keys = {str(l.to_dict()) for l in result.fitting_layouts}
        for layout in result.calibration_layouts:
            assert str(layout.to_dict()) not in fitting_keys

    def test_small_world_smoke(self):
        # A tiny world (2 ranks, 4 layers, small dims) keeps the enumeration
        # tractable for CI while exercising the same code path.
        result = generate_e1_grid_layouts(
            num_ranks=2,
            num_layers=4,
            model_dims=SMALL_DIMS,
            gbs=2,
            mbs=1,
            hbm_bytes=1 << 40,
            model_shape=ModelShape(
                decoder_params_per_layer=1e6,
                embedding_params=1e6,
                output_params=1e6,
                final_norm_params=1e3,
            ),
            layer_choices=(2, 4),
        )
        assert result.fitting_layouts
        assert result.mem_infeasible_points == frozenset()
