# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""CPU-only unit tests for nonuniform parallel migration planner (Part 1)."""

from types import SimpleNamespace

import pytest
from megatron.core.nonuniform_parallel import (NonuniformParallelLayout,
                                               ParameterSemanticId)
from megatron.core.nonuniform_parallel_layout import rebuild_target_replica_ids
from megatron.core.nonuniform_parallel_migration import (DONOR, INTRA_REPLICA,
                                                         SELF, ParameterSpec,
                                                         ShardSegment,
                                                         build_migration_plan)
from megatron.core.nonuniform_parallel_recovery_stub import StubRecoveryEngine


def _make_layout(replicas_spec):
    """Helper to build NonuniformParallelLayout from a compact spec."""
    replicas = []
    for replica_id, (num_microbatches, stages_spec) in enumerate(replicas_spec):
        stages = []
        for stage_id, (layer_start, layer_end, tp_size, ranks) in enumerate(stages_spec):
            stages.append({"layers": [layer_start, layer_end], "tp_size": tp_size, "ranks": ranks})
        replicas.append({"num_microbatches": num_microbatches, "stages": stages})
    return NonuniformParallelLayout.from_dict({"version": 2, "replicas": replicas})


def _emb_semantic():
    return ParameterSemanticId("embedding", None, "word_embeddings.weight")


def _decoder_semantic(layer_id):
    return ParameterSemanticId("decoder", layer_id, "self_attention.linear_qkv.weight")


def _norm_semantic():
    return ParameterSemanticId("final_norm", None, "weight")


def _output_semantic():
    return ParameterSemanticId("output", None, "weight")


class TestParameterSpec:
    def test_replicated_parameter_must_have_stride_1(self):
        with pytest.raises(ValueError, match="replicated.*stride"):
            ParameterSpec(partition_dim=None, partition_stride=2, logical_shape=(128,))

    def test_partition_dim_out_of_range(self):
        with pytest.raises(ValueError, match="out of range"):
            ParameterSpec(partition_dim=3, partition_stride=1, logical_shape=(128, 256))

    def test_axis_not_divisible_by_stride(self):
        with pytest.raises(ValueError, match="not divisible by partition_stride"):
            ParameterSpec(partition_dim=0, partition_stride=3, logical_shape=(128, 256))

    def test_reduced_axis_length_partitioned(self):
        spec = ParameterSpec(partition_dim=0, partition_stride=3, logical_shape=(1536, 512))
        assert spec.reduced_axis_length == 1536 // 3

    def test_reduced_axis_length_replicated(self):
        spec = ParameterSpec(partition_dim=None, partition_stride=1, logical_shape=(128,))
        assert spec.reduced_axis_length == 1


class TestIdentityMigration:
    """Test old == new: every rank self-sources its own bytes."""

    def test_no_change_still_emits_self_segments(self):
        layout = _make_layout(
            [
                (8, [(0, 4, 2, [0, 1]), (4, 8, 2, [2, 3])]),
                (5, [(0, 4, 2, [4, 5]), (4, 8, 2, [6, 7])]),
            ]
        )
        schema = {
            _emb_semantic(): ParameterSpec(None, 1, (128,)),
            _decoder_semantic(0): ParameterSpec(0, 1, (1024, 512)),
            _decoder_semantic(5): ParameterSpec(0, 1, (1024, 512)),
            _norm_semantic(): ParameterSpec(None, 1, (128,)),
        }

        plan = build_migration_plan(layout, layout, schema, failed_ranks=set())

        # Every target must have self segments for semantics it owns
        for rank in layout.active_ranks:
            segments = plan.segments_for_target(rank)
            # Each rank owns some subset of the schema based on its stage
            assert len(segments) > 0
            for segment in segments:
                assert segment.source_rank == rank
                assert segment.target_rank == rank
                assert segment.source_class == SELF

        assert len(plan.source_pairs) == 0  # no cross-rank communication

        # Verify total coverage: all semantics covered by all replicas
        all_semantics = set()
        for segment in plan.segments:
            all_semantics.add(segment.semantic_id)
        assert all_semantics == set(schema.keys())


class TestTPDegreeChange:
    """Test the supported TP shrink direction."""

    def test_tp4_to_tp2_merges_shards(self):
        old = _make_layout([(8, [(0, 4, 4, [0, 1, 2, 3])])])
        new = _make_layout([(8, [(0, 4, 2, [0, 1])])])
        schema = {_decoder_semantic(0): ParameterSpec(0, 1, (1024, 512))}

        plan = build_migration_plan(old, new, schema)

        # rank 0 (new tp_rank=0/2) should get from old ranks 0 and 2
        # Old TP4: [0:256] [256:512] [512:768] [768:1024]
        #          rank0   rank1     rank2     rank3
        # New TP2: [0:512]         [512:1024]
        #          rank0            rank1
        # rank 0 needs [0:512] which comes from old rank 0 [0:256] and old rank 2 [512:768]
        # But our merge logic may combine adjacent ranges from different sources
        seg0 = [s for s in plan.segments_for_target(0) if s.semantic_id == _decoder_semantic(0)]
        # Check that the total coverage is correct
        assert sum(s.reduced_axis_length for s in seg0) == 512
        # Check that it includes data from old rank 0
        assert any(s.source_rank == 0 and s.source_class == SELF for s in seg0)
        # And from the old TP4 range that maps to new rank 0
        sources = {s.source_rank for s in seg0}
        # New rank 0 covers [0:512], which in old TP4 is ranks 0 and 1
        assert 0 in sources  # definitely rank 0
        # May be rank 1 or rank 2 depending on the merge, just check coverage
        assert seg0[0].reduced_axis_offset == 0


class TestStageMigration:
    """Test stage parameter migration: old {s0:L0-3, s1:L4-7} → new {s0:L0-5, s1:L6-7}."""

    def test_layer_moves_across_stages(self):
        old = _make_layout([(8, [(0, 4, 1, [0]), (4, 8, 1, [1])])])
        new = _make_layout([(8, [(0, 6, 1, [0]), (6, 8, 1, [1])])])
        schema = {
            _decoder_semantic(3): ParameterSpec(0, 1, (1024, 512)),
            _decoder_semantic(5): ParameterSpec(0, 1, (1024, 512)),
        }

        plan = build_migration_plan(old, new, schema)

        # layer 3 stays in stage 0 (rank 0)
        seg3 = [s for s in plan.segments_for_target(0) if s.semantic_id == _decoder_semantic(3)]
        assert len(seg3) == 1
        assert seg3[0].source_rank == 0
        assert seg3[0].source_class == SELF

        # layer 5 moves from old stage 1 (rank 1) to new stage 0 (rank 0)
        seg5 = [s for s in plan.segments_for_target(0) if s.semantic_id == _decoder_semantic(5)]
        assert len(seg5) == 1
        assert seg5[0].source_rank == 1
        assert seg5[0].source_class == INTRA_REPLICA

    def test_pp_degree_decreases_2_to_1(self):
        """Test PP2 → PP1: merge two stages into one."""
        old = _make_layout([(8, [(0, 4, 2, [0, 1]), (4, 8, 2, [2, 3])])])  # 2 stages
        new = _make_layout([(8, [(0, 8, 2, [0, 1])])])  # 1 stage
        schema = {
            _decoder_semantic(2): ParameterSpec(0, 1, (1024, 512)),  # old stage 0
            _decoder_semantic(6): ParameterSpec(0, 1, (1024, 512)),  # old stage 1
            _norm_semantic(): ParameterSpec(None, 1, (128,)),  # moves from stage 1 to stage 0
        }

        plan = build_migration_plan(old, new, schema)

        # New rank 0 (stage 0, tp_rank 0/2) gets:
        # - layer 2 from old rank 0 (self, same stage)
        # - layer 6 from old rank 2 (donor: rank 2 leaves the layout, so it is
        #   not a replica-mate of any new-layout rank)
        # - norm from old rank 2 (donor: was in old stage 1, also leaving)
        seg0 = plan.segments_for_target(0)
        assert len(seg0) == 3

        seg2 = [s for s in seg0 if s.semantic_id == _decoder_semantic(2)]
        assert len(seg2) == 1
        assert seg2[0].source_rank == 0
        assert seg2[0].source_class == SELF

        seg6 = [s for s in seg0 if s.semantic_id == _decoder_semantic(6)]
        assert len(seg6) == 1
        assert seg6[0].source_rank == 2
        assert seg6[0].source_class == DONOR

        seg_norm = [s for s in seg0 if s.semantic_id == _norm_semantic()]
        assert len(seg_norm) == 1
        assert seg_norm[0].source_rank == 2  # was in old stage 1
        assert seg_norm[0].source_class == DONOR


class TestBoundaryMisalignment:
    """Test old/new boundary misalignment: old [0,4,8], new [0,6,8]."""

    def test_boundaries_differ_but_coverage_exact(self):
        old = _make_layout([(8, [(0, 4, 1, [0]), (4, 8, 1, [1])])])
        new = _make_layout([(8, [(0, 6, 1, [0]), (6, 8, 1, [1])])])
        schema = {_decoder_semantic(i): ParameterSpec(0, 1, (1024, 512)) for i in range(8)}

        plan = build_migration_plan(old, new, schema)

        # rank 0 (new stage 0, layers 0-5) should get:
        # - layers 0-3 from old rank 0 (self)
        # - layers 4-5 from old rank 1 (intra-replica)
        seg0 = plan.segments_for_target(0)
        assert len(seg0) == 6
        self_count = sum(1 for s in seg0 if s.source_class == SELF)
        intra_count = sum(1 for s in seg0 if s.source_class == INTRA_REPLICA)
        assert self_count == 4  # layers 0-3
        assert intra_count == 2  # layers 4-5


class TestDonorSingleFailure:
    """Test donor: single rank failure, donor only covers lost bytes."""

    def test_tp2_one_rank_fails_donor_fills_gap(self):
        old = _make_layout([(8, [(0, 4, 2, [0, 1])]), (5, [(0, 4, 2, [2, 3])])])
        new = _make_layout(
            [(8, [(0, 4, 1, [0])]), (5, [(0, 4, 2, [2, 3])])]  # rank 1 failed, stage now TP1
        )
        schema = {_decoder_semantic(0): ParameterSpec(0, 1, (1024, 512))}
        failed = {1}

        plan = build_migration_plan(old, new, schema, failed_ranks=failed)

        # replica 0, rank 0: should get self + donor (from replica 1)
        seg0 = [s for s in plan.segments_for_target(0) if s.semantic_id == _decoder_semantic(0)]
        assert len(seg0) == 2
        assert seg0[0].source_rank == 0
        assert seg0[0].source_class == SELF
        assert seg0[1].source_rank in {2, 3}
        assert seg0[1].source_class == DONOR
        # donor segment covers the half that rank 1 owned
        assert seg0[1].reduced_axis_length == 1024 // 2


class TestDonorTpSize1Failure:
    """Test donor: tp_size == 1, unique owner fails, entire parameter from donor."""

    def test_single_owner_fails_entire_param_from_donor(self):
        old = _make_layout(
            [(8, [(0, 2, 1, [0]), (2, 4, 1, [1])]), (5, [(0, 2, 1, [2]), (2, 4, 1, [3])])]
        )
        new = _make_layout([(8, [(0, 4, 1, [1])]), (5, [(0, 2, 1, [2]), (2, 4, 1, [3])])])
        schema = {_decoder_semantic(0): ParameterSpec(0, 1, (1024, 512))}
        failed = {0}

        plan = build_migration_plan(old, new, schema, failed_ranks=failed)

        segments = [s for s in plan.segments_for_target(1) if s.semantic_id == _decoder_semantic(0)]
        assert len(segments) == 1
        assert segments[0].source_rank == 2
        assert segments[0].source_class == DONOR
        assert segments[0].reduced_axis_length == 1024


class TestDonorReplicatedParameter:
    """Test donor: replicated parameter (norm/bias), unique owner fails."""

    def test_replicated_param_unique_owner_fails_donor_covers(self):
        old = _make_layout(
            [(8, [(0, 2, 1, [0]), (2, 4, 1, [1])]), (5, [(0, 2, 1, [2]), (2, 4, 1, [3])])]
        )
        new = _make_layout([(8, [(0, 4, 1, [1])]), (5, [(0, 2, 1, [2]), (2, 4, 1, [3])])])
        schema = {_emb_semantic(): ParameterSpec(None, 1, (128,))}
        failed = {0}

        plan = build_migration_plan(old, new, schema, failed_ranks=failed)

        segments = [s for s in plan.segments_for_target(1) if s.semantic_id == _emb_semantic()]
        assert len(segments) == 1
        assert segments[0].source_rank == 2
        assert segments[0].source_class == DONOR
        assert segments[0].partition_dim is None
        assert segments[0].reduced_axis_length == 1  # degenerate axis


class TestPartitionStrideCrossStage:
    """Test partition_stride > 1 crossed with stage migration."""

    def test_stride2_with_stage_migration(self):
        old = _make_layout([(8, [(0, 2, 2, [0, 1]), (2, 4, 2, [2, 3])])])
        new = _make_layout([(8, [(0, 3, 2, [0, 1]), (3, 4, 2, [2, 3])])])
        schema = {_decoder_semantic(1): ParameterSpec(0, 2, (1536, 512))}  # stride=2

        plan = build_migration_plan(old, new, schema)

        # layer 1 stays in stage 0, self-sourced
        seg0 = [s for s in plan.segments_for_target(0) if s.semantic_id == _decoder_semantic(1)]
        assert len(seg0) == 1
        assert seg0[0].source_class == SELF
        # reduced axis is 1536 // 2 = 768, each TP rank owns 768 // 2 = 384
        assert seg0[0].reduced_axis_length == 768 // 2


class TestPartitionStrideCrossDonor:
    """Test partition_stride > 1 crossed with donor."""

    def test_stride3_with_donor(self):
        old = _make_layout([(8, [(0, 4, 3, [0, 1, 2])]), (5, [(0, 4, 3, [3, 4, 5])])])
        new = _make_layout([(8, [(0, 4, 2, [0, 2])]), (5, [(0, 4, 3, [3, 4, 5])])])  # rank 1 failed
        schema = {_decoder_semantic(0): ParameterSpec(0, 3, (1536, 512))}  # stride=3
        failed = {1}

        plan = build_migration_plan(old, new, schema, failed_ranks=failed)

        # replica 0, rank 0: self + donor
        seg0 = [s for s in plan.segments_for_target(0) if s.semantic_id == _decoder_semantic(0)]
        # rank 0 was old tp_rank 0/3, now is tp_rank 0/2
        # reduced axis is 1536 // 3 = 512
        # old: each rank owned 512 // 3 ≈ 170.67 (uneven split)
        # new: each rank owns 512 // 2 = 256
        assert any(s.source_class == SELF for s in seg0)
        assert any(s.source_class == DONOR for s in seg0)


class TestMultiDimensionalParameter:
    """Test 2D parameters with different partition dims."""

    def test_2d_param_partition_dim_0(self):
        old = _make_layout([(8, [(0, 4, 2, [0, 1])])])
        new = _make_layout([(8, [(0, 4, 2, [0, 1])])])
        schema = {_decoder_semantic(0): ParameterSpec(0, 1, (1024, 512))}  # partition along dim 0

        plan = build_migration_plan(old, new, schema)

        seg = plan.segments_for_target(0)[0]
        assert seg.logical_shape == (1024, 512)
        assert seg.partition_dim == 0
        assert seg.reduced_axis_length == 1024 // 2

    def test_2d_param_partition_dim_1(self):
        old = _make_layout([(8, [(0, 4, 2, [0, 1])])])
        new = _make_layout([(8, [(0, 4, 2, [0, 1])])])
        schema = {_decoder_semantic(0): ParameterSpec(1, 1, (1024, 512))}  # partition along dim 1

        plan = build_migration_plan(old, new, schema)

        seg = plan.segments_for_target(0)[0]
        assert seg.logical_shape == (1024, 512)
        assert seg.partition_dim == 1
        assert seg.reduced_axis_length == 512 // 2


class TestErrorPaths:
    """Test error detection and rejection."""

    def test_num_layers_mismatch(self):
        old = _make_layout([(8, [(0, 4, 1, [0])])])
        new = _make_layout([(8, [(0, 8, 1, [0])])])
        schema = {_decoder_semantic(0): ParameterSpec(0, 1, (1024, 512))}

        with pytest.raises(ValueError, match="num_layers changed"):
            build_migration_plan(old, new, schema)

    def test_failed_rank_in_new_layout(self):
        old = _make_layout([(8, [(0, 4, 2, [0, 1])])])
        new = _make_layout([(8, [(0, 4, 2, [0, 1])])])
        schema = {_decoder_semantic(0): ParameterSpec(0, 1, (1024, 512))}
        failed = {1}

        with pytest.raises(ValueError, match="failed ranks.*must not appear"):
            build_migration_plan(old, new, schema, failed_ranks=failed)

    def test_no_source_no_donor_coverage(self):
        old = _make_layout([(8, [(0, 2, 1, [0]), (2, 4, 1, [1])])])
        new = _make_layout([(8, [(0, 4, 1, [1])])])
        schema = {_decoder_semantic(0): ParameterSpec(0, 1, (1024, 512))}
        failed = {0}

        with pytest.raises(ValueError, match="no surviving source or donor"):
            build_migration_plan(old, new, schema, failed_ranks=failed)


class TestCoverageInvariants:
    """Test coverage invariants: exact once, no gaps, no overlaps."""

    def test_every_target_range_covered_exactly_once(self):
        old = _make_layout([(8, [(0, 4, 2, [0, 1])]), (5, [(0, 4, 2, [2, 3])])])
        new = _make_layout([(8, [(0, 4, 1, [0])]), (5, [(0, 4, 2, [2, 3])])])
        schema = {_decoder_semantic(i): ParameterSpec(0, 1, (1024, 512)) for i in range(4)}
        failed = {1}

        plan = build_migration_plan(old, new, schema, failed_ranks=failed)

        # For each target and semantic, verify coverage
        for target_rank in [0]:
            for layer_id in range(4):
                semantic = _decoder_semantic(layer_id)
                segs = [
                    s for s in plan.segments_for_target(target_rank) if s.semantic_id == semantic
                ]
                # Sort by offset
                segs.sort(key=lambda s: s.reduced_axis_offset)
                # Check contiguous coverage from 0 to reduced_axis_length
                expected_length = (0, 1024)

                covered_start = segs[0].reduced_axis_offset
                covered_end = segs[-1].reduced_axis_offset + segs[-1].reduced_axis_length
                assert covered_start == expected_length[0]
                assert covered_end == expected_length[1]

                # No gaps
                for i in range(len(segs) - 1):
                    assert (
                        segs[i].reduced_axis_offset + segs[i].reduced_axis_length
                        == segs[i + 1].reduced_axis_offset
                    )


class TestDeterministicOrdering:
    """Test deterministic, stable sort order."""

    def test_segments_sorted_by_semantic_target_offset(self):
        old = _make_layout([(8, [(0, 4, 2, [0, 1])])])
        new = _make_layout([(8, [(0, 4, 2, [0, 1])])])
        schema = {
            _decoder_semantic(i): ParameterSpec(0, 1, (1024, 512))
            for i in [3, 1, 2, 0]  # intentionally unordered
        }

        plan = build_migration_plan(old, new, schema)

        # Segments must be sorted by (semantic_id, target_rank, offset, source_rank)
        for i in range(len(plan.segments) - 1):
            curr = plan.segments[i]
            next_seg = plan.segments[i + 1]
            curr_key = (
                curr.semantic_id,
                curr.target_rank,
                curr.reduced_axis_offset,
                curr.source_rank,
            )
            next_key = (
                next_seg.semantic_id,
                next_seg.target_rank,
                next_seg.reduced_axis_offset,
                next_seg.source_rank,
            )
            assert curr_key <= next_key


class TestMigrationPlanMetadata:
    """Test MigrationPlan metadata and digests."""

    def test_plan_contains_digests(self):
        old = _make_layout([(8, [(0, 4, 1, [0])])])
        new = _make_layout([(8, [(0, 4, 1, [0])])])
        schema = {_decoder_semantic(0): ParameterSpec(0, 1, (1024, 512))}

        plan = build_migration_plan(old, new, schema)

        assert len(plan.old_layout_digest) == 16
        assert len(plan.new_layout_digest) == 16
        assert len(plan.param_schema_digest) == 16

    def test_source_pairs_excludes_self(self):
        old = _make_layout([(8, [(0, 4, 4, [0, 1, 2, 3])])])
        new = _make_layout([(8, [(0, 4, 2, [0, 1])])])
        schema = {_decoder_semantic(0): ParameterSpec(0, 1, (1024, 512))}

        plan = build_migration_plan(old, new, schema)

        # Self segments should not appear in source_pairs
        for src, tgt in plan.source_pairs:
            assert src != tgt

    def test_invariants_summary(self):
        old = _make_layout([(8, [(0, 4, 2, [0, 1])]), (5, [(0, 4, 2, [2, 3])])])
        new = _make_layout([(8, [(0, 4, 1, [0])]), (5, [(0, 4, 2, [2, 3])])])  # rank 1 failed
        schema = {_decoder_semantic(0): ParameterSpec(0, 1, (1024, 512))}
        failed = {1}

        plan = build_migration_plan(old, new, schema, failed_ranks=failed)

        assert plan.invariants_summary["num_segments"] > 0
        assert plan.invariants_summary["num_donor_segments"] > 0
        assert plan.invariants_summary["num_semantics"] == 1


class TestRelaxedReplicaIdPrecondition:
    """After relaxing guard #1, target replica IDs may be reassigned / dp may change."""

    def test_dp_change_with_new_replica_id_is_accepted(self):
        old = _make_layout([(8, [(0, 4, 2, [0, 1])])])  # dp1, tp2
        new = _make_layout(
            [(8, [(0, 4, 1, [0])]), (8, [(0, 4, 1, [1])])]
        )  # dp2, fresh replica id 1
        schema = {_decoder_semantic(i): ParameterSpec(0, 1, (1024, 512)) for i in range(4)}

        plan = build_migration_plan(old, new, schema)  # previously raised on ordered-subset

        assert {0, 1} <= {segment.target_rank for segment in plan.segments}

    def test_target_in_fresh_replica_sources_donor_across_replicas(self):
        old = _make_layout([(8, [(0, 4, 2, [0, 1])])])  # dp1, tp2
        new = _make_layout([(8, [(0, 4, 1, [0])]), (8, [(0, 4, 1, [1])])])  # dp2, tp1
        schema = {_decoder_semantic(i): ParameterSpec(0, 1, (1024, 512)) for i in range(4)}

        plan = build_migration_plan(old, new, schema)

        donor_from_rank0 = [
            segment
            for segment in plan.segments_for_target(1)
            if segment.source_class == DONOR and segment.source_rank == 0
        ]
        assert donor_from_rank0  # new rank 1 (fresh replica) pulls the rank-0 half cross-replica

    def test_all_replicas_changed_donor_empty_migrates_completely(self):
        # Every replica changes ownership (no donor); migration must still cover every target.
        old = _make_layout(
            [
                (4, [(0, 2, 2, [0, 1]), (2, 4, 2, [4, 5])]),
                (4, [(0, 2, 2, [2, 3]), (2, 4, 2, [6, 7])]),
            ]
        )
        new = _make_layout(
            [
                (4, [(0, 2, 1, [1]), (2, 4, 2, [4, 5])]),  # replica 0 stage 0 TP 2 -> 1
                (4, [(0, 1, 2, [2, 3]), (1, 4, 2, [6, 7])]),  # replica 1 layers re-cut
            ]
        )
        schema = {_decoder_semantic(i): ParameterSpec(0, 1, (1024, 512)) for i in range(4)}

        plan = build_migration_plan(old, new, schema, failed_ranks={0})

        assert {1, 2, 3, 4, 5, 6, 7} <= {segment.target_rank for segment in plan.segments}

    def test_num_layers_change_still_rejected(self):
        old = _make_layout([(8, [(0, 4, 2, [0, 1])])])  # 4 layers
        new = _make_layout([(8, [(0, 2, 1, [0])])])  # 2 layers
        schema = {_decoder_semantic(i): ParameterSpec(0, 1, (1024, 512)) for i in range(2)}

        with pytest.raises(ValueError, match="num_layers changed"):
            build_migration_plan(old, new, schema)

    def test_new_rank_absent_from_old_still_rejected(self):
        old = _make_layout([(8, [(0, 4, 2, [0, 1])])])
        new = _make_layout([(8, [(0, 4, 2, [0, 2])])])  # rank 2 absent from old
        schema = {_decoder_semantic(i): ParameterSpec(0, 1, (1024, 512)) for i in range(4)}

        with pytest.raises(ValueError, match="absent from the old layout"):
            build_migration_plan(old, new, schema)

    def test_failed_rank_in_new_still_rejected(self):
        old = _make_layout([(8, [(0, 4, 2, [0, 1])])])
        new = _make_layout([(8, [(0, 4, 2, [0, 1])])])
        schema = {_decoder_semantic(i): ParameterSpec(0, 1, (1024, 512)) for i in range(4)}

        with pytest.raises(ValueError, match="must not appear as targets"):
            build_migration_plan(old, new, schema, failed_ranks={0})


class TestRankGeometrySourceClass:
    """Source classes derive from rank geometry, never replica-id equality.

    Target replica IDs are reassigned between layouts, so an id comparison
    spans two unrelated id spaces. Regression: a donor whose OLD id equaled the
    target's NEW id was classified INTRA_REPLICA — a phase only rebuilding
    ranks launch — so its isend was never posted and the rebuild waited forever.
    """

    def test_replica_id_collision_does_not_misroute_donor_into_intra_phase(self):
        old = _make_layout([(2, [(0, 4, 2, [0, 1])]), (2, [(0, 4, 2, [2, 3])])])
        new = _make_layout([(2, [(0, 4, 2, [0, 2])]), (2, [(0, 4, 1, [3])])])
        schema = {_decoder_semantic(i): ParameterSpec(0, 1, (1024, 512)) for i in range(4)}

        # new replica 1 (rank 3) rebuilds tp2 -> tp1; new replica 0 rebuilds
        # too: rank 2 moves from TP position 0 to 1, so its shard changes
        assert rebuild_target_replica_ids(old, new) == frozenset({0, 1})
        plan = build_migration_plan(old, new, schema, failed_ranks={1})

        for segment in plan.segments_for_target(3):
            if segment.source_rank == segment.target_rank:
                continue
            # rank 2's old replica_id (1) collides with the target's new id (1)
            assert segment.source_class == DONOR

    def test_engine_decided_reconfigure_keeps_launch_phase_invariant(self):
        # The stub engine on an asymmetric layout: after kill(0,) only new
        # replica 0 rebuilds (its stage shrinks to the survivor), so every
        # segment sourced by the untouched replica 1 must be DONOR (healthy
        # ranks launch the DONOR phase only).
        layout = _make_layout([(2, [(0, 4, 2, [0, 1])]), (2, [(0, 2, 1, [2]), (2, 4, 1, [3])])])
        schema = {_decoder_semantic(i): ParameterSpec(0, 1, (1024, 512)) for i in range(4)}
        engine = StubRecoveryEngine()
        decision = engine.decide(layout, [0])

        rebuild = rebuild_target_replica_ids(decision.source_layout, decision.target_layout)
        rebuild_ranks = {
            rank
            for replica in decision.target_layout.replicas
            if replica.replica_id in rebuild
            for rank in replica.ranks
        }
        plan = build_migration_plan(
            decision.source_layout,
            decision.target_layout,
            schema,
            failed_ranks=decision.failed_ranks,
        )
        assert rebuild, "engine decision must rebuild something for this fault"
        for segment in plan.segments:
            if segment.source_rank == segment.target_rank:
                continue
            assert segment.source_class == DONOR or segment.source_rank in rebuild_ranks
