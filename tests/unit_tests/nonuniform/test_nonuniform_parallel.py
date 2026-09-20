# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import sys
from pathlib import Path
from types import SimpleNamespace

import megatron.core.nonuniform_parallel as nonuniform_parallel
import megatron.training.datasets.data_samplers as data_samplers
import pytest
import torch
import torch.nn.functional as F
from megatron.core.datasets.utils import Split
from megatron.core.nonuniform_parallel import (
    IntervalShardPlan, LogicalPipelineGroup, MembershipEpoch,
    NonuniformParallelLayout, NonuniformParallelProcessGroups,
    NonuniformParallelRuntime, NonuniformPipelineCommunicator,
    RecoveryStepRole, RecoveryStepState, ReplicaMicrobatchPlan,
    gather_partitioned_tensor, initialize_nonuniform_distributed,
    set_active_nonuniform_parallel_runtime, split_partitioned_tensor)
from megatron.core.pipeline_parallel.schedules import forward_step_calc_loss
from megatron.core.pipeline_parallel.utils import (get_pp_first_rank,
                                                   get_pp_last_rank,
                                                   get_pp_next_rank,
                                                   get_pp_prev_rank)
from megatron.core.tokenizers.utils.build_tokenizer import \
    vocab_size_with_padding
from megatron.core.transformer.enums import LayerType
from megatron.training.arguments import parse_args, validate_args
from megatron.training.datasets.data_samplers import (
    NonuniformPretrainingRandomSampler, NonuniformPretrainingSampler,
    build_pretraining_data_loader)


def _write_layout(tmp_path: Path, contents: str) -> str:
    path = tmp_path / "nonuniform_parallel_layout.yaml"
    path.write_text(contents, encoding="utf-8")
    return str(path)


def _write_elastic(tmp_path: Path, contents: str) -> str:
    path = tmp_path / "nonuniform_parallel_elastic.yaml"
    path.write_text(contents, encoding="utf-8")
    return str(path)


def _layout_v2_yaml() -> str:
    return """
version: 2
replicas:
  - num_microbatches: 8
    stages:
      - {layers: [0, 4], tp_size: 2, ranks: [0, 1]}
      - {layers: [4, 8], tp_size: 2, ranks: [2, 3]}
  - num_microbatches: 5
    stages:
      - {layers: [0, 2], tp_size: 1, ranks: [4]}
      - {layers: [2, 5], tp_size: 3, ranks: [5, 6, 7]}
      - {layers: [5, 8], tp_size: 2, ranks: [8, 9]}
"""


def _layout_v2_dict():
    return {
        "version": 2,
        "replicas": [
            {
                "num_microbatches": 8,
                "stages": [
                    {"layers": [0, 4], "tp_size": 2, "ranks": [0, 1]},
                    {"layers": [4, 8], "tp_size": 2, "ranks": [2, 3]},
                ],
            },
            {
                "num_microbatches": 5,
                "stages": [
                    {"layers": [0, 2], "tp_size": 1, "ranks": [4]},
                    {"layers": [2, 5], "tp_size": 3, "ranks": [5, 6, 7]},
                    {"layers": [5, 8], "tp_size": 2, "ranks": [8, 9]},
                ],
            },
        ],
    }


def _build_runtime_for_layout(layout: NonuniformParallelLayout, rank: int):
    topology = layout.build_topology(untied_embeddings=True)
    metadata = topology.metadata_for_rank(rank)
    return NonuniformParallelRuntime(
        topology=topology,
        metadata=metadata,
        pp_group=LogicalPipelineGroup(
            pipeline_rank=metadata.stage_rank.stage_id,
            pipeline_size=metadata.stage_rank.local_pp_size,
        ),
        process_groups=NonuniformParallelProcessGroups(
            tp=None,
            cp=None,
            dp=None,
            mp=None,
            stage_leaders=None,
            last_stage_leaders=None,
            pipeline_leaders=None,
            singleton=None,
            sync_interval_leaders=tuple(),
        ),
        pg_collection=None,
    )


def _sparse_layout_v2_dict():
    return {
        "version": 2,
        "replicas": [
            {
                "num_microbatches": 8,
                "stages": [
                    {"layers": [0, 4], "tp_size": 3, "ranks": [0, 1, 3]},
                    {"layers": [4, 8], "tp_size": 2, "ranks": [4, 5]},
                ],
            },
            {
                "num_microbatches": 5,
                "stages": [
                    {"layers": [0, 2], "tp_size": 1, "ranks": [6]},
                    {"layers": [2, 5], "tp_size": 3, "ranks": [7, 8, 9]},
                    {"layers": [5, 8], "tp_size": 2, "ranks": [10, 11]},
                ],
            },
        ],
    }


def test_initialize_nonuniform_distributed_uses_explicit_store(monkeypatch):
    calls = []

    def fake_init_process_group(**kwargs):
        calls.append(("init_process_group", kwargs))

    monkeypatch.setattr("megatron.core.nonuniform_parallel.dist.is_initialized", lambda: False)
    monkeypatch.setattr(
        "megatron.core.nonuniform_parallel.dist.init_process_group", fake_init_process_group
    )
    monkeypatch.setattr(
        "megatron.core.nonuniform_parallel.torch.cuda.set_device",
        lambda local_rank: calls.append(("set_device", local_rank)),
    )
    monkeypatch.setattr(
        "megatron.core.nonuniform_parallel.parallel_state.get_global_memory_buffer",
        lambda: object(),
    )
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("WORLD_SIZE", "8")

    initialize_nonuniform_distributed(local_rank=1, store="store")

    assert calls[0] == ("set_device", 1)
    assert calls[1][0] == "init_process_group"
    init_kwargs = calls[1][1]
    assert init_kwargs["backend"] == "nccl"
    assert init_kwargs["store"] == "store"
    assert init_kwargs["rank"] == 3
    assert init_kwargs["world_size"] == 8
    assert str(init_kwargs["device_id"]) == "cuda:1"


def _make_minimal_args(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["test_nonuniform_parallel.py"])
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    args = parse_args()
    args.num_layers = 8
    args.hidden_size = 120
    args.num_attention_heads = 12
    args.max_position_embeddings = 128
    args.seq_length = 128
    args.micro_batch_size = 2
    args.global_batch_size = 26
    args.train_iters = 1
    args.lr = 1e-4
    args.tokenizer_type = "NullTokenizer"
    args.vocab_size = 960
    args.ffn_hidden_size = 480
    args.bf16 = True
    args.add_bias_linear = False
    args.swiglu = True
    args.transformer_impl = "local"
    args.untie_embeddings_and_output_weights = True
    args.use_gloo_process_groups = False
    args.overlap_grad_reduce = False
    return args


def _split_full_tensor(full_tensor: torch.Tensor, tp_size: int, *, dim: int):
    return tuple(
        split_partitioned_tensor(
            full_tensor, local_tp_size=tp_size, tp_rank=tp_rank, partition_dim=dim
        )
        for tp_rank in range(tp_size)
    )


def _runtime_for_test_rank(rank: int = 0) -> NonuniformParallelRuntime:
    layout = NonuniformParallelLayout.from_dict(_layout_v2_dict())
    topology = layout.build_topology(untied_embeddings=True)
    return NonuniformParallelRuntime(
        topology=topology,
        metadata=topology.metadata_for_rank(rank),
        pp_group=LogicalPipelineGroup(pipeline_rank=0, pipeline_size=2),
        process_groups=NonuniformParallelProcessGroups(
            tp=None,
            cp=None,
            dp=None,
            mp=None,
            stage_leaders=None,
            last_stage_leaders=None,
            pipeline_leaders=None,
            singleton=None,
            sync_interval_leaders=(None, None, None, None),
            sync_interval_groups=((None,), (None,), (None,), (None,)),
        ),
        pg_collection=None,
    )


def _reference_reduce_partitioned_shards(
    shards_by_replica: tuple[tuple[torch.Tensor, ...], ...], *, dim: int, partition_stride: int = 1
) -> tuple[tuple[torch.Tensor, ...], ...]:
    full_sum = torch.stack(
        [
            gather_partitioned_tensor(shards, partition_dim=dim, partition_stride=partition_stride)
            for shards in shards_by_replica
        ]
    ).sum(dim=0)
    return tuple(
        tuple(
            split_partitioned_tensor(
                full_sum,
                local_tp_size=len(shards),
                tp_rank=tp_rank,
                partition_dim=dim,
                partition_stride=partition_stride,
            )
            for tp_rank in range(len(shards))
        )
        for shards in shards_by_replica
    )


class TestNonuniformParallelLayout:
    def test_v2_schema_and_active_rank_metadata(self):
        layout = NonuniformParallelLayout.from_dict(_layout_v2_dict())

        assert layout.pp_size == 3
        assert layout.dp_size == 2
        assert layout.num_active_ranks == 10
        assert layout.active_ranks == tuple(range(10))
        assert layout.max_rank == 9
        assert layout.num_layers == 8
        assert layout.total_num_microbatches == 13
        assert not layout.is_uniform
        assert layout.layer_boundaries() == (0, 2, 4, 5, 8)
        assert layout.stage_local_tp_sizes == ((2, 1), (2, 3), (2, 3), (2, 2))
        assert layout.summary() == (
            "replicas=2 max_pp=3 active_ranks=10 max_rank=9 "
            "layout=mb=8[0:4x2,4:8x2];mb=5[0:2x1,2:5x3,5:8x2] "
            "boundaries=0,2,4,5,8"
        )

    @pytest.mark.parametrize(
        "raw,match",
        [
            ({"replicas": [{"stages": [2, 2]}]}, "version: 2"),
            (
                {"version": 1, "global_num_stages": 2, "replicas": [{"stage_tp_sizes": [1, 1]}]},
                "version: 2",
            ),
            (
                {
                    "version": 2,
                    "global_num_stages": 2,
                    "replicas": [
                        {
                            "num_microbatches": 1,
                            "stages": [{"layers": [0, 1], "tp_size": 1, "ranks": [0]}],
                        }
                    ],
                },
                "global_num_stages",
            ),
            (
                {"version": 2, "replicas": [{"num_microbatches": 1, "stages": [1]}]},
                "not an integer",
            ),
            (
                {
                    "version": 2,
                    "replicas": [
                        {
                            "num_microbatches": 1,
                            "stage_tp_sizes": [1],
                            "stages": [{"layers": [0, 1], "tp_size": 1, "ranks": [0]}],
                        }
                    ],
                },
                "stage_tp_sizes",
            ),
            (
                {
                    "version": 2,
                    "replicas": [
                        {"num_microbatches": 1, "stages": [{"layers": [0, 1], "tp_size": 1}]}
                    ],
                },
                "ranks",
            ),
        ],
    )
    def test_v2_schema_rejects_legacy_forms(self, raw, match):
        with pytest.raises(ValueError, match=match):
            NonuniformParallelLayout.from_dict(raw)

    @pytest.mark.parametrize(
        "stage,match",
        [
            ({"layers": [0, 1], "tp_size": 2, "ranks": "0,1"}, "must be a list"),
            ({"layers": [0, 1], "tp_size": 2, "ranks": [0]}, "length 1"),
            ({"layers": [0, 1], "tp_size": 2, "ranks": [0, "1"]}, "only integers"),
            ({"layers": [0, 1], "tp_size": 2, "ranks": [0, -1]}, "non-negative"),
        ],
    )
    def test_v2_schema_rejects_invalid_explicit_ranks(self, stage, match):
        with pytest.raises(ValueError, match=match):
            NonuniformParallelLayout.from_dict(
                {"version": 2, "replicas": [{"num_microbatches": 1, "stages": [stage]}]}
            )

    def test_v2_schema_rejects_duplicate_explicit_rank(self):
        with pytest.raises(ValueError, match="duplicate rank 1 in nonuniform parallel layout"):
            NonuniformParallelLayout.from_dict(
                {
                    "version": 2,
                    "replicas": [
                        {
                            "num_microbatches": 1,
                            "stages": [{"layers": [0, 1], "tp_size": 2, "ranks": [0, 1]}],
                        },
                        {
                            "num_microbatches": 1,
                            "stages": [{"layers": [0, 1], "tp_size": 1, "ranks": [1]}],
                        },
                    ],
                }
            )

    def test_v2_schema_rejects_noncontiguous_layers(self):
        with pytest.raises(ValueError, match="contiguous"):
            NonuniformParallelLayout.from_dict(
                {
                    "version": 2,
                    "replicas": [
                        {
                            "num_microbatches": 1,
                            "stages": [
                                {"layers": [0, 1], "tp_size": 1, "ranks": [0]},
                                {"layers": [2, 3], "tp_size": 1, "ranks": [1]},
                            ],
                        }
                    ],
                }
            )

    def test_iter_stage_ranks_replica_major_stage_major(self):
        layout = NonuniformParallelLayout.from_dict(_layout_v2_dict())

        ranks = layout.iter_stage_ranks()

        assert [
            (
                rank.global_rank,
                rank.replica_id,
                rank.stage_id,
                rank.tp_rank,
                rank.local_tp_size,
                rank.local_pp_size,
                rank.num_microbatches,
            )
            for rank in ranks
        ] == [
            (0, 0, 0, 0, 2, 2, 8),
            (1, 0, 0, 1, 2, 2, 8),
            (2, 0, 1, 0, 2, 2, 8),
            (3, 0, 1, 1, 2, 2, 8),
            (4, 1, 0, 0, 1, 3, 5),
            (5, 1, 1, 0, 3, 3, 5),
            (6, 1, 1, 1, 3, 3, 5),
            (7, 1, 1, 2, 3, 3, 5),
            (8, 1, 2, 0, 2, 3, 5),
            (9, 1, 2, 1, 2, 3, 5),
        ]

    def test_sparse_layout_preserves_explicit_physical_ranks(self):
        layout = NonuniformParallelLayout.from_dict(_sparse_layout_v2_dict())

        assert layout.active_ranks == (0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11)
        assert layout.num_active_ranks == 11
        assert layout.max_rank == 11
        assert [rank.global_rank for rank in layout.iter_stage_ranks()] == [
            0,
            1,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
        ]

        rank = layout.stage_rank(8)

        assert rank.replica_id == 1
        assert rank.stage_id == 1
        assert rank.tp_rank == 1
        assert rank.local_tp_size == 3
        with pytest.raises(
            ValueError, match="global rank 2 was not found in the nonuniform parallel layout"
        ):
            layout.stage_rank(2)

    def test_stage_embedding_and_interval_owner_groups(self):
        layout = NonuniformParallelLayout.from_dict(_layout_v2_dict())

        assert layout.stage_family_ranks(2, 4) == ((0, 1), (5, 6, 7))
        assert layout.stage_pipeline_ranks(1) == ((4,), (5, 6, 7), (8, 9))
        assert layout.embedding_ranks(1, untied_embeddings=False) == (4, 8)
        assert layout.embedding_ranks(1, untied_embeddings=True) == (4,)
        assert layout.position_embedding_ranks(1) == (4,)

    def test_rank_local_pipeline_layout_and_metadata(self):
        layout = NonuniformParallelLayout.from_dict(_layout_v2_dict())
        topology = layout.build_topology(untied_embeddings=True)

        assert layout.pipeline_model_parallel_layout(1) == [
            [LayerType.embedding, LayerType.decoder, LayerType.decoder],
            [LayerType.decoder, LayerType.decoder, LayerType.decoder],
            [LayerType.decoder, LayerType.decoder, LayerType.decoder, LayerType.loss],
        ]
        assert topology.tp_groups == ((0, 1), (2, 3), (4,), (5, 6, 7), (8, 9))
        assert topology.stage_tp_zero_groups == ((0, 4), (0, 5), (2, 5), (2, 8))
        assert [
            (
                link.replica_id,
                link.src_stage_id,
                link.dst_stage_id,
                link.sender_rank,
                link.receiver_rank,
            )
            for link in topology.stage_boundary_links
        ] == [(0, 0, 1, 0, 2), (1, 0, 1, 4, 5), (1, 1, 2, 5, 8)]

        metadata = topology.metadata_for_rank(7)

        assert metadata.stage_rank.global_rank == 7
        assert metadata.stage_rank.replica_id == 1
        assert metadata.stage_rank.stage_id == 1
        assert metadata.stage_rank.tp_rank == 2
        assert metadata.tp_group == (5, 6, 7)
        assert metadata.pp_chain == ((4,), (5, 6, 7), (8, 9))
        assert metadata.replica_ranks == (4, 5, 6, 7, 8, 9)
        assert metadata.stage_family_groups == ((0, 1), (5, 6, 7))
        assert metadata.stage_leader_ranks == (4, 5, 8)
        assert metadata.stage_interval_idx == 1
        assert metadata.layer_start == 2
        assert metadata.layer_end == 5
        assert topology.sync_interval_rank_groups == (
            ((0, 4),),
            ((0, 5), (1, 6)),
            ((2, 5), (3, 6)),
            ((2, 8), (3, 9)),
        )

    def test_sparse_topology_and_group_specs_use_explicit_ranks(self):
        layout = NonuniformParallelLayout.from_dict(_sparse_layout_v2_dict())
        topology = layout.build_topology(untied_embeddings=False)

        assert layout.stage_family_ranks(2, 4) == ((0, 1, 3), (7, 8, 9))
        assert layout.stage_pipeline_ranks(1) == ((6,), (7, 8, 9), (10, 11))
        assert layout.embedding_ranks(1, untied_embeddings=False) == (6, 10)
        assert layout.position_embedding_ranks(1) == (6,)
        assert topology.tp_groups == ((0, 1, 3), (4, 5), (6,), (7, 8, 9), (10, 11))
        assert topology.stage_tp_zero_groups == ((0, 6), (0, 7), (4, 7), (4, 10))
        assert topology.sync_interval_rank_groups == (
            ((0, 6),),
            ((0, 7), (1, 8), (3, 9)),
            ((4, 7), (5, 8)),
            ((4, 10), (5, 11)),
        )

        metadata = topology.metadata_for_rank(8)

        assert metadata.tp_group == (7, 8, 9)
        assert metadata.pp_chain == ((6,), (7, 8, 9), (10, 11))
        assert metadata.replica_ranks == (6, 7, 8, 9, 10, 11)
        assert metadata.stage_family_groups == ((0, 1, 3), (7, 8, 9))
        assert metadata.stage_leader_ranks == (6, 7, 10)

        group_specs = NonuniformParallelRuntime._process_group_specs(topology)
        assert (2,) not in group_specs
        for rank in layout.active_ranks:
            assert (rank,) in group_specs

        args = type(
            "Args",
            (),
            {
                "nonuniform_parallel_topology": topology,
                "nonuniform_parallel_rank": metadata.stage_rank,
                "rank": 8,
                "transformer_impl": "local",
                "sequence_parallel": False,
                "context_parallel_size": 1,
                "num_experts": None,
            },
        )()
        runtime = NonuniformParallelRuntime.from_args(args)

        assert runtime.pp_group.ranks() == (6, 7, 10)

    def test_layout_supports_noncontiguous_stable_replica_ids(self):
        layout = NonuniformParallelLayout.from_dict(
            {
                "version": 2,
                "replicas": [
                    {
                        "replica_id": 0,
                        "num_microbatches": 4,
                        "stages": [{"layers": [0, 1], "tp_size": 2, "ranks": [0, 1]}],
                    },
                    {
                        "replica_id": 2,
                        "num_microbatches": 3,
                        "stages": [{"layers": [0, 1], "tp_size": 1, "ranks": [4]}],
                    },
                ],
            }
        )

        assert layout.replica_ids == (0, 2)
        assert layout.replica_ranks(2) == (4,)
        assert layout.microbatch_plan(2, micro_batch_size=2) == ReplicaMicrobatchPlan(
            local_num_microbatches=3,
            local_num_samples=6,
            global_num_samples=14,
            global_sample_offset=8,
        )

        topology = layout.build_topology(untied_embeddings=True)
        metadata = topology.metadata_for_rank(4)

        assert metadata.stage_rank.replica_id == 2
        assert metadata.pp_chain == ((4,),)
        assert metadata.embedding_group == (4,)

    def test_v2_schema_rejects_duplicate_replica_id(self):
        with pytest.raises(ValueError, match="duplicate replica_id 2"):
            NonuniformParallelLayout.from_dict(
                {
                    "version": 2,
                    "replicas": [
                        {
                            "replica_id": 2,
                            "num_microbatches": 4,
                            "stages": [{"layers": [0, 1], "tp_size": 1, "ranks": [0]}],
                        },
                        {
                            "replica_id": 2,
                            "num_microbatches": 4,
                            "stages": [{"layers": [0, 1], "tp_size": 1, "ranks": [1]}],
                        },
                    ],
                }
            )

    def test_gpt_dataset_builds_only_on_current_layout_tp_leader(self, monkeypatch):
        import pretrain_gpt_nu

        layout = NonuniformParallelLayout.from_dict(
            {
                "version": 2,
                "replicas": [
                    {
                        "num_microbatches": 4,
                        "stages": [{"layers": [0, 1], "tp_size": 2, "ranks": [0, 1]}],
                    }
                ],
            }
        )
        runtime = _build_runtime_for_layout(layout, rank=1)
        args = SimpleNamespace(nonuniform_parallel_prototype_elastic=None)
        config = SimpleNamespace(pipeline_model_parallel_layout=None, mtp_num_layers=None)

        monkeypatch.setattr(pretrain_gpt_nu, "get_args", lambda: args)
        monkeypatch.setattr(pretrain_gpt_nu, "core_transformer_config_from_args", lambda _args: config)
        monkeypatch.setattr(pretrain_gpt_nu, "get_active_nonuniform_parallel_runtime", lambda: runtime)

        assert pretrain_gpt_nu.is_dataset_built_on_rank() is False

        args.nonuniform_parallel_prototype_elastic = object()
        assert pretrain_gpt_nu.is_dataset_built_on_rank() is True

    def test_gpt_get_batch_does_not_advance_non_leader(self, monkeypatch):
        import pretrain_gpt_nu

        layout = NonuniformParallelLayout.from_dict(
            {
                "version": 2,
                "replicas": [
                    {
                        "num_microbatches": 4,
                        "stages": [{"layers": [0, 1], "tp_size": 2, "ranks": [0, 1]}],
                    }
                ],
            }
        )
        runtime = _build_runtime_for_layout(layout, rank=1)
        args = SimpleNamespace(
            context_parallel_size=1,
            sft=False,
            dataloader_inter_document_masking=False,
            create_attention_mask_in_dataloader=False,
            hybrid_context_parallel=False,
            micro_batch_size=1,
            seq_length=8,
            pipeline_model_parallel_size=1,
            enable_vocab_parallel=False,
            schedule_method="vanilla",
        )
        config = SimpleNamespace(pipeline_model_parallel_layout=None, mtp_num_layers=None)

        def fake_get_batch_on_this_tp_rank(batch, **kwargs):
            return {key: None for key in pretrain_gpt_nu.BATCH_KEYS}

        monkeypatch.setattr(pretrain_gpt_nu, "get_args", lambda: args)
        monkeypatch.setattr(pretrain_gpt_nu, "core_transformer_config_from_args", lambda _args: config)
        monkeypatch.setattr(pretrain_gpt_nu, "get_active_nonuniform_parallel_runtime", lambda: runtime)
        monkeypatch.setattr(pretrain_gpt_nu, "mtp_on_this_rank_func", lambda **_: False)
        monkeypatch.setattr(
            pretrain_gpt_nu, "is_first_or_last_pipeline_stage", lambda *_args, **_kwargs: True
        )
        monkeypatch.setattr(
            pretrain_gpt_nu, "get_batch_on_this_tp_rank", fake_get_batch_on_this_tp_rank
        )
        monkeypatch.setattr(
            pretrain_gpt_nu, "get_batch_on_this_cp_rank", lambda batch, **_kwargs: batch
        )

        data_iterator = iter([{"tokens": 0}])

        pretrain_gpt_nu.get_batch(data_iterator)

        assert next(data_iterator) == {"tokens": 0}

    def test_gradient_sync_sequence_hash_mismatch_raises(self, monkeypatch):
        layout = NonuniformParallelLayout.from_dict(_layout_v2_dict())
        topology = layout.build_topology(untied_embeddings=True)
        metadata = topology.metadata_for_rank(0)

        class FakeGroup:
            def size(self):
                return 2

        runtime = NonuniformParallelRuntime(
            topology=topology,
            metadata=metadata,
            pp_group=LogicalPipelineGroup(pipeline_rank=0, pipeline_size=2),
            process_groups=NonuniformParallelProcessGroups(
                tp=FakeGroup(),
                cp=None,
                dp=None,
                mp=None,
                stage_leaders=None,
                last_stage_leaders=None,
                pipeline_leaders=None,
                singleton=None,
                sync_interval_leaders=(None, None, None, None),
            ),
            pg_collection=None,
        )

        def fake_all_reduce(tensor, op=None, group=None):
            if op == torch.distributed.ReduceOp.MIN:
                tensor.fill_(1)
            elif op == torch.distributed.ReduceOp.MAX:
                tensor.fill_(2)

        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

        with pytest.raises(RuntimeError, match="sequence hash mismatch"):
            runtime._verify_gradient_sync_sequence(())

    def test_recovery_grad_plan_defers_hash_until_first_finalize(self, monkeypatch):
        runtime = _runtime_for_test_rank()
        model_chunk = SimpleNamespace(
            finish_grad_sync=lambda **kwargs: observed.append("finish_grad_sync"),
            scale_gradients=lambda scaling: None,
        )
        observed = []
        monkeypatch.setattr(
            runtime,
            "attach_grad_sync_hooks",
            lambda model, defer_sequence_hash=False: observed.append(
                ("attach", defer_sequence_hash)
            ),
        )
        runtime.rebuild_grad_sync_plan_after_recovery([model_chunk], defer_sequence_hash=True)
        assert observed == [("attach", True)]
        assert runtime._pending_recovery_sequence_hash

        monkeypatch.setattr(
            runtime, "_verify_gradient_sync_sequence", lambda plans: observed.append("verify_hash")
        )
        monkeypatch.setattr(runtime, "_finish_ready_sync_plans", lambda: None)
        monkeypatch.setattr(runtime, "_scale_grads_by_num_tokens", lambda *args: None)
        monkeypatch.setattr(runtime, "_reset_model_temporary_tensors", lambda *args: None)
        monkeypatch.setattr(runtime, "complete_grad_sync_epoch", lambda: None)
        monkeypatch.setattr(
            nonuniform_parallel,
            "get_model_config",
            lambda model: SimpleNamespace(timers=None, calculate_per_token_loss=False),
        )

        runtime.finalize_model_grads([model_chunk])
        runtime.finalize_model_grads([model_chunk])

        assert observed == [("attach", True), "verify_hash", "finish_grad_sync", "finish_grad_sync"]

    def test_deferred_bucket_ready_waits_for_canonical_finalize(self, monkeypatch):
        runtime = _runtime_for_test_rank()
        plans = tuple(
            IntervalShardPlan(
                semantic_id=runtime._semantic_id_for_param_name(name),
                interval_idx=interval_idx,
                logical_shape=(1,),
                dtype=torch.float32,
                partition_dim=None,
                partition_stride=1,
                comp_tp_size=1,
                sync_degree=1,
                sync_rank=0,
            )
            for name, interval_idx in [
                ("output_layer.weight", 3),
                ("embedding.word_embeddings.weight", 0),
            ]
        )
        first_bucket, second_bucket = object(), object()
        runtime._ordered_sync_plans = plans
        runtime._bucket_group_to_plans = {
            id(first_bucket): (plans[0],),
            id(second_bucket): (plans[1],),
        }
        observed = []
        runtime._build_grad_exchange_schedule()

        def fake_dispatch_window(window, *, gating_event, async_op):
            observed.extend(chunk.plan.semantic_id.component for chunk in window.chunks)
            return None, []

        monkeypatch.setattr(runtime, "_record_current_stream_event", lambda: "ready")
        monkeypatch.setattr(runtime, "_dispatch_grad_exchange_window", fake_dispatch_window)

        runtime.begin_deferred_grad_sync()
        runtime._nonuniform_parallel_presync_bucket_group(
            second_bucket, async_op=True, force_all_reduce=False
        ).wait()
        runtime._nonuniform_parallel_presync_bucket_group(
            first_bucket, async_op=True, force_all_reduce=False
        ).wait()

        assert observed == []
        runtime._finish_ready_sync_plans()
        assert observed == ["output", "embedding"]
        runtime.complete_grad_sync_epoch()
        runtime.end_deferred_grad_sync()
        assert not runtime._defer_grad_sync_until_finalize

    def test_deferred_gradient_sync_rejects_nested_begin_and_early_end(self):
        runtime = _runtime_for_test_rank()
        runtime.begin_deferred_grad_sync()

        with pytest.raises(RuntimeError, match="cannot be nested"):
            runtime.begin_deferred_grad_sync()
        runtime._bucket_sync_started = True
        with pytest.raises(RuntimeError, match="active bucket epoch"):
            runtime.end_deferred_grad_sync()

    def test_recovery_step_state_enforces_role_contracts(self):
        epoch = MembershipEpoch(epoch_id=1, step=3, active_ranks=(0, 1))
        plan = ReplicaMicrobatchPlan(2, 4, 8, 0)

        state = RecoveryStepState(
            iteration=3,
            membership_epoch=epoch,
            role=RecoveryStepRole.HEALTHY_CONTRIBUTOR,
            rebuild_target_replica_ids=frozenset({1}),
            normal_microbatch_plan=plan,
            recovery_microbatch_plan=plan,
        )
        assert state.role is RecoveryStepRole.HEALTHY_CONTRIBUTOR
        with pytest.raises(ValueError, match="cannot carry a recovery microbatch plan"):
            RecoveryStepState(
                iteration=3,
                membership_epoch=epoch,
                role=RecoveryStepRole.ZERO_GRADIENT_PARTICIPANT,
                rebuild_target_replica_ids=frozenset({1}),
                normal_microbatch_plan=plan,
                recovery_microbatch_plan=plan,
            )

    def test_nonuniform_parallel_bucket_hook_owns_collective_and_finalizes_idempotently(
        self, monkeypatch
    ):
        runtime = _runtime_for_test_rank()

        class FakeBucketGroup:
            buckets = []

        class FakeEvent:
            pass

        class FakeCurrentStream:
            def __init__(self):
                self.waited_events = []

            def wait_event(self, event):
                self.waited_events.append(event)

        class FakeWork:
            def wait(self):
                raise AssertionError("nonuniform parallel handle.wait must not call NCCL work.wait")

        bucket_group = FakeBucketGroup()
        runtime._bucket_group_to_plans[id(bucket_group)] = ()
        post_done_event = FakeEvent()
        current_stream = FakeCurrentStream()
        finalize_count = {"value": 0}
        monkeypatch.setattr(
            runtime,
            "_progress_ready_sync_plans",
            lambda async_op: ((post_done_event,), [FakeWork()]),
        )
        monkeypatch.setattr(runtime, "_record_current_stream_event", lambda: None)
        monkeypatch.setattr(
            runtime,
            "_finalize_nonuniform_parallel_bucket_group",
            lambda group: finalize_count.__setitem__("value", finalize_count["value"] + 1),
        )
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda: current_stream)

        def fail_all_reduce(*args, **kwargs):
            raise AssertionError(
                "default DDP all-reduce must be skipped when nonuniform parallel hook owns sync"
            )

        monkeypatch.setattr(torch.distributed, "all_reduce", fail_all_reduce)

        handle = runtime._nonuniform_parallel_presync_bucket_group(
            bucket_group, async_op=True, force_all_reduce=False
        )
        runtime._nonuniform_parallel_postsync_bucket_group(bucket_group, handle)

        handle.wait()
        handle.wait()

        assert current_stream.waited_events == [post_done_event]
        assert finalize_count["value"] == 1

    def test_bucket_epoch_gate_rejects_membership_change_after_first_bucket(self):
        runtime = _runtime_for_test_rank()

        class FakeBucketGroup:
            buckets = []

        bucket_group = FakeBucketGroup()
        runtime._bucket_group_to_plans[id(bucket_group)] = ()

        epoch0 = runtime.membership_epoch
        handle = runtime._nonuniform_parallel_presync_bucket_group(
            bucket_group, async_op=True, force_all_reduce=False, membership_epoch=epoch0
        )
        handle.wait()

        with pytest.raises(RuntimeError, match="membership/epoch cannot change"):
            runtime.set_membership_epoch(
                MembershipEpoch(
                    epoch_id=epoch0.epoch_id + 1, step=epoch0.step, active_ranks=epoch0.active_ranks
                )
            )

    def test_bucket_epoch_gate_requires_same_epoch_for_all_buckets(self):
        runtime = _runtime_for_test_rank()

        class FakeBucketGroup:
            buckets = []

        bucket0 = FakeBucketGroup()
        bucket1 = FakeBucketGroup()
        runtime._bucket_group_to_plans[id(bucket0)] = ()
        runtime._bucket_group_to_plans[id(bucket1)] = ()

        epoch0 = runtime.membership_epoch
        epoch1 = MembershipEpoch(
            epoch_id=epoch0.epoch_id + 1, step=epoch0.step, active_ranks=epoch0.active_ranks
        )
        runtime._nonuniform_parallel_presync_bucket_group(
            bucket0, async_op=True, force_all_reduce=False, membership_epoch=epoch0
        ).wait()

        with pytest.raises(RuntimeError, match="MembershipEpoch mismatch"):
            runtime._nonuniform_parallel_presync_bucket_group(
                bucket1, async_op=True, force_all_reduce=False, membership_epoch=epoch1
            )

    def test_nonuniform_parallel_bucket_dispatch_uses_static_plan_order(self, monkeypatch):
        layout = NonuniformParallelLayout.from_dict(_layout_v2_dict())
        topology = layout.build_topology(untied_embeddings=True)
        runtime = NonuniformParallelRuntime(
            topology=topology,
            metadata=topology.metadata_for_rank(0),
            pp_group=LogicalPipelineGroup(pipeline_rank=0, pipeline_size=2),
            process_groups=NonuniformParallelProcessGroups(
                tp=None,
                cp=None,
                dp=None,
                mp=None,
                stage_leaders=None,
                last_stage_leaders=None,
                pipeline_leaders=None,
                singleton=None,
                sync_interval_leaders=(None, None, None, None),
                sync_interval_groups=((None,), (None,), (None,), (None,)),
            ),
            pg_collection=None,
        )

        embedding_param = torch.nn.Parameter(torch.ones(1))
        embedding_param.grad = torch.ones(1)
        output_param = torch.nn.Parameter(torch.ones(1) * 2)
        output_param.grad = torch.ones(1) * 2

        class FakeBucket:
            params_list = [embedding_param, output_param]
            param_to_index = {embedding_param: (0, 1), output_param: (1, 2)}
            offset = 0
            bucket_id = 7

        class FakeBucketGroup:
            buckets = [FakeBucket()]

        class FakeModel:
            bucket_groups = [FakeBucketGroup()]
            expert_parallel_bucket_groups = []

            def named_parameters(self):
                return iter(
                    {
                        "embedding.word_embeddings.weight": embedding_param,
                        "output_layer.weight": output_param,
                    }.items()
                )

        monkeypatch.setattr(runtime, "_verify_static_plan_sequence_hash", lambda: None)
        runtime._build_static_interval_shard_plan([FakeModel()])
        plans = runtime._bucket_group_to_plans[id(FakeModel.bucket_groups[0])]
        assert [(plan.bucket_id, plan.pack_offset, plan.unpack_offset) for plan in plans] == [
            (7, 0, 0),
            (7, 0, 1),
        ]
        assert [plan.semantic_id.component for plan in runtime._ordered_sync_plans] == [
            "output",
            "embedding",
        ]
        ar_specs = []

        def fake_ar(tensor, *, group, async_op=False):
            ar_specs.append(tensor.numel())
            return None

        monkeypatch.setattr(runtime, "_all_reduce_sync", fake_ar)
        monkeypatch.setattr(
            runtime, "_dispatch_replicated_post_broadcast", lambda grad, async_op: None
        )

        handle = runtime._nonuniform_parallel_presync_bucket_group(
            FakeModel.bucket_groups[0], async_op=True, force_all_reduce=False
        )
        handle.wait()

        # A2: same-interval partitioned plans fuse into one AR run in
        # collective order (output before embedding on this layout's single
        # interval).
        window_of_plan = {
            plan: window.window_id
            for window in runtime._grad_exchange_windows
            for plan in window.plans
        }
        run_members = [
            (
                run.interval_idx,
                run.sync_rank,
                [
                    plan.semantic_id.component
                    for plan in runtime._ordered_sync_plans
                    if runtime._plan_to_ar_run_id.get(plan) == run_id
                    and window_of_plan.get(plan) == window.window_id
                ],
            )
            for window in runtime._grad_exchange_windows
            for run_id, run in enumerate(window.ar_runs)
        ]
        non_empty = [components for _, _, components in run_members if components]
        # Interval-pure windows separate the embedding (first interval) from
        # the output layer (last interval); each reduces in its own run.
        assert non_empty == [["output"], ["embedding"]]
        assert len(ar_specs) == len(run_members)

    def test_nonuniform_parallel_bucket_dag_eagerly_enqueues_post_and_uses_dedicated_groups(
        self, monkeypatch
    ):
        runtime = _runtime_for_test_rank()

        class FakeGroup:
            def __init__(self, name):
                self.name = name

            def size(self):
                return 2

        pre_group = FakeGroup("pre")
        post_group = FakeGroup("post")
        sync_group = FakeGroup("sync")
        runtime.process_groups = NonuniformParallelProcessGroups(
            tp=FakeGroup("tp"),
            cp=None,
            dp=None,
            mp=None,
            stage_leaders=None,
            last_stage_leaders=None,
            pipeline_leaders=None,
            singleton=None,
            nonuniform_parallel_reshard_pre=pre_group,
            nonuniform_parallel_reshard_post=post_group,
            sync_interval_leaders=(None, None, None, None),
            sync_interval_groups=((sync_group,), (None,), (None,), (None,)),
        )

        class FakeEvent:
            def __init__(self, name):
                self.name = name

        class FakeStream:
            def __init__(self, name):
                self.name = name
                self.waited = []

            def wait_event(self, event):
                self.waited.append(event.name)
                events.append((self.name, "wait", event.name))

        class FakeStreamContext:
            def __init__(self, stream):
                self.stream = stream

            def __enter__(self):
                events.append((self.stream.name, "enter"))

            def __exit__(self, exc_type, exc, tb):
                events.append((self.stream.name, "exit"))

        class FakeWork:
            def __init__(self, name):
                self.name = name

            def wait(self):
                events.append(("work", "wait", self.name))

        events = []
        runtime._nonuniform_parallel_pre_reshard_stream = FakeStream("pre_stream")
        runtime._nonuniform_parallel_grad_sync_stream = FakeStream("sync_stream")
        runtime._nonuniform_parallel_post_reshard_stream = FakeStream("post_stream")
        monkeypatch.setattr(runtime, "_stream_context", lambda stream: FakeStreamContext(stream))
        monkeypatch.setattr(
            runtime, "_record_current_stream_event", lambda: FakeEvent("grad_ready")
        )

        def fake_record(stream):
            events.append((stream.name, "record"))
            return FakeEvent(f"{stream.name}_done")

        monkeypatch.setattr(runtime, "_record_stream_event", fake_record)

        partitioned = torch.nn.Parameter(torch.ones(4))
        partitioned.tensor_model_parallel = True
        partitioned.partition_dim = 0
        partitioned.partition_stride = 1
        partitioned.grad = torch.ones(4)
        replicated = torch.nn.Parameter(torch.ones(4))
        replicated.grad = torch.ones(4)

        partitioned_plan = IntervalShardPlan(
            semantic_id=runtime._semantic_id_for_param_name(
                "decoder.layers.0.mlp.linear_fc1.weight"
            ),
            interval_idx=0,
            logical_shape=(8,),
            dtype=torch.float32,
            partition_dim=0,
            partition_stride=1,
            comp_tp_size=2,
            sync_degree=1,
            sync_rank=0,
        )
        replicated_plan = IntervalShardPlan(
            semantic_id=runtime._semantic_id_for_param_name(
                "decoder.layers.0.input_layernorm.weight"
            ),
            interval_idx=0,
            logical_shape=(4,),
            dtype=torch.float32,
            partition_dim=None,
            partition_stride=1,
            comp_tp_size=2,
            sync_degree=1,
            sync_rank=0,
        )
        runtime._plan_to_param = {partitioned_plan: partitioned, replicated_plan: replicated}

        class FakeBucketGroup:
            pass

        bucket_group = FakeBucketGroup()
        runtime._ordered_sync_plans = (partitioned_plan, replicated_plan)
        runtime._bucket_group_to_plans[id(bucket_group)] = (partitioned_plan, replicated_plan)
        runtime._build_grad_exchange_schedule()

        collectives = []

        def fake_all_to_all_single(output, input_, **kwargs):
            collectives.append(("a2a", kwargs["group"].name, kwargs["async_op"]))
            output.fill_(1)
            return FakeWork(f"a2a:{kwargs['group'].name}")

        def fake_all_reduce(tensor, group=None, async_op=False):
            collectives.append(("all_reduce", group.name, async_op))
            return FakeWork(f"all_reduce:{group.name}")

        def fake_broadcast(tensor, src=None, group=None, async_op=False):
            collectives.append(("broadcast", group.name, async_op))
            return FakeWork(f"broadcast:{group.name}")

        monkeypatch.setattr(torch.distributed, "all_to_all_single", fake_all_to_all_single)
        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
        monkeypatch.setattr(torch.distributed, "broadcast", fake_broadcast)

        handle = runtime._nonuniform_parallel_presync_bucket_group(
            bucket_group, async_op=False, force_all_reduce=False
        )

        assert handle is not None
        # Windowed protocol: both same-dtype plans share one window, so the
        # window's pre/sync/post pipeline runs per stream. A2 fuses the
        # partitioned plan and the staged replicated plan — same interval,
        # sync rank 0 — into ONE family all-reduce: collectives order is
        # [pre a2a] [fused AR] [post a2a + replicated broadcast].
        assert collectives == [
            ("a2a", "pre", True),
            ("all_reduce", "sync", True),
            ("a2a", "post", True),
            ("broadcast", "post", True),
        ]
        assert runtime._nonuniform_parallel_pre_reshard_stream.waited == ["grad_ready"]
        assert runtime._nonuniform_parallel_grad_sync_stream.waited == ["pre_stream_done"]
        assert runtime._nonuniform_parallel_post_reshard_stream.waited == ["sync_stream_done"]
        assert ("post_stream", "record") in events
        assert ("work", "wait", "a2a:pre") in events
        assert ("work", "wait", "all_reduce:sync") in events
        assert ("work", "wait", "a2a:post") in events
        assert ("work", "wait", "broadcast:post") in events
        assert pre_group is not post_group

    def test_nonuniform_parallel_fused_buffers_sum_peer_splits_and_offsets(self):
        """dcu port: rewritten for the pooled staged-chunk layout (soft tested the
        deleted per-plan FusedShardExchangeBuffers API)."""
        runtime = _runtime_for_test_rank()
        monkeypatch_target = NonuniformParallelRuntime._plan_supports_direct_exchange
        try:
            NonuniformParallelRuntime._plan_supports_direct_exchange = lambda self, plan: False
            params = []
            plans = []
            for idx, length in enumerate((4, 6)):
                param = torch.nn.Parameter(torch.zeros(length))
                param.tensor_model_parallel = True
                param.partition_dim = 0
                param.partition_stride = 1
                param.grad = torch.arange(length, dtype=torch.float32) + idx * 10
                semantic_id = runtime._semantic_id_for_param_name(
                    f"decoder.layers.0.mlp.linear_fc{idx + 1}.weight"
                )
                plan = IntervalShardPlan(
                    semantic_id=semantic_id,
                    interval_idx=0,
                    logical_shape=(length * 2,),
                    dtype=torch.float32,
                    partition_dim=0,
                    partition_stride=1,
                    comp_tp_size=2,
                    sync_degree=1,
                    sync_rank=0,
                )
                params.append(param)
                plans.append(plan)
            runtime._plan_to_param = dict(zip(plans, params))
            runtime._ordered_sync_plans = tuple(plans)
            runtime._build_grad_exchange_schedule()

            assert len(runtime._grad_exchange_windows) == 1
            window = runtime._grad_exchange_windows[0]
            assert [chunk.plan for chunk in window.chunks] == plans
            plan_layouts = [window.plan_layouts[plan] for plan in plans]
            layouts = [
                plan_layout.chunk_layouts[chunk]
                for plan_layout in plan_layouts
                for chunk in plan_layout.chunks
            ]
            # tp2 -> sync1 owner 0: sends its whole shard to sync rank 0,
            # receives the full logical axis back from both tp peers.
            assert [list(layout.splits["pre_send"]) for layout in layouts] == [[4, 0], [6, 0]]
            assert [list(layout.splits["pre_recv"]) for layout in layouts] == [[4, 4], [6, 6]]
            assert [list(layout.splits["post_send"]) for layout in layouts] == [[4, 4], [6, 6]]
            assert [list(layout.splits["post_recv"]) for layout in layouts] == [[4, 0], [6, 0]]
            # The sync region of each chunk holds exactly its pre_recv content.
            for layout in layouts:
                assert layout.region_numels["sync"] == layout.region_numels["pre_recv"]
            # Coverage exactly once: send pieces tile the local shard, recv
            # pieces tile the owned sync range.
            for chunk, layout in zip(window.chunks, layouts):
                send_len = sum(
                    piece.length for piece in layout.pieces["pre_send"]
                )
                recv_len = sum(piece.length for piece in layout.pieces["pre_recv"])
                assert send_len == chunk.plan.logical_shape[0] // 2
                assert recv_len == chunk.plan.logical_shape[0]
            # Window-level layout (A2): payload regions of both plans first,
            # then both plans' sync operands contiguous in the sync section:
            # owner-0 of sync1 exchanges its whole 4/6 shard against the full
            # 8/12 logical axis (S=4/6, R=Y=PS=8/12, PR=4/6, sync=R).
            assert window.slot_numel == (4 + 8 + 8 + 8) + (6 + 12 + 12 + 12) + (4 + 6)
            expected_offset = 0
            for plan_layout in plan_layouts:
                for kind in ("pre_send", "pre_recv", "post_send", "post_recv"):
                    assert plan_layout.region_offsets[kind] == expected_offset
                    expected_offset += plan_layout.region_numels[kind]
            sync_offset = expected_offset
            for plan_layout in plan_layouts:
                assert plan_layout.region_offsets["sync"] == sync_offset
                assert plan_layout.sync_operand_offset == sync_offset
                assert plan_layout.sync_operand_numel == plan_layout.region_numels["sync"]
                sync_offset += plan_layout.region_numels["sync"]
            assert sync_offset == window.slot_numel
        finally:
            NonuniformParallelRuntime._plan_supports_direct_exchange = monkeypatch_target

    def test_nonuniform_parallel_fused_buffers_use_process_group_peer_order_for_reordered_tp(
        self, monkeypatch
    ):
        """dcu port: reordered TP groups must route to STAGED with peer-major
        splits (the DIRECT predicate refuses a non-ascending PG peer order)."""
        layout = NonuniformParallelLayout.from_dict(
            {
                "version": 2,
                "replicas": [
                    {
                        "num_microbatches": 4,
                        "stages": [{"layers": [0, 1], "tp_size": 2, "ranks": [1, 0]}],
                    }
                ],
            }
        )
        runtime = _build_runtime_for_layout(layout, rank=0)
        runtime.process_groups = NonuniformParallelProcessGroups(
            tp=None,
            cp=None,
            dp=None,
            mp=None,
            stage_leaders=None,
            last_stage_leaders=None,
            pipeline_leaders=None,
            singleton=None,
            nonuniform_parallel_reshard_pre="fake_pg",
            nonuniform_parallel_reshard_post="fake_pg",
            sync_interval_leaders=tuple(),
        )
        monkeypatch.setattr(
            "megatron.core.nonuniform_parallel.dist.get_process_group_ranks", lambda group: (0, 1)
        )
        param = torch.nn.Parameter(torch.zeros(4))
        param.tensor_model_parallel = True
        param.partition_dim = 0
        param.partition_stride = 1
        semantic_id = runtime._semantic_id_for_param_name("decoder.layers.0.mlp.linear_fc1.weight")
        plan = IntervalShardPlan(
            semantic_id=semantic_id,
            interval_idx=0,
            logical_shape=(8,),
            dtype=torch.float32,
            partition_dim=0,
            partition_stride=1,
            comp_tp_size=2,
            sync_degree=1,
            sync_rank=None,
        )
        runtime._plan_to_param = {plan: param}
        runtime._ordered_sync_plans = (plan,)
        runtime._build_grad_exchange_schedule()

        assert runtime.metadata.tp_group == (1, 0)
        assert runtime._tp_group_rank_order() == (1, 0)
        assert runtime._plan_supports_direct_exchange(plan) is False
        window = runtime._grad_exchange_windows[0]
        chunk = window.chunks[0]
        assert chunk.mode is nonuniform_parallel.GradExchangeMode.STAGED
        layout_ = window.plan_layouts[plan].chunk_layouts[chunk]
        assert list(layout_.splits["pre_send"]) == [0, 4]
        assert list(layout_.splits["pre_recv"]) == [0, 0]
        assert list(layout_.splits["post_send"]) == [0, 0]
        assert list(layout_.splits["post_recv"]) == [0, 4]

    def test_nonuniform_parallel_p2p_waits_requests_without_device_synchronize(self, monkeypatch):
        runtime = _runtime_for_test_rank()
        runtime.is_tp_leader = lambda: True
        runtime.is_pipeline_first_stage = lambda: False
        runtime.is_pipeline_last_stage = lambda: False
        runtime.prev_stage_leader_rank = lambda: 4
        runtime.next_stage_leader_rank = lambda: 5
        runtime.broadcast_tensor_in_tp_group_async = lambda tensor: None

        config = type(
            "Config",
            (),
            {
                "variable_seq_lengths": False,
                "mtp_standalone": False,
                "pipeline_dtype": torch.float32,
                "virtual_pipeline_model_parallel_size": None,
                "sequence_parallel": False,
            },
        )()
        communicator = NonuniformPipelineCommunicator(runtime, config)
        send_next = torch.ones(2)
        send_prev = torch.ones(2) * 2
        recv_buffers = []

        def fake_empty_tensor(shape):
            tensor = torch.empty(2)
            recv_buffers.append(tensor)
            return tensor

        monkeypatch.setattr(communicator, "_empty_tensor", fake_empty_tensor)
        monkeypatch.setattr(
            torch.cuda, "synchronize", lambda: (_ for _ in ()).throw(AssertionError("sync"))
        )
        # The replicated (sequence-parallel off) boundary keeps the legacy
        # leader path: no boundary link is consulted.
        monkeypatch.setattr(
            communicator,
            "_p2p_group",
            lambda *, outgoing: None,
        )

        wait_count = {"value": 0}
        op_order = []

        class FakeReq:
            def __init__(self, kind: str):
                self.kind = kind

            def wait(self):
                wait_count["value"] += 1
                op_order.append(f"wait:{self.kind}")

        def fake_isend(tensor, peer, group=None, tag=0):
            op_order.append("isend")
            return FakeReq("isend")

        def fake_irecv(tensor, peer, group=None, tag=0):
            op_order.append("irecv")
            return FakeReq("irecv")

        monkeypatch.setattr(torch.distributed, "isend", fake_isend)
        monkeypatch.setattr(torch.distributed, "irecv", fake_irecv)
        monkeypatch.setattr(torch.distributed, "P2POp", lambda op, tensor, peer, group=None:
                            SimpleNamespace(op=op, tensor=tensor, peer=peer, group=group))
        monkeypatch.setattr(
            torch.distributed, "batch_isend_irecv",
            lambda ops: [op.op(op.tensor, op.peer) for op in ops],
        )

        broadcast_inputs = []

        def fake_broadcast(tensor):
            broadcast_inputs.append(tensor)
            op_order.append("broadcast")
            return None

        runtime.broadcast_tensor_in_tp_group_async = fake_broadcast

        communicator._communicate(
            tensor_send_next=send_next,
            tensor_send_prev=send_prev,
            recv_prev=True,
            recv_next=True,
            tensor_shape=(2,),
        )

        # leader sends next + prev, leader recvs prev + next: two enqueue-time
        # waits (receive-before-broadcast ordering) plus four consumer waits.
        assert wait_count["value"] >= 4
        # No wait may prevent submission of the other half of a duplex exchange.
        assert op_order[:4] == ["isend", "isend", "irecv", "irecv"]
        # The TP broadcast of a received boundary tensor must be enqueued only
        # after the leader's p2p receive completed: the collective runs on the
        # TP-group communicator, unordered against the point-to-point one, so
        # an earlier enqueue would fan stale buffer content to non-leaders.
        assert len(broadcast_inputs) == 2
        assert set(broadcast_inputs) <= set(recv_buffers)
        first_broadcast = op_order.index("broadcast")
        assert "wait:irecv" in op_order[:first_broadcast]
        second_broadcast = op_order.index("broadcast", first_broadcast + 1)
        assert "wait:irecv" in op_order[:second_broadcast]

    @staticmethod
    def _communicator_config(*, sequence_parallel: bool) -> SimpleNamespace:
        return SimpleNamespace(
            variable_seq_lengths=False,
            mtp_standalone=False,
            pipeline_dtype=torch.float32,
            virtual_pipeline_model_parallel_size=None,
            sequence_parallel=sequence_parallel,
            overlap_p2p_comm=False,
        )

    def test_nonuniform_parallel_pure_send_needs_no_boundary_logical_shape(self, monkeypatch):
        # send_forward/send_backward carry no tensor_shape, and a replicated
        # boundary needs no logical shape for them: the default constructor
        # must not try to derive one from None (regression: sends raised
        # TypeError: 'NoneType' object is not iterable).
        runtime = _runtime_for_test_rank()
        runtime.is_tp_leader = lambda: True
        runtime.next_stage_leader_rank = lambda: 1
        runtime.prev_stage_leader_rank = lambda: 0
        communicator = NonuniformPipelineCommunicator(
            runtime, self._communicator_config(sequence_parallel=False)
        )
        monkeypatch.setattr(communicator, "_p2p_group", lambda *, outgoing: None)
        peers = []
        monkeypatch.setattr(
            torch.distributed,
            "P2POp",
            lambda op, tensor, peer, group=None: SimpleNamespace(
                op=op, tensor=tensor, peer=peer, group=group
            ),
        )
        monkeypatch.setattr(
            torch.distributed,
            "batch_isend_irecv",
            lambda ops: [op.op(op.tensor, op.peer, group=op.group) for op in ops],
        )
        monkeypatch.setattr(
            torch.distributed,
            "isend",
            lambda tensor, peer, group=None, tag=0: peers.append(peer) or None,
        )

        communicator.send_forward(torch.ones(2, 1, 1), False)
        communicator.send_backward(torch.ones(2, 1, 1), False)
        communicator.finish_sends()

        assert peers == [1, 0]

    def test_nonuniform_parallel_sequence_sharded_send_requires_logical_shape(self):
        # A local sequence slice does not determine the global partition (an
        # uneven C5 split is not invertible from the slice numel), so a
        # sequence-sharded send with no explicit shape has to say so instead of
        # guessing a total or failing on None.
        runtime = _runtime_for_test_rank()
        communicator = NonuniformPipelineCommunicator(
            runtime, self._communicator_config(sequence_parallel=True)
        )
        with pytest.raises(RuntimeError, match="boundary_logical_shape"):
            communicator.send_forward(torch.ones(2, 1, 1), False)

    def test_static_plan_rejects_unmapped_trainable_parameter(self):
        layout = NonuniformParallelLayout.from_dict(_layout_v2_dict())
        topology = layout.build_topology(untied_embeddings=True)
        runtime = NonuniformParallelRuntime(
            topology=topology,
            metadata=topology.metadata_for_rank(0),
            pp_group=LogicalPipelineGroup(pipeline_rank=0, pipeline_size=2),
            process_groups=NonuniformParallelProcessGroups(
                tp=None,
                cp=None,
                dp=None,
                mp=None,
                stage_leaders=None,
                last_stage_leaders=None,
                pipeline_leaders=None,
                singleton=None,
                sync_interval_leaders=(None, None, None, None),
                sync_interval_groups=((None,), (None,), (None,), (None,)),
            ),
            pg_collection=None,
        )

        class FakeModel:
            bucket_groups = []
            expert_parallel_bucket_groups = []

            def named_parameters(self):
                return iter({"unmapped.weight": torch.nn.Parameter(torch.ones(1))}.items())

        with pytest.raises(RuntimeError, match="could not map trainable parameter"):
            runtime._build_static_interval_shard_plan([FakeModel()])

    def test_static_plan_ignores_expert_bucket_groups(self, monkeypatch):
        runtime = _runtime_for_test_rank()
        param = torch.nn.Parameter(torch.ones(1))
        monkeypatch.setattr(runtime, "_verify_static_plan_sequence_hash", lambda: None)

        class FakeBucket:
            params_list = [param]
            param_to_index = {param: (0, 1)}
            offset = 0

        class FakeBucketGroup:
            buckets = [FakeBucket()]

        class FakeModel:
            bucket_groups = []
            expert_parallel_bucket_groups = [FakeBucketGroup()]

            def named_parameters(self):
                return iter({"decoder.layers.0.input_layernorm.weight": param}.items())

        runtime._build_static_interval_shard_plan([FakeModel()])

        assert runtime._bucket_group_to_plans == {}

    def test_activation_boundary_invariant_allows_sharded_boundary_modes(self):
        args = type(
            "Args",
            (),
            {
                "transformer_impl": "local",
                "sequence_parallel": False,
                "context_parallel_size": 1,
                "num_experts": None,
            },
        )()

        # The boundary resharder handles sequence-sharded and context-parallel
        # sliced boundaries; only the model-level constraints remain.
        NonuniformParallelRuntime.validate_activation_boundary_invariant(args)
        args.sequence_parallel = True
        NonuniformParallelRuntime.validate_activation_boundary_invariant(args)
        args.context_parallel_size = 2
        NonuniformParallelRuntime.validate_activation_boundary_invariant(args)

        args.transformer_impl = "transformer_engine"
        with pytest.raises(AssertionError, match="local Transformer"):
            NonuniformParallelRuntime.validate_activation_boundary_invariant(args)
        args.transformer_impl = "local"
        args.num_experts = 8
        with pytest.raises(AssertionError, match="MoE"):
            NonuniformParallelRuntime.validate_activation_boundary_invariant(args)

    def test_stage_local_divisibility_validation(self):
        layout = NonuniformParallelLayout.from_dict(_layout_v2_dict())
        with pytest.raises(ValueError, match="num_attention_heads"):
            layout.validate_stage_local_model_dims(
                hidden_size=120, num_attention_heads=10, ffn_hidden_size=480, padded_vocab_size=960
            )

    def test_nonuniform_parallel_vocab_padding_uses_layout_lcm(self):
        args = type(
            "Args",
            (),
            {
                "make_vocab_size_divisible_by": 1,
                "tensor_model_parallel_size": 6,
                "rank": 0,
                "nonuniform_parallel_layout": NonuniformParallelLayout.from_dict(
                    {
                        "version": 2,
                        "replicas": [
                            {
                                "num_microbatches": 1,
                                "stages": [
                                    {"layers": [0, 1], "tp_size": 5, "ranks": [0, 1, 2, 3, 4]}
                                ],
                            },
                            {
                                "num_microbatches": 1,
                                "stages": [
                                    {"layers": [0, 1], "tp_size": 6, "ranks": [5, 6, 7, 8, 9, 10]}
                                ],
                            },
                        ],
                    }
                ),
            },
        )()

        assert args.nonuniform_parallel_layout.local_tp_lcm == 30
        assert vocab_size_with_padding(31, args, logging_enabled=False) == 60

    def test_logical_pipeline_group_exposes_stage_leader_ranks(self, monkeypatch):
        group = LogicalPipelineGroup(pipeline_rank=1, pipeline_size=3, pipeline_ranks=(0, 2, 5))
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

        assert group.ranks() == (0, 2, 5)
        assert get_pp_first_rank(group) == 0
        assert get_pp_last_rank(group) == 5
        assert get_pp_prev_rank(group) == 0
        assert get_pp_next_rank(group) == 5


class TestTensorPartitioning:
    def test_reference_reduction_matches_full_sum(self):
        replica0 = (torch.tensor([1.0, 2.0, 3.0]), torch.tensor([4.0, 5.0, 6.0]))
        replica1 = (torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0, 60.0]),)

        reduced = _reference_reduce_partitioned_shards((replica0, replica1), dim=0)

        full_sum = torch.tensor([11.0, 22.0, 33.0, 44.0, 55.0, 66.0])
        assert torch.equal(reduced[0][0], full_sum[:3])
        assert torch.equal(reduced[0][1], full_sum[3:])
        assert torch.equal(reduced[1][0], full_sum)

    def test_reference_reduction_handles_tp2_tp3(self):
        replica0 = (torch.tensor([1.0, 2.0, 3.0]), torch.tensor([4.0, 5.0, 6.0]))
        replica1 = (
            torch.tensor([10.0, 20.0]),
            torch.tensor([30.0, 40.0]),
            torch.tensor([50.0, 60.0]),
        )

        reduced = _reference_reduce_partitioned_shards((replica0, replica1), dim=0)
        full_sum = torch.tensor([11.0, 22.0, 33.0, 44.0, 55.0, 66.0])

        assert torch.equal(torch.cat(reduced[0], dim=0), full_sum)
        assert torch.equal(torch.cat(reduced[1], dim=0), full_sum)

    def test_partitioned_tensor_roundtrip_stride_two(self):
        full = torch.arange(12, dtype=torch.float32)
        shards = tuple(
            split_partitioned_tensor(
                full, local_tp_size=2, tp_rank=tp_rank, partition_dim=0, partition_stride=2
            )
            for tp_rank in range(2)
        )

        assert torch.equal(shards[0], torch.tensor([0.0, 1.0, 2.0, 6.0, 7.0, 8.0]))
        assert torch.equal(shards[1], torch.tensor([3.0, 4.0, 5.0, 9.0, 10.0, 11.0]))
        gathered = gather_partitioned_tensor(shards, partition_dim=0, partition_stride=2)
        assert torch.equal(gathered, full)

    def test_strided_reshard_split_table_preserves_qkv_identity(self):
        """dcu port: rewritten against the chunk piece builder (soft tested the
        deleted _exchange_piece_for_pair helper). Rank 1 of a tp2 group sends its
        strided shard to the sync-0 owner: one piece per stride group."""
        layout = NonuniformParallelLayout.from_dict(
            {
                "version": 2,
                "replicas": [
                    {
                        "num_microbatches": 4,
                        "stages": [{"layers": [0, 1], "tp_size": 2, "ranks": [0, 1]}],
                    }
                ],
            }
        )
        runtime = _build_runtime_for_layout(layout, rank=1)
        param = torch.nn.Parameter(torch.zeros(6))
        param.tensor_model_parallel = True
        param.partition_dim = 0
        param.partition_stride = 3
        semantic_id = runtime._semantic_id_for_param_name("decoder.layers.0.mlp.linear_fc1.weight")
        plan = IntervalShardPlan(
            semantic_id=semantic_id,
            interval_idx=0,
            logical_shape=(12,),
            dtype=torch.float32,
            partition_dim=0,
            partition_stride=3,
            comp_tp_size=2,
            sync_degree=1,
            sync_rank=None,
        )
        runtime._plan_to_param = {plan: param}
        runtime._ordered_sync_plans = (plan,)
        runtime._build_grad_exchange_schedule()

        assert runtime.metadata.stage_rank.tp_rank == 1
        window = runtime._grad_exchange_windows[0]
        chunk = window.chunks[0]
        assert chunk.mode is nonuniform_parallel.GradExchangeMode.STAGED
        # stride>1 chunks cut at stride-group granularity: one chunk covering
        # all 3 groups exactly once.
        assert (chunk.axis_start, chunk.axis_length) == (0, 3)
        raw_pieces = runtime._chunk_exchange_pieces(chunk)
        assert [
            (piece.src_start, piece.dst_start, piece.length)
            for _, piece in raw_pieces["pre_send"]
            if piece.peer_rank == 0
        ] == [
            (0, 2, 2),
            (2, 6, 2),
            (4, 10, 2),
        ]

    def test_reference_reduction_handles_stride_two(self):
        replica0 = (
            torch.tensor([1.0, 2.0, 3.0, 7.0, 8.0, 9.0]),
            torch.tensor([4.0, 5.0, 6.0, 10.0, 11.0, 12.0]),
        )
        replica1 = (
            torch.tensor(
                [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0]
            ),
        )

        reduced = _reference_reduce_partitioned_shards(
            (replica0, replica1), dim=0, partition_stride=2
        )
        full_sum = torch.tensor(
            [11.0, 22.0, 33.0, 44.0, 55.0, 66.0, 77.0, 88.0, 99.0, 110.0, 121.0, 132.0]
        )

        assert torch.equal(
            gather_partitioned_tensor(reduced[0], partition_dim=0, partition_stride=2), full_sum
        )
        assert torch.equal(reduced[1][0], full_sum)

    @pytest.mark.parametrize("tp_size", [1, 2, 3])
    def test_vocab_parallel_embedding_matches_full_weight_reference(self, tp_size):
        vocab_size = 12
        hidden_size = 4
        weight = torch.arange(vocab_size * hidden_size, dtype=torch.float32).view(
            vocab_size, hidden_size
        )
        token_ids = torch.tensor([[0, 1, 5, 8], [3, 7, 10, 11]])
        vocab_shards = _split_full_tensor(weight, tp_size, dim=0)

        shard_outputs = []
        tokens_per_shard = vocab_size // tp_size
        for tp_rank, shard_weight in enumerate(vocab_shards):
            vocab_start = tp_rank * tokens_per_shard
            vocab_end = vocab_start + tokens_per_shard
            input_mask = (token_ids < vocab_start) | (token_ids >= vocab_end)
            masked_input = token_ids.clone() - vocab_start
            masked_input[input_mask] = 0
            output = F.embedding(masked_input, shard_weight)
            output[input_mask, :] = 0.0
            shard_outputs.append(output)

        output = torch.stack(shard_outputs).sum(dim=0)

        assert torch.equal(output, F.embedding(token_ids, weight))

    @pytest.mark.parametrize("tp_size", [1, 2, 3])
    def test_column_parallel_linear_matches_full_weight_reference(self, tp_size):
        batch_size = 5
        input_size = 4
        output_size = 12
        input_ = torch.arange(batch_size * input_size, dtype=torch.float32).view(
            batch_size, input_size
        )
        weight = torch.arange(output_size * input_size, dtype=torch.float32).view(
            output_size, input_size
        )
        bias = torch.arange(output_size, dtype=torch.float32)

        output_shards = tuple(
            F.linear(input_, weight_shard, bias_shard)
            for weight_shard, bias_shard in zip(
                _split_full_tensor(weight, tp_size, dim=0), _split_full_tensor(bias, tp_size, dim=0)
            )
        )
        output = gather_partitioned_tensor(output_shards, partition_dim=-1)

        assert torch.equal(output, F.linear(input_, weight, bias))

    @pytest.mark.parametrize("tp_size", [1, 2, 3])
    def test_row_parallel_linear_matches_full_weight_reference(self, tp_size):
        batch_size = 5
        input_size = 12
        output_size = 4
        input_ = torch.arange(batch_size * input_size, dtype=torch.float32).view(
            batch_size, input_size
        )
        weight = torch.arange(output_size * input_size, dtype=torch.float32).view(
            output_size, input_size
        )
        bias = torch.arange(output_size, dtype=torch.float32)

        output_parallel = [
            F.linear(input_shard, weight_shard, None)
            for input_shard, weight_shard in zip(
                _split_full_tensor(input_, tp_size, dim=-1),
                _split_full_tensor(weight, tp_size, dim=1),
            )
        ]
        output = torch.stack(output_parallel).sum(dim=0) + bias

        assert torch.equal(output, F.linear(input_, weight, bias))

    @pytest.mark.parametrize("tp_size", [2, 3])
    def test_attention_qkv_and_projection_linear_shards_match_reference(self, tp_size):
        batch_size = 3
        hidden_size = 12
        input_ = torch.arange(batch_size * hidden_size, dtype=torch.float32).view(
            batch_size, hidden_size
        )
        qkv_weight = torch.arange(3 * hidden_size * hidden_size, dtype=torch.float32).view(
            3 * hidden_size, hidden_size
        )
        qkv_bias = torch.arange(3 * hidden_size, dtype=torch.float32)
        proj_weight = torch.arange(hidden_size * hidden_size, dtype=torch.float32).view(
            hidden_size, hidden_size
        )
        proj_bias = torch.arange(hidden_size, dtype=torch.float32)

        qkv_shards = tuple(
            F.linear(input_, weight_shard, bias_shard)
            for weight_shard, bias_shard in zip(
                _split_full_tensor(qkv_weight, tp_size, dim=0),
                _split_full_tensor(qkv_bias, tp_size, dim=0),
            )
        )
        qkv_output = gather_partitioned_tensor(qkv_shards, partition_dim=-1)
        projection_input = qkv_output[:, :hidden_size]
        projection_shards = [
            F.linear(input_shard, weight_shard, None)
            for input_shard, weight_shard in zip(
                _split_full_tensor(projection_input, tp_size, dim=-1),
                _split_full_tensor(proj_weight, tp_size, dim=1),
            )
        ]
        projection_output = torch.stack(projection_shards).sum(dim=0) + proj_bias

        assert torch.equal(qkv_output, F.linear(input_, qkv_weight, qkv_bias))
        torch.testing.assert_close(
            projection_output, F.linear(projection_input, proj_weight, proj_bias)
        )


class TestNonuniformDataSamplers:
    @staticmethod
    def _loader_args(**overrides):
        values = dict(
            dataloader_type="single",
            micro_batch_size=2,
            global_batch_size=8,
            eval_micro_batch_size=3,
            eval_global_batch_size=24,
            nonuniform_parallel_layout=SimpleNamespace(),
            nonuniform_parallel_rank=SimpleNamespace(replica_id=1),
            nonuniform_parallel_microbatch_plan=ReplicaMicrobatchPlan(3, 6, 8, 2),
            full_validation=False,
            hybrid_context_parallel=False,
            num_workers=0,
        )
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_train_loader_requires_and_uses_explicit_plan(self, monkeypatch):
        explicit_plan = ReplicaMicrobatchPlan(3, 6, 8, 2)
        layout = SimpleNamespace(
            microbatch_plan=lambda *args: (_ for _ in ()).throw(
                AssertionError("train must not derive a plan from the permanent layout")
            )
        )
        args = self._loader_args(
            nonuniform_parallel_layout=layout, nonuniform_parallel_microbatch_plan=explicit_plan
        )
        dataset = torch.utils.data.TensorDataset(torch.arange(32))
        dataset.split = Split.train
        monkeypatch.setattr(data_samplers, "get_args", lambda: args)

        loader = build_pretraining_data_loader(dataset, consumed_samples=0)

        assert loader.batch_sampler.microbatch_plan is explicit_plan

    def test_train_loader_rejects_missing_explicit_plan(self, monkeypatch):
        args = self._loader_args(nonuniform_parallel_microbatch_plan=None)
        dataset = torch.utils.data.TensorDataset(torch.arange(32))
        dataset.split = Split.train
        monkeypatch.setattr(data_samplers, "get_args", lambda: args)

        with pytest.raises(RuntimeError, match="explicit rank-local microbatch plan"):
            build_pretraining_data_loader(dataset, consumed_samples=0)

    def test_eval_loader_uses_permanent_layout_and_eval_microbatch_size(self, monkeypatch):
        observed = []
        eval_plan = ReplicaMicrobatchPlan(2, 6, 12, 6)
        layout = SimpleNamespace(
            microbatch_plan=lambda replica_id, micro_batch_size: observed.append(
                (replica_id, micro_batch_size)
            )
            or eval_plan
        )
        args = self._loader_args(
            nonuniform_parallel_layout=layout,
            nonuniform_parallel_microbatch_plan=ReplicaMicrobatchPlan(8, 16, 16, 0),
        )
        dataset = torch.utils.data.TensorDataset(torch.arange(48))
        dataset.split = Split.valid
        monkeypatch.setattr(data_samplers, "get_args", lambda: args)

        loader = build_pretraining_data_loader(dataset, consumed_samples=0)

        assert observed == [(1, 3)]
        assert loader.batch_sampler.microbatch_plan is eval_plan
        assert loader.batch_sampler.global_batch_repeats == 2

    def test_single_sampler_uses_disjoint_replica_windows(self):
        replica0_plan = ReplicaMicrobatchPlan(
            local_num_microbatches=2,
            local_num_samples=4,
            global_num_samples=10,
            global_sample_offset=0,
        )
        replica1_plan = ReplicaMicrobatchPlan(
            local_num_microbatches=3,
            local_num_samples=6,
            global_num_samples=10,
            global_sample_offset=4,
        )

        replica0_batches = list(
            NonuniformPretrainingSampler(
                total_samples=30, consumed_samples=0, microbatch_plan=replica0_plan
            )
        )
        replica1_batches = list(
            NonuniformPretrainingSampler(
                total_samples=30, consumed_samples=0, microbatch_plan=replica1_plan
            )
        )

        assert replica0_batches == [[0, 1], [2, 3], [10, 11], [12, 13], [20, 21], [22, 23]]
        assert replica1_batches == [
            [4, 5],
            [6, 7],
            [8, 9],
            [14, 15],
            [16, 17],
            [18, 19],
            [24, 25],
            [26, 27],
            [28, 29],
        ]

    def test_single_sampler_handles_eval_repeated_layout_windows(self):
        plan = ReplicaMicrobatchPlan(
            local_num_microbatches=2,
            local_num_samples=4,
            global_num_samples=10,
            global_sample_offset=4,
        )

        batches = list(
            NonuniformPretrainingSampler(
                total_samples=40, consumed_samples=0, microbatch_plan=plan, global_batch_repeats=2
            )
        )

        assert batches == [
            [4, 5],
            [6, 7],
            [14, 15],
            [16, 17],
            [24, 25],
            [26, 27],
            [34, 35],
            [36, 37],
        ]

    def test_random_sampler_uses_shared_permutation_then_local_window(self):
        plan = ReplicaMicrobatchPlan(
            local_num_microbatches=2,
            local_num_samples=4,
            global_num_samples=10,
            global_sample_offset=4,
        )
        dataset = torch.utils.data.TensorDataset(torch.arange(20))
        generator = torch.Generator()
        generator.manual_seed(0)
        expected_global = torch.randperm(20, generator=generator).tolist()

        batches = list(
            NonuniformPretrainingRandomSampler(
                dataset,
                total_samples=20,
                consumed_samples=0,
                microbatch_plan=plan,
                global_batch_repeats=2,
            )
        )

        assert batches == [
            expected_global[4:6],
            expected_global[6:8],
            expected_global[14:16],
            expected_global[16:18],
        ]


class TestNonuniformParallelLayoutValidateArgs:
    def test_v2_layout_derives_rank_local_parallel_sizes(self, monkeypatch, tmp_path):
        args = _make_minimal_args(monkeypatch)
        args.world_size = 10
        args.tensor_model_parallel_size = 1
        args.pipeline_model_parallel_size = 1
        args.context_parallel_size = 1
        args.rank = 7
        args.nonuniform_parallel_layout_path = _write_layout(tmp_path, _layout_v2_yaml())

        validate_args(args)

        assert args.nonuniform_parallel_layout is not None
        assert args.is_nonuniform_parallel_layout
        assert args.tensor_model_parallel_size == 3
        assert args.pipeline_model_parallel_size == 3
        assert args.transformer_pipeline_model_parallel_size == 3
        assert args.data_parallel_size == 2
        assert args.nonuniform_parallel_local_tp_size == 3
        assert args.nonuniform_parallel_stage_id == 1
        assert args.nonuniform_parallel_replica_id == 1
        assert args.nonuniform_parallel_tp_rank == 2
        assert args.nonuniform_parallel_microbatch_plan == ReplicaMicrobatchPlan(
            local_num_microbatches=5,
            local_num_samples=10,
            global_num_samples=26,
            global_sample_offset=16,
        )
        assert args.pipeline_model_parallel_layout == [
            [LayerType.embedding, LayerType.decoder, LayerType.decoder],
            [LayerType.decoder, LayerType.decoder, LayerType.decoder],
            [LayerType.decoder, LayerType.decoder, LayerType.decoder, LayerType.loss],
        ]

    def test_legacy_tp_layout_attr_is_supported(self, monkeypatch, tmp_path):
        args = _make_minimal_args(monkeypatch)
        args.world_size = 10
        args.rank = 7
        args.nonuniform_parallel_layout_path = None
        args.tp_layout = _write_layout(tmp_path, _layout_v2_yaml())

        validate_args(args)

        assert args.nonuniform_parallel_layout is not None
        assert args.nonuniform_parallel_layout_path == args.tp_layout

    def test_prototype_elastic_derives_uniform_layout_from_homogeneous_args(
        self, monkeypatch, tmp_path
    ):
        args = _make_minimal_args(monkeypatch)
        args.world_size = 8
        args.rank = 4
        args.tensor_model_parallel_size = 2
        args.pipeline_model_parallel_size = 2
        args.context_parallel_size = 1
        args.global_batch_size = 16
        args.nonuniform_parallel_layout_path = None
        args.nonuniform_parallel_prototype_elastic_config = _write_elastic(
            tmp_path,
            """
faults:
  - iteration: 1
    kill_ranks: [4]
""",
        )

        validate_args(args)

        layout = args.nonuniform_parallel_layout
        assert layout is not None
        assert layout.is_uniform
        assert not args.is_nonuniform_parallel_layout
        assert args.data_parallel_size == 2
        assert args.tensor_model_parallel_size == 2
        assert args.pipeline_model_parallel_size == 2
        assert args.nonuniform_parallel_layout_path is None
        assert layout.stage_pipeline_ranks(0) == ((0, 1), (4, 5))
        assert layout.stage_pipeline_ranks(1) == ((2, 3), (6, 7))
        assert layout.total_num_microbatches == 8
        assert args.nonuniform_parallel_microbatch_plan == ReplicaMicrobatchPlan(
            local_num_microbatches=4,
            local_num_samples=8,
            global_num_samples=16,
            global_sample_offset=0,
        )
        assert args.nonuniform_parallel_prototype_elastic.faults[0].kill_ranks == (4,)

    def test_prototype_elastic_derived_layout_honors_tp_pp_dp_mapping(self, monkeypatch, tmp_path):
        args = _make_minimal_args(monkeypatch)
        args.world_size = 8
        args.tensor_model_parallel_size = 2
        args.pipeline_model_parallel_size = 2
        args.context_parallel_size = 1
        args.global_batch_size = 16
        args.use_tp_pp_dp_mapping = True
        args.nonuniform_parallel_layout_path = None
        args.nonuniform_parallel_prototype_elastic_config = _write_elastic(
            tmp_path,
            """
faults:
  - iteration: 1
    kill_ranks: [2]
""",
        )

        validate_args(args)

        layout = args.nonuniform_parallel_layout
        assert layout.stage_pipeline_ranks(0) == ((0, 1), (2, 3))
        assert layout.stage_pipeline_ranks(1) == ((4, 5), (6, 7))

    def test_v2_layout_allows_world_size_larger_than_active_ranks(self, monkeypatch, tmp_path):
        args = _make_minimal_args(monkeypatch)
        args.world_size = 12
        args.tensor_model_parallel_size = 1
        args.pipeline_model_parallel_size = 1
        args.context_parallel_size = 1
        args.rank = 8
        args.nonuniform_parallel_layout_path = _write_layout(
            tmp_path,
            """
version: 2
replicas:
  - num_microbatches: 8
    stages:
      - {layers: [0, 4], tp_size: 3, ranks: [0, 1, 3]}
      - {layers: [4, 8], tp_size: 2, ranks: [4, 5]}
  - num_microbatches: 5
    stages:
      - {layers: [0, 2], tp_size: 1, ranks: [6]}
      - {layers: [2, 5], tp_size: 3, ranks: [7, 8, 9]}
      - {layers: [5, 8], tp_size: 2, ranks: [10, 11]}
""",
        )

        validate_args(args)

        assert args.nonuniform_parallel_layout.num_active_ranks == 11
        assert args.nonuniform_parallel_layout.max_rank == 11
        assert args.data_parallel_size == 2
        assert args.tensor_model_parallel_size == 3
        assert args.pipeline_model_parallel_size == 3
        assert args.nonuniform_parallel_replica_id == 1
        assert args.nonuniform_parallel_stage_id == 1
        assert args.nonuniform_parallel_tp_rank == 1
        assert args.nonuniform_parallel_microbatch_plan == ReplicaMicrobatchPlan(
            local_num_microbatches=5,
            local_num_samples=10,
            global_num_samples=26,
            global_sample_offset=16,
        )

    def test_v2_layout_rejects_rank_outside_world_size(self, monkeypatch, tmp_path):
        args = _make_minimal_args(monkeypatch)
        args.world_size = 11
        args.rank = 8
        args.nonuniform_parallel_layout_path = _write_layout(
            tmp_path,
            """
version: 2
replicas:
  - num_microbatches: 8
    stages:
      - {layers: [0, 8], tp_size: 3, ranks: [0, 1, 3]}
  - num_microbatches: 5
    stages:
      - {layers: [0, 8], tp_size: 3, ranks: [7, 8, 11]}
""",
        )

        with pytest.raises(AssertionError, match="contains rank 11"):
            validate_args(args)

    def test_v2_layout_rejects_current_rank_not_in_layout(self, monkeypatch, tmp_path):
        args = _make_minimal_args(monkeypatch)
        args.world_size = 12
        args.rank = 2
        args.nonuniform_parallel_layout_path = _write_layout(
            tmp_path,
            """
version: 2
replicas:
  - num_microbatches: 8
    stages:
      - {layers: [0, 8], tp_size: 3, ranks: [0, 1, 3]}
  - num_microbatches: 5
    stages:
      - {layers: [0, 8], tp_size: 3, ranks: [7, 8, 9]}
""",
        )

        with pytest.raises(
            ValueError, match="global rank 2 was not found in the nonuniform parallel layout"
        ):
            validate_args(args)

    def test_v2_layout_initializes_rank_local_microbatch_calculator(self, monkeypatch, tmp_path):
        from megatron.core.num_microbatches_calculator import (
            get_current_running_global_batch_size, get_num_microbatches)
        from megatron.training.global_vars import (set_global_variables,
                                                   unset_global_variables)

        args = _make_minimal_args(monkeypatch)
        args.world_size = 10
        args.rank = 7
        args.nonuniform_parallel_layout_path = _write_layout(tmp_path, _layout_v2_yaml())
        validate_args(args)

        unset_global_variables()
        try:
            set_global_variables(args, build_tokenizer=False)
            assert get_num_microbatches() == 5
            assert get_current_running_global_batch_size() == 26
        finally:
            unset_global_variables()

    def test_v2_layout_sets_default_global_batch_from_microbatch_plan(self, monkeypatch, tmp_path):
        args = _make_minimal_args(monkeypatch)
        args.world_size = 10
        args.global_batch_size = None
        args.nonuniform_parallel_layout_path = _write_layout(tmp_path, _layout_v2_yaml())

        validate_args(args)

        assert args.global_batch_size == 26

    def test_v2_layout_rejects_wrong_global_batch(self, monkeypatch, tmp_path):
        args = _make_minimal_args(monkeypatch)
        args.world_size = 10
        args.global_batch_size = 24
        args.nonuniform_parallel_layout_path = _write_layout(tmp_path, _layout_v2_yaml())

        with pytest.raises(AssertionError, match="global_batch_size"):
            validate_args(args)

    @pytest.mark.parametrize("rank", [0, 4])
    def test_nonuniform_parallel_layout_allows_sequence_parallel(self, monkeypatch, tmp_path, rank):
        args = _make_minimal_args(monkeypatch)
        args.rank = rank
        args.world_size = 10
        args.sequence_parallel = True
        args.nonuniform_parallel_layout_path = _write_layout(tmp_path, _layout_v2_yaml())

        # P2.5: the boundary resharder supports sequence-sharded activations,
        # so sequence parallel validates cleanly.
        validate_args(args)
        assert args.sequence_parallel
        assert args.overlap_p2p_comm
        assert args.tensor_model_parallel_size == (1 if rank == 4 else 2)

        args.tp_comm_overlap = True
        with pytest.raises(AssertionError, match="tp_comm_overlap"):
            validate_args(args)

    def test_nonuniform_parallel_layout_forces_overlap_grad_reduce(self, monkeypatch, tmp_path):
        args = _make_minimal_args(monkeypatch)
        args.world_size = 10
        args.overlap_grad_reduce = False
        args.nonuniform_parallel_layout_path = _write_layout(tmp_path, _layout_v2_yaml())

        validate_args(args)

        assert args.overlap_grad_reduce is True

    def test_nonuniform_parallel_layout_rejects_cyclic_data_sharding(self, monkeypatch, tmp_path):
        args = _make_minimal_args(monkeypatch)
        args.world_size = 10
        args.dataloader_type = "cyclic"
        args.data_sharding = True
        args.nonuniform_parallel_layout_path = _write_layout(tmp_path, _layout_v2_yaml())

        with pytest.raises(AssertionError, match="cyclic dataloader"):
            validate_args(args)

    def test_nonuniform_parallel_layout_rejects_checkpoint_saving(self, monkeypatch, tmp_path):
        args = _make_minimal_args(monkeypatch)
        args.world_size = 10
        args.save = str(tmp_path / "checkpoints")
        args.nonuniform_parallel_layout_path = _write_layout(tmp_path, _layout_v2_yaml())

        with pytest.raises(AssertionError, match="does not support checkpoint saving"):
            validate_args(args)

    def test_nonuniform_parallel_layout_rejects_checkpoint_load(self, monkeypatch, tmp_path):
        args = _make_minimal_args(monkeypatch)
        args.world_size = 10
        args.load = str(tmp_path / "checkpoints")
        args.nonuniform_parallel_layout_path = _write_layout(tmp_path, _layout_v2_yaml())

        with pytest.raises(AssertionError, match="load_checkpoint"):
            validate_args(args)

    def test_nonuniform_parallel_layout_rejects_non_vanilla_schedule_method(
        self, monkeypatch, tmp_path
    ):
        args = _make_minimal_args(monkeypatch)
        args.world_size = 10
        args.schedule_method = "dualpipev"
        args.nonuniform_parallel_layout_path = _write_layout(tmp_path, _layout_v2_yaml())

        with pytest.raises(AssertionError, match="schedule-method vanilla"):
            validate_args(args)

    def test_nonuniform_parallel_layout_rejects_vocab_parallel(self, monkeypatch, tmp_path):
        args = _make_minimal_args(monkeypatch)
        args.world_size = 10
        args.enable_vocab_parallel = True
        args.nonuniform_parallel_layout_path = _write_layout(tmp_path, _layout_v2_yaml())

        with pytest.raises(AssertionError, match="enable-vocab-parallel"):
            validate_args(args)

    def test_nonuniform_parallel_layout_rejects_pipe_sp_splits(self, monkeypatch, tmp_path):
        args = _make_minimal_args(monkeypatch)
        args.world_size = 10
        args.pipe_sp_splits = 2
        args.nonuniform_parallel_layout_path = _write_layout(tmp_path, _layout_v2_yaml())

        with pytest.raises(AssertionError, match="pipe-sp-splits"):
            validate_args(args)

    def test_nonuniform_parallel_layout_rejects_vlm_bridge(self, monkeypatch, tmp_path):
        args = _make_minimal_args(monkeypatch)
        args.world_size = 10
        args.use_bridge = True
        args.nonuniform_parallel_layout_path = _write_layout(tmp_path, _layout_v2_yaml())

        with pytest.raises(AssertionError, match="use-bridge"):
            validate_args(args)

    def test_nonuniform_parallel_layout_rejects_hyper_connections(self, monkeypatch, tmp_path):
        args = _make_minimal_args(monkeypatch)
        args.world_size = 10
        args.enable_hyper_connections = True
        args.nonuniform_parallel_layout_path = _write_layout(tmp_path, _layout_v2_yaml())

        with pytest.raises(AssertionError, match="hyper-connections"):
            validate_args(args)

    def test_nonuniform_parallel_layout_rejects_cuda_graph(self, monkeypatch, tmp_path):
        args = _make_minimal_args(monkeypatch)
        args.world_size = 10
        args.cuda_graph_impl = "local"
        args.nonuniform_parallel_layout_path = _write_layout(tmp_path, _layout_v2_yaml())

        with pytest.raises(AssertionError, match="CUDA graph"):
            validate_args(args)

    def test_elastic_config_rejects_external_dataloader(self, monkeypatch, tmp_path):
        args = _make_minimal_args(monkeypatch)
        args.world_size = 10
        args.dataloader_type = "external"
        args.nonuniform_parallel_layout_path = _write_layout(tmp_path, _layout_v2_yaml())
        args.nonuniform_parallel_prototype_elastic_config = _write_elastic(
            tmp_path,
            "faults:\n  - iteration: 1\n    kill_ranks: [0]\n",
        )

        with pytest.raises(AssertionError, match="external"):
            validate_args(args)


class TestNonuniformOptimizerControlPlane:
    def test_mixed_precision_found_inf_uses_nonuniform_parallel_control_group(self, monkeypatch):
        from megatron.core.optimizer.optimizer import MixedPrecisionOptimizer

        class FakeConfig:
            timers = None
            barrier_with_L1_time = False

        class FakeGradScaler:
            def __init__(self):
                self.updated_with = []

            def __bool__(self):
                return True

            def update(self, found_inf):
                self.updated_with.append(found_inf)

        class TestOptimizer(MixedPrecisionOptimizer):
            def zero_grad(self, set_to_none=True):
                pass

            def state_dict(self):
                return {}

            def sharded_state_dict(
                self,
                model_sharded_state_dict,
                is_loading=False,
                sharding_type="fully_sharded_model_space",
            ):
                return {}

            def load_state_dict(self, state_dict):
                pass

        optimizer = object.__new__(TestOptimizer)
        optimizer.config = FakeConfig()
        optimizer.grad_scaler = FakeGradScaler()
        optimizer.is_stub_optimizer = True
        optimizer.found_inf = torch.tensor([0.0])
        optimizer._unscale_main_grads_and_check_for_nan = lambda: False

        active_group = object()
        all_reduce_calls = []

        def fake_all_reduce(tensor, op=None, group=None):
            all_reduce_calls.append((op, group))
            tensor.fill_(1.0)

        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
        set_active_nonuniform_parallel_runtime(
            SimpleNamespace(process_groups=SimpleNamespace(active=active_group))
        )
        try:
            assert MixedPrecisionOptimizer.prepare_grads(optimizer) is True
            assert optimizer.grad_scaler.updated_with == [True]
            assert all_reduce_calls == [(torch.distributed.ReduceOp.MAX, active_group)]
        finally:
            set_active_nonuniform_parallel_runtime(None)


class TestNonuniformLossReduction:
    @staticmethod
    def _single_stage_runtime() -> NonuniformParallelRuntime:
        layout = NonuniformParallelLayout.from_dict(
            {
                "version": 2,
                "replicas": [
                    {
                        "num_microbatches": 1,
                        "stages": [{"layers": [0, 1], "tp_size": 1, "ranks": [0]}],
                    },
                    {
                        "num_microbatches": 1,
                        "stages": [{"layers": [0, 1], "tp_size": 1, "ranks": [1]}],
                    },
                ],
            }
        )
        topology = layout.build_topology(untied_embeddings=True)
        metadata = topology.metadata_for_rank(0)
        return NonuniformParallelRuntime(
            topology=topology,
            metadata=metadata,
            pp_group=LogicalPipelineGroup(pipeline_rank=0, pipeline_size=1),
            process_groups=NonuniformParallelProcessGroups(
                tp=None,
                cp=None,
                dp=None,
                mp=None,
                stage_leaders=None,
                last_stage_leaders=None,
                pipeline_leaders=None,
                singleton=None,
            ),
            pg_collection=None,
        )

    def test_reduce_loss_report_can_return_token_totals(self, monkeypatch):
        runtime = self._single_stage_runtime()

        def fake_all_reduce(tensor, group=None):
            tensor.mul_(2)

        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
        loss_dicts = [{"lm loss": torch.tensor([3.0, 2.0])}]

        assert torch.equal(
            runtime.reduce_loss_report(loss_dicts, return_token_totals=True)["lm loss"],
            torch.tensor([6.0, 4.0]),
        )
        assert torch.equal(
            runtime.reduce_loss_report(loss_dicts, return_token_totals=False)["lm loss"],
            torch.tensor(1.5),
        )

    def test_reduce_loss_report_broadcasts_to_last_stage_tp_non_leaders(self, monkeypatch):
        runtime = self._single_stage_runtime()
        monkeypatch.setattr(runtime, "is_tp_leader", lambda: False)

        def fail_all_reduce(tensor, group=None):
            raise AssertionError("TP non-leaders must not enter the last-stage leader all-reduce")

        def fake_tp_broadcast(tensor):
            tensor.copy_(torch.tensor([12.0, 3.0], dtype=tensor.dtype, device=tensor.device))
            return tensor

        monkeypatch.setattr(torch.distributed, "all_reduce", fail_all_reduce)
        monkeypatch.setattr(runtime, "broadcast_tensor_in_tp_group", fake_tp_broadcast)

        loss_dicts = [{"lm loss": torch.tensor([1.0, 1.0])}]

        assert torch.equal(runtime.reduce_loss_report(loss_dicts)["lm loss"], torch.tensor(4.0))

    def test_reduce_loss_report_scalar_uses_global_microbatch_denominator(self, monkeypatch):
        runtime = self._single_stage_runtime()

        def fake_all_reduce(tensor, group=None):
            tensor += torch.tensor([30.0, 3.0])

        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

        loss_dicts = [{"aux loss": torch.tensor(10.0)}, {"aux loss": torch.tensor(20.0)}]

        assert torch.equal(runtime.reduce_loss_report(loss_dicts)["aux loss"], torch.tensor(12.0))

    def test_reduce_loss_report_sft_reduces_raw_token_numerator_and_denominator(self, monkeypatch):
        runtime = self._single_stage_runtime()

        def fake_all_reduce(tensor, group=None):
            tensor += torch.tensor([30.0, 6.0])

        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

        loss_dicts = [
            {"sft loss": torch.tensor([10.0, 2.0])},
            {"sft loss": torch.tensor([20.0, 4.0])},
        ]

        assert torch.equal(
            runtime.reduce_loss_report(loss_dicts, sft=True)["sft loss"], torch.tensor(5.0)
        )

    def test_finalize_model_grads_scales_by_total_microbatches(self, monkeypatch):
        runtime = self._single_stage_runtime()
        scaled = []

        class FakeConfig:
            timers = None
            calculate_per_token_loss = False
            moe_router_enable_expert_bias = False
            moe_router_load_balancing_type = "none"

        class FakeModel:
            def finish_grad_sync(self, force_all_reduce=False):
                pass

            def scale_gradients(self, scaling):
                scaled.append(scaling)

            def modules(self):
                return []

        monkeypatch.setattr(
            "megatron.core.nonuniform_parallel.get_model_config", lambda model: FakeConfig()
        )
        runtime.finalize_model_grads([FakeModel()])

        assert scaled == [0.5]
        assert runtime._bucket_sync_epoch is None
        assert runtime._bucket_sync_started is False

    def test_sample_weighted_gradient_is_normalized_once_globally(self, monkeypatch):
        layout = NonuniformParallelLayout.from_dict(_layout_v2_dict())
        topology = layout.build_topology(untied_embeddings=True)
        runtime = NonuniformParallelRuntime(
            topology=topology,
            metadata=topology.metadata_for_rank(0),
            pp_group=LogicalPipelineGroup(pipeline_rank=0, pipeline_size=2),
            process_groups=NonuniformParallelProcessGroups(
                tp=None,
                cp=None,
                dp=None,
                mp=None,
                stage_leaders=None,
                last_stage_leaders=None,
                pipeline_leaders=None,
                singleton=None,
            ),
            pg_collection=None,
        )

        class FakeConfig:
            timers = None
            calculate_per_token_loss = False
            average_loss_across_microbatches = False
            num_moe_experts = None
            mtp_num_layers = None
            experimental_attention_variant = None
            experimental_attention_variant_loss_scale_func = None
            moe_router_enable_expert_bias = False
            moe_router_load_balancing_type = "none"

        config = FakeConfig()

        def replica_gradient(num_microbatches, coefficients):
            parameter = torch.tensor(1.0, requires_grad=True)
            for coefficient in coefficients:
                loss, _ = forward_step_calc_loss(
                    model=None,
                    output_tensor=parameter * coefficient,
                    loss_func=lambda output: (
                        output,
                        torch.tensor(1),
                        {"lm loss": output.detach().view(1)},
                    ),
                    config=config,
                    vp_stage=None,
                    collect_non_loss_data=False,
                    num_microbatches=num_microbatches,
                    forward_data_store=[],
                    cp_group_size=1,
                    is_last_stage=True,
                )
                loss.backward()
            return parameter.grad

        replica_0_grad = replica_gradient(8, range(1, 9))
        replica_1_grad = replica_gradient(5, range(9, 14))
        model_grad = torch.zeros(())

        class FakeModel:
            def finish_grad_sync(self, force_all_reduce=False):
                pass

            def scale_gradients(self, scaling):
                model_grad.mul_(scaling)

            def modules(self):
                return []

        monkeypatch.setattr(
            "megatron.core.nonuniform_parallel.get_model_config", lambda model: config
        )
        model_grad.copy_(replica_0_grad + replica_1_grad)

        runtime.finalize_model_grads([FakeModel()])

        torch.testing.assert_close(model_grad, torch.tensor(sum(range(1, 14)) / 13))
