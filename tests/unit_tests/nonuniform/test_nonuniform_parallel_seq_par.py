# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""P2.5 sequence-parallel oracle tests: C5 reshard primitive, boundary
tensor resharder, and activation-sharded partial-sum gradient sync.

Three layers:

* Pure-python oracle for the C5 segment planner: destination coverage,
  replicated-source origin, equal-degree mirror degeneration, and the
  all_to_all split folding.
* Multi-process gloo equivalence for the boundary exchange: a heterogeneous
  tp2 -> tp4 stage boundary moves sequence slices pairwise through the C5
  production NonuniformPipelineCommunicator, in both directions.
* Multi-process gloo equivalence for activation-sharded gradients: a norm
  parameter carrying ``sequence_parallel`` reduces its partial sums through
  the window aux region (TP-group fused all-reduce), matching the upstream
  ``_allreduce_non_tensor_model_parallel_grads`` SUM semantics.
"""

import os
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

if os.environ.get("NU_ORACLE_STRIP_EXT"):
    sys.path[:] = [p for p in sys.path if "python311-ext" not in p]
    for _te_name in ("transformer_engine", "transformer_engine_torch"):
        sys.modules[_te_name] = None

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from megatron.core.nonuniform_parallel import (IntervalShardPlan,
                                               NonuniformParallelLayout,
                                               NonuniformParallelProcessGroups,
                                               NonuniformParallelRuntime)
from megatron.core.nonuniform_parallel_layout import LogicalPipelineGroup
from megatron.core.nonuniform_parallel_p2p import \
    NonuniformPipelineCommunicator
from megatron.core.nonuniform_parallel_reshard import (
    TensorPartition, build_reshard_segments, rank_logical_range,
    segments_all_to_all_splits)

_REPO_ROOT = Path(__file__).resolve().parents[3]
# Every outer pytest rank spawns a complete oracle world of its own, so the
# port base has to differ per outer rank: one shared base puts all rank groups
# on the same port, where they contend for the bind instead of rendezvousing
# inside their own world. The offset window holds this file's spawn count with
# room to spare.
_FREE_PORT = [29761 + int(os.environ.get("RANK", "0")) * 64]


def _init_gloo(rank, world_size, port):
    # Spawned oracle workers form their own world, independent of torchrun.
    os.environ["TORCHELASTIC_USE_AGENT_STORE"] = "False"
    os.environ.update(
        MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world_size)
    )
    dist.init_process_group("gloo", rank=rank, world_size=world_size)


class TestC5ReshardPrimitiveOracle:
    """Pure-python segment planning against a naive range oracle."""

    @staticmethod
    def _oracle_segments(total, src, dst):
        segments = []
        for dst_pos in range(1 if dst.axis is None else dst.degree):
            dst_start, dst_end = dst.position_range(total, dst_pos)
            for src_pos in range(1 if src.axis is None else src.degree):
                src_start, src_end = src.position_range(total, src_pos)
                lo, hi = max(src_start, dst_start), min(src_end, dst_end)
                if hi > lo:
                    segments.append((src_pos, dst_pos, lo - src_start, lo - dst_start, hi - lo))
        return segments

    def test_sharded_to_sharded_matches_oracle(self):
        for src_degree in (1, 2, 3, 4):
            for dst_degree in (1, 2, 3, 5):
                for total in (0, 1, 7, 24, 25):
                    segments = build_reshard_segments(
                        total, TensorPartition.sharded(src_degree), TensorPartition.sharded(dst_degree)
                    )
                    assert [
                        (s.src_position, s.dst_position, s.src_start, s.dst_start, s.length)
                        for s in segments
                    ] == self._oracle_segments(
                        total, TensorPartition.sharded(src_degree), TensorPartition.sharded(dst_degree)
                    )

    def test_destination_covered_exactly_once(self):
        # dst_start is relative to the destination position's local buffer, so
        # map coverage through the destination partition's logical ranges.
        for src_degree, dst_degree, total in ((2, 3, 25), (5, 2, 101), (4, 4, 64)):
            dst = TensorPartition.sharded(dst_degree)
            segments = build_reshard_segments(
                total, TensorPartition.sharded(src_degree), dst
            )
            covered = [0] * total
            for segment in segments:
                logical_start = dst.position_range(total, segment.dst_position)[0]
                for offset in range(segment.length):
                    covered[logical_start + segment.dst_start + offset] += 1
            assert all(count == 1 for count in covered), (src_degree, dst_degree, total)

    def test_replicated_source_originates_only_from_position_zero(self):
        segments = build_reshard_segments(
            12, TensorPartition.replicated(), TensorPartition.sharded(3)
        )
        assert [(s.src_position, s.dst_position, s.length) for s in segments] == [
            (0, 0, 4),
            (0, 1, 4),
            (0, 2, 4),
        ]

    def test_equal_degree_degenerates_to_mirror_segments(self):
        segments = build_reshard_segments(
            16, TensorPartition.sharded(4), TensorPartition.sharded(4)
        )
        assert [(s.src_position, s.dst_position, s.src_start, s.length) for s in segments] == [
            (0, 0, 0, 4),
            (1, 1, 0, 4),
            (2, 2, 0, 4),
            (3, 3, 0, 4),
        ]

    def test_splits_folding_counts_segments_per_pair(self):
        segments = build_reshard_segments(
            10, TensorPartition.sharded(2), TensorPartition.sharded(3)
        )
        send, recv = segments_all_to_all_splits(segments, src_degree=2, dst_degree=3)
        assert sum(send) == 10 and sum(recv) == 10
        assert len(send) == len(recv) == 6

    def test_rank_logical_range_floor_division(self):
        assert rank_logical_range(10, 3, 0) == (0, 4)
        assert rank_logical_range(10, 3, 1) == (4, 7)
        assert rank_logical_range(10, 3, 2) == (7, 10)
        assert rank_logical_range(0, 4, 2) == (0, 0)


@pytest.mark.parametrize("overlap", [False, True])
def test_schedule_send_retains_storage_until_completion(monkeypatch, overlap):
    from test_nonuniform_parallel_grad_exchange import \
        _build_runtime_for_layout

    monkeypatch.setattr(
        "megatron.core.nonuniform_parallel.nonuniform_parallel_distributed_rank", lambda rank: rank
    )

    layout = NonuniformParallelLayout.from_dict({
        "version": 2, "replicas": [{"num_microbatches": 8, "stages": [
            {"layers": [0, 1], "tp_size": 1, "ranks": [0]},
            {"layers": [1, 2], "tp_size": 1, "ranks": [1]},
        ]}],
    })
    runtime = _build_runtime_for_layout(layout, 0)
    config = SimpleNamespace(sequence_parallel=True, overlap_p2p_comm=overlap,
                             variable_seq_lengths=False, pipeline_dtype=torch.float32)
    comm = NonuniformPipelineCommunicator(runtime, config, boundary_logical_shape=(2, 1, 1))
    monkeypatch.setattr(comm, "_p2p_group", lambda *, outgoing: None)
    completed = []
    monkeypatch.setattr(dist, "P2POp", lambda op, tensor, peer, group=None:
                        SimpleNamespace(op=op, tensor=tensor, peer=peer, group=group))

    def send(tensor, peer, group=None):
        value = tensor[0].item()
        def wait():
            torch.testing.assert_close(tensor, torch.full((2,), value))
            completed.append(value)
        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(dist, "isend", send)
    monkeypatch.setattr(dist, "batch_isend_irecv", lambda ops:
                        [op.op(op.tensor, op.peer, group=op.group) for op in ops])
    for index in range(8):
        output = torch.full((2, 1, 1), float(index))
        comm.send_forward(output, False)
        # Mirrors deallocate_output_tensor(): the transport must retain the
        # original storage, not the schedule's mutable Tensor object.
        output.data = torch.empty(1)
        assert len(comm._pending_sends) <= comm._stream_pool_depth
        if index == 0:
            assert completed == ([] if overlap else [0.0])
    comm.finish_sends()
    assert completed == list(map(float, range(8)))
    assert not comm._pending_sends


def _boundary_worker(rank, port, result_queue, src_degree=2, dst_degree=4,
                     sharded=True, overlap=False):
    from test_nonuniform_parallel_grad_exchange import \
        _build_runtime_for_layout

    _init_gloo(rank, src_degree + dst_degree, port)
    try:
        layout = NonuniformParallelLayout.from_dict({
            "version": 2, "replicas": [{"num_microbatches": 4, "stages": [
                {"layers": [0, 1], "tp_size": src_degree, "ranks": list(range(src_degree))},
                {"layers": [1, 2], "tp_size": dst_degree,
                 "ranks": list(range(src_degree, src_degree + dst_degree))},
            ]}],
        })
        runtime = _build_runtime_for_layout(layout, rank)
        for ranks in runtime._boundary_group_specs(runtime.topology):
            runtime.process_groups.boundary_groups[ranks] = dist.new_group(list(ranks))
        for ranks in (list(range(src_degree)), list(range(src_degree, src_degree + dst_degree))):
            group = dist.new_group(ranks)
            if rank in ranks:
                object.__setattr__(runtime.process_groups, "tp", group)
        config = SimpleNamespace(sequence_parallel=sharded, overlap_p2p_comm=overlap,
                                 variable_seq_lengths=False, pipeline_dtype=torch.float32)
        shape = (24, 2, 3)
        comm = NonuniformPipelineCommunicator(runtime, config, boundary_logical_shape=shape)
        on_src = rank < src_degree
        degree = (src_degree if on_src else dst_degree) if sharded else 1
        position = runtime.metadata.stage_rank.tp_rank if sharded else 0
        full = torch.arange(144, dtype=torch.float32).view(shape)
        local = full.chunk(degree)[position].clone()

        # Drive the public 1F1B API, including a duplex backward/forward call.
        if on_src:
            grad = comm.send_forward_recv_backward(local, shape, False)
            torch.testing.assert_close(grad, (full + 100).chunk(degree)[position])
            comm.send_forward(local + 1, False)
        else:
            received = comm.recv_forward(shape, False)
            torch.testing.assert_close(received, local)
            received = comm.send_backward_recv_forward(local + 100, shape, False)
            torch.testing.assert_close(received, local + 1)
        comm.finish_sends()
        result_queue.put((rank, True, None))
    except Exception:
        import traceback
        result_queue.put((rank, False, traceback.format_exc()))
    finally:
        dist.destroy_process_group()


def _oracle_spawn_env():
    """Mask CUDA and strip TE for spawned oracle workers (see grad_exchange)."""

    repo_root = str(_REPO_ROOT)
    saved_env = {
        key: os.environ.get(key)
        for key in ("CUDA_VISIBLE_DEVICES", "PYTHONPATH", "NU_ORACLE_STRIP_EXT")
    }
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(Path(repo_root, "Megatron-LM")), repo_root]
    )
    os.environ["NU_ORACLE_STRIP_EXT"] = "1"
    return saved_env


def _restore_spawn_env(saved_env):
    for key, value in saved_env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def _spawn_oracle(worker, world_size, rounds):
    _FREE_PORT[0] += 1
    result_queue = mp.get_context("spawn").Queue()
    processes = [
        mp.get_context("spawn").Process(
            target=worker,
            args=(rank, _FREE_PORT[0], result_queue),
        )
        for rank in range(world_size)
    ]
    for process in processes:
        process.start()
    try:
        results = [result_queue.get(timeout=120) for _ in range(world_size * rounds)]
        failures = [tb for _, ok, tb in results if not ok]
        assert not failures, "worker failure:\n" + "\n".join(failures)
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=10)


class TestBoundaryReshardGlooOracle:
    @pytest.mark.parametrize("widths", [(2, 4), (4, 2), (1, 2), (2, 1)])
    @pytest.mark.parametrize("sharded", [False, True])
    @pytest.mark.parametrize("overlap", [False, True])
    def test_heterogeneous_boundary_exchange_both_directions(self, widths, sharded, overlap):
        saved_env = _oracle_spawn_env()
        try:
            _spawn_oracle(partial(_boundary_worker, src_degree=widths[0], dst_degree=widths[1],
                                  sharded=sharded, overlap=overlap), sum(widths), 1)
        finally:
            _restore_spawn_env(saved_env)


def _activation_sharded_worker(rank, port, result_queue, widths):
    from test_nonuniform_parallel_grad_exchange import (
        _build_runtime_for_layout, _layout_dict)

    _init_gloo(rank, sum(widths), port)
    try:
        replicas = [list(range(widths[0])), list(range(widths[0], sum(widths)))]
        layout = NonuniformParallelLayout.from_dict(_layout_dict(replicas))
        runtime = _build_runtime_for_layout(layout, rank)
        for ranks in replicas:
            group = dist.new_group(ranks)
            if rank in ranks:
                object.__setattr__(runtime.process_groups, "tp", group)
                object.__setattr__(runtime.process_groups, "nonuniform_parallel_reshard_post", group)
                object.__setattr__(runtime.process_groups, "nonuniform_parallel_reshard_pre", group)
        family_groups = tuple(dist.new_group([ranks[pos] for ranks in replicas])
                              for pos in range(min(widths)))
        object.__setattr__(runtime.process_groups, "sync_interval_groups", (family_groups,))
        tp_rank = runtime.metadata.stage_rank.tp_rank
        plans = []
        parameters = []
        for index, path in enumerate(("input_layernorm.weight", "input_layernorm.bias",
                                      "mlp.linear_fc2.bias")):
            param = torch.nn.Parameter(torch.zeros(6))
            # Plain replicated gradients are identical inside each TP stage.
            partial_sum = float(rank + 1) if index < 2 else float(replicas[rank >= widths[0]][0] + 1)
            param.grad = torch.full((6,), partial_sum * (index + 1))
            plan = IntervalShardPlan(
                semantic_id=runtime._semantic_id_for_param_name("decoder.layers.0." + path),
                interval_idx=0, logical_shape=(6,), dtype=torch.float32,
                partition_dim=None, partition_stride=1,
                comp_tp_size=runtime.metadata.stage_rank.local_tp_size,
                sync_degree=min(widths), sync_rank=tp_rank if tp_rank < min(widths) else None,
                activation_sharded=index < 2,
            )
            plans.append(plan)
            parameters.append(param)
            runtime._plan_to_param[plan] = param
        runtime._ordered_sync_plans = tuple(plans)
        runtime._build_grad_exchange_schedule()
        bucket = SimpleNamespace()
        runtime._bucket_group_to_plans[id(bucket)] = tuple(plans)
        handle = runtime._nonuniform_parallel_presync_bucket_group(
            bucket, async_op=False, force_all_reduce=False)
        if handle is not None:
            handle.wait()
        for index, param in enumerate(parameters):
            expected = (sum(range(1, sum(widths) + 1)) if index < 2
                        else sum(ranks[0] + 1 for ranks in replicas)) * (index + 1)
            torch.testing.assert_close(param.grad, torch.full((6,), float(expected)))
        result_queue.put((rank, True, None))
    except Exception:
        import traceback
        result_queue.put((rank, False, traceback.format_exc()))
    finally:
        dist.destroy_process_group()


class TestActivationShardedGradSyncGlooOracle:
    @pytest.mark.parametrize("widths", [(2, 2), (1, 2), (2, 3)])
    def test_partial_sums_reduce_across_tp_and_replicas(self, widths):
        saved_env = _oracle_spawn_env()
        try:
            _spawn_oracle(partial(_activation_sharded_worker, widths=widths), sum(widths), 1)
        finally:
            _restore_spawn_env(saved_env)


# ---------------------------------------------------------------------------
# Multi-replica x multi-interval family-AR oracle (production uniform layout:
# two replicas, two stages each, tp2 — cross-replica family sums over BOTH
# intervals, embedding on the first stage, output on the last).
# ---------------------------------------------------------------------------


def _multi_interval_worker(rank, port, result_queue):
    """Two replicas x two stages x tp2, cross-replica family sums on both
    intervals (production uniform-layout geometry)."""

    from test_nonuniform_parallel_grad_exchange import _FakeModel
    from test_nonuniform_parallel_grad_exchange import \
        _init_gloo as _gx_init_gloo
    from test_nonuniform_parallel_grad_exchange import (_patch_a2a_for_gloo,
                                                        _sync_model)

    _gx_init_gloo(rank, 8, port)
    try:
        _patch_a2a_for_gloo()
        layout = NonuniformParallelLayout.from_dict(
            {
                "version": 2,
                "replicas": [
                    {
                        "num_microbatches": 32,
                        "stages": [
                            {"layers": [0, 2], "tp_size": 2, "ranks": [0, 1]},
                            {"layers": [2, 4], "tp_size": 2, "ranks": [2, 3]},
                        ],
                    },
                    {
                        "num_microbatches": 32,
                        "stages": [
                            {"layers": [0, 2], "tp_size": 2, "ranks": [4, 5]},
                            {"layers": [2, 4], "tp_size": 2, "ranks": [6, 7]},
                        ],
                    },
                ],
            }
        )
        topology = layout.build_topology(untied_embeddings=True)
        args = SimpleNamespace(
            nonuniform_parallel_topology=topology,
            nonuniform_parallel_rank=layout.stage_rank(rank),
            rank=rank,
            transformer_impl="local",
            sequence_parallel=False,
            context_parallel_size=1,
            num_experts=None,
            nonuniform_parallel_exchange_window_cap_mb=512,
            nonuniform_parallel_exchange_ring_depth=2,
        )
        runtime = NonuniformParallelRuntime.from_args(args)
        stage_rank = runtime.metadata.stage_rank
        first_stage = stage_rank.stage_id == 0
        tp_size = stage_rank.local_tp_size
        tp_rank = stage_rank.tp_rank

        # Family partners share the interval; partners by (interval, tp_rank):
        # interval 0 tp0 -> (0, 4), tp1 -> (1, 5); interval 1 -> (2, 6), (3, 7).
        interval = 0 if first_stage else 1
        partner_rank = {0: 4, 1: 5, 2: 6, 3: 7, 4: 0, 5: 1, 6: 2, 7: 3}[rank]

        # Stage-local parameter names: layer ids resolve through each
        # stage's layer_start (stage 1 locals 0/1 -> globals 2/3).
        specs = {
            "embedding.word_embeddings.weight": ((16,), 0),
            "decoder.layers.0.mlp.linear_fc1.weight": ((16,), 0),
            "decoder.layers.0.input_layernorm.weight": ((4,), None),
            "decoder.final_layernorm.weight": ((4,), None),
        }
        if first_stage:
            # final_layernorm lives on the LAST stage (interval 1).
            specs.pop("decoder.final_layernorm.weight")
        else:
            specs.pop("embedding.word_embeddings.weight")
            # second-interval decoder layer (local name, global layer 2)
            specs["decoder.layers.0.mlp.linear_fc2.weight"] = ((16,), 0)

        parameters = {}
        for name, (full_shape, dim) in specs.items():
            local_shape = list(full_shape)
            if dim is not None:
                local_shape[dim] = full_shape[dim] // tp_size
            param = torch.nn.Parameter(torch.zeros(local_shape))
            if dim is not None:
                param.tensor_model_parallel = True
                param.partition_dim = dim
                param.partition_stride = 1
            base = torch.arange(param.numel(), dtype=torch.float32).view(local_shape)
            param.grad = base * (stage_rank.replica_id + 1) + float(rank)
            parameters[name] = param

        model = _FakeModel(parameters)
        _sync_model(runtime, model)

        # NOTE: _sync_model drives the bucket path only; finalize's global
        # 1/total_num_microbatches scaling is not part of this oracle.
        for name, param in parameters.items():
            full_shape, dim = specs[name]
            grad = param.grad.view(-1)
            if dim is not None:
                # NO_EXCHANGE geometry: the shard IS the owned slice; the
                # family AR sums both replicas' partials over that slice.
                # The worker fills arange(numel) (no slice offset), so the
                # sum is arange*3 + self_rank + partner_rank.
                base = torch.arange(param.numel(), dtype=torch.float32)
                expected = base * 3.0 + rank + partner_rank
            else:
                # Replicated: sync-0 members (tp_rank 0 of each family stage)
                # sum; the result broadcasts to the tp partner.
                # The family AR runs on the interval's sync-0 group: each
                # replica's TP leader. Non-leaders receive via broadcast.
                my_leader = rank - tp_rank
                leader_pair = (0, 4) if interval == 0 else (2, 6)
                sync0_peer = leader_pair[0] if my_leader == leader_pair[1] else leader_pair[1]
                sync0_self = my_leader
                base = torch.arange(param.numel(), dtype=torch.float32)
                replica_of = {0: 0, 1: 0, 2: 0, 3: 0, 4: 1, 5: 1, 6: 1, 7: 1}
                expected = (
                    base * (replica_of[sync0_self] + 1)
                    + float(sync0_self)
                    + base * (replica_of[sync0_peer] + 1)
                    + float(sync0_peer)
                )
            assert torch.allclose(grad, expected, rtol=1e-5, atol=1e-6), (
                f"rank {rank} {name}: got {grad[:4]} want {expected[:4]}"
            )
        result_queue.put((rank, True, None))
    except Exception:
        import traceback

        result_queue.put((rank, False, traceback.format_exc()))
    finally:
        dist.destroy_process_group()


class TestMultiReplicaMultiIntervalFamilyOracle:
    def test_two_replicas_two_stages_family_sums(self):
        saved_env = _oracle_spawn_env()
        try:
            _spawn_oracle(_multi_interval_worker, world_size=8, rounds=1)
        finally:
            _restore_spawn_env(saved_env)
