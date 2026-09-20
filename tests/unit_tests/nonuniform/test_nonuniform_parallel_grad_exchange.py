# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Regression nails for the chunked window/slot-pool gradient exchange engine.

Two layers:

* Single-process protocol nails (fake streams/events): per-window event pairing,
  ring chaining at slot depth K, pool memory bound, chunk coverage, window dtype
  purity, mixed-interval AR grouping, and zero-exchange members (F3).
* Multi-process oracle equivalence on gloo: the real runtime drives full
  gradient synchronization through a faithful p2p emulation of
  ``all_to_all_single`` with uneven splits (gloo's native a2a forbids uneven
  splits, so the transport is swapped only at the dist boundary — the engine
  under test is the production code path). Cases cover tp2/tp6, the
  non-divisible tp6/tp4 family, mixed DIRECT/STAGED replicas in one family,
  strided and row-parallel (partition_dim>0) parameters, replicated and
  no-reshard members, grad accumulation over multiple microbatches, and >=3
  steps of ring-slot reuse.
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

# Oracle workers run with CUDA masked; transformer_engine hard-initializes a
# device at import time (its triton blockwise module queries device
# properties) and would die there, killing the spawn child before it can
# report. The parent sets NU_ORACLE_STRIP_EXT before spawning, and this
# module-level strip runs before the first megatron import in the child.
# ``sys.modules[name] = None`` is CPython's documented way to force an import
# error, steering megatron.core.utils into its ``except ImportError`` path
# (tex = None) without faking any TE API.
if os.environ.get("NU_ORACLE_STRIP_EXT"):
    sys.path[:] = [p for p in sys.path if "python311-ext" not in p]
    for _te_name in ("transformer_engine", "transformer_engine_torch"):
        sys.modules[_te_name] = None

import megatron.core.nonuniform_parallel as nonuniform_parallel
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from megatron.core.nonuniform_parallel import (GradExchangeChunk,
                                               GradExchangeMode,
                                               GradExchangeWindow,
                                               IntervalShardPlan,
                                               LogicalPipelineGroup,
                                               NonuniformParallelLayout,
                                               NonuniformParallelProcessGroups,
                                               NonuniformParallelRuntime,
                                               _GradExchangeSlotPool)

_REPO_ROOT = Path(__file__).resolve().parents[3]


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
            # Placeholder groups indexed [interval][sync_rank]; collectives
            # are stubbed in these single-process protocol tests.
            sync_interval_groups=tuple(
                (None,) * len(interval_groups)
                for interval_groups in topology.sync_interval_rank_groups
            ),
        ),
        pg_collection=None,
    )


def _layout_dict(ranks_per_replica, layers=(0, 1), num_microbatches=4):
    return {
        "version": 2,
        "replicas": [
            {
                "num_microbatches": num_microbatches,
                "stages": [{"layers": list(layers), "tp_size": len(ranks), "ranks": ranks}],
            }
            for ranks in ranks_per_replica
        ],
    }


# ---------------------------------------------------------------------------
# Single-process protocol nails
# ---------------------------------------------------------------------------


class _FakeEvent:
    def __init__(self, name):
        self.name = name

    # no-op Event surface: under a CUDA-enabled host the bucket work handle
    # hands these to a real torch.cuda.Stream, which only needs wait().
    def wait(self, stream=None):
        return None

    def record(self, stream=None):
        return None

    def query(self):
        return True

    def synchronize(self):
        return None


class _FakeStream:
    def __init__(self, name):
        self.name = name
        self.waited = []

    def wait_event(self, event):
        self.waited.append(event.name if isinstance(event, _FakeEvent) else str(event))


class _FakeStreamContext:
    def __init__(self, stream):
        self.stream = stream

    def __enter__(self):
        pass

    def __exit__(self, exc_type, exc, tb):
        pass


def _make_param(name, *, shape, partition_dim, stride=1, logical_axis=None, grad=None):
    param = torch.nn.Parameter(torch.zeros(shape) if grad is None else grad.clone())
    if partition_dim is not None:
        param.tensor_model_parallel = True
        param.partition_dim = partition_dim
        param.partition_stride = stride
    param.grad = torch.zeros(shape) if grad is None else grad.clone()
    return param


def _plan_for(
    runtime, name, *, logical_shape, dtype, partition_dim, stride, tp_size, sync_degree, sync_rank, interval_idx=0
):
    return IntervalShardPlan(
        semantic_id=runtime._semantic_id_for_param_name(name),
        interval_idx=interval_idx,
        logical_shape=logical_shape,
        dtype=dtype,
        partition_dim=partition_dim,
        partition_stride=stride,
        comp_tp_size=tp_size,
        sync_degree=sync_degree,
        sync_rank=sync_rank,
    )


class TestGradExchangeProtocolNails:
    def _runtime_with_two_tp_shard_kinds(self, cap_bytes):
        """tp2/sync1 rank-0 runtime with one dim-0 (DIRECT) and one dim-1
        (STAGED) parameter sharing a window."""
        layout = NonuniformParallelLayout.from_dict(_layout_dict([[0, 1]]))
        runtime = _build_runtime_for_layout(layout, rank=0)
        column = _make_param(
            "decoder.layers.0.mlp.linear_fc1.weight", shape=(8,), partition_dim=0
        )
        row = _make_param(
            "decoder.layers.0.mlp.linear_fc2.weight", shape=(4, 6), partition_dim=1
        )
        row_logical = list(row.data.shape)
        row_logical[1] *= 2
        plans = (
            _plan_for(
                runtime,
                "decoder.layers.0.mlp.linear_fc1.weight",
                logical_shape=(16,),
                dtype=torch.float32,
                partition_dim=0,
                stride=1,
                tp_size=2,
                sync_degree=1,
                sync_rank=0,
            ),
            _plan_for(
                runtime,
                "decoder.layers.0.mlp.linear_fc2.weight",
                logical_shape=tuple(row_logical),
                dtype=torch.float32,
                partition_dim=1,
                stride=1,
                tp_size=2,
                sync_degree=1,
                sync_rank=0,
            ),
        )
        runtime._plan_to_param = dict(zip(plans, (column, row)))
        runtime._ordered_sync_plans = plans
        return runtime, plans, (column, row)

    def test_mixed_interval_window_groups_ar_by_interval_and_sync_rank(self):
        """Plans from different intervals (different sync groups) may share a
        window; each chunk's AR still resolves its own (interval, sync_rank)
        group, in static order."""
        layout = NonuniformParallelLayout.from_dict(_layout_dict([[0, 1], [2, 3]]))
        runtime = _build_runtime_for_layout(layout, rank=0)
        # interval 0 (tp2 family) and interval 1 (tp2 family): both sync_degree 2
        plan0 = _plan_for(
            runtime,
            "decoder.layers.0.mlp.linear_fc1.weight",
            logical_shape=(16,),
            dtype=torch.float32,
            partition_dim=0,
            stride=1,
            tp_size=2,
            sync_degree=2,
            sync_rank=0,
        )
        plan1 = _plan_for(
            runtime,
            "decoder.layers.1.mlp.linear_fc1.weight",
            logical_shape=(16,),
            dtype=torch.float32,
            partition_dim=0,
            stride=1,
            tp_size=2,
            sync_degree=2,
            sync_rank=1,
            interval_idx=1,
        )
        param0 = _make_param("decoder.layers.0.mlp.linear_fc1.weight", shape=(8,), partition_dim=0)
        param1 = _make_param("decoder.layers.1.mlp.linear_fc1.weight", shape=(8,), partition_dim=0)
        runtime._plan_to_param = {plan0: param0, plan1: param1}
        runtime._ordered_sync_plans = (plan0, plan1)
        runtime._build_grad_exchange_schedule()

        run_specs = [
            (run.interval_idx, run.sync_rank)
            for window in runtime._grad_exchange_windows
            for run in window.ar_runs
        ]
        assert run_specs == [(0, 0), (1, 1)]

        ar_count = {"n": 0}

        def spy(tensor, *, group, async_op=False):
            ar_count["n"] += 1
            return None

        # plan1 fabricates interval_idx=1 beyond this layout's single family;
        # collectives are stubbed, so placeholder groups keep indexing valid.
        object.__setattr__(
            runtime.process_groups, "sync_interval_groups", ((None, None), (None, None))
        )
        runtime._all_reduce_sync = spy
        bucket_group = SimpleNamespace()
        runtime._bucket_group_to_plans[id(bucket_group)] = (plan0, plan1)
        runtime._nonuniform_parallel_presync_bucket_group(
            bucket_group, async_op=True, force_all_reduce=False
        ).wait()

        assert ar_count["n"] == 2

    def test_no_exchange_and_replicated_plans_stay_in_dispatch_order(self):
        """F3 nail: sync_degree==tp plans (AR directly on main_grad) and
        replicated plans (leader AR + broadcast) remain zero-exchange members
        of the window sequence."""
        layout = NonuniformParallelLayout.from_dict(_layout_dict([[0, 1, 2, 3]]))
        runtime = _build_runtime_for_layout(layout, rank=0)
        tp_size = 4
        no_exchange = _plan_for(
            runtime,
            "decoder.layers.0.mlp.linear_fc1.weight",
            logical_shape=(16,),
            dtype=torch.float32,
            partition_dim=0,
            stride=1,
            tp_size=tp_size,
            sync_degree=tp_size,
            sync_rank=0,
        )
        replicated = _plan_for(
            runtime,
            "decoder.layers.0.input_layernorm.weight",
            logical_shape=(4,),
            dtype=torch.float32,
            partition_dim=None,
            stride=1,
            tp_size=tp_size,
            sync_degree=tp_size,
            sync_rank=0,
        )
        param_a = _make_param("decoder.layers.0.mlp.linear_fc1.weight", shape=(4,), partition_dim=0)
        param_b = _make_param(
            "decoder.layers.0.input_layernorm.weight", shape=(4,), partition_dim=None
        )
        runtime._plan_to_param = {no_exchange: param_a, replicated: param_b}
        runtime._ordered_sync_plans = (no_exchange, replicated)
        runtime._build_grad_exchange_schedule()

        window = runtime._grad_exchange_windows[0]
        modes = [chunk.mode for chunk in window.chunks]
        assert modes == [GradExchangeMode.NO_EXCHANGE, GradExchangeMode.REPLICATED]
        # Both plans stage their whole gradients into the sync section.
        assert window.slot_numel == 4 + 4
        runs = window.ar_runs
        assert len(runs) == 1
        assert (runs[0].interval_idx, runs[0].sync_rank) == (0, 0)
        assert runs[0].plan_count == 2
        assert runs[0].numel == 4 + 4

        ar_numels = []
        runtime._all_reduce_sync = (
            lambda tensor, *, group, async_op=False: ar_numels.append(tensor.numel()) or None
        )
        broadcasts = []
        runtime._dispatch_replicated_post_broadcast = (
            lambda grad, async_op: broadcasts.append(True) or None
        )
        bucket_group = SimpleNamespace()
        runtime._bucket_group_to_plans[id(bucket_group)] = (no_exchange, replicated)
        runtime._nonuniform_parallel_presync_bucket_group(
            bucket_group, async_op=True, force_all_reduce=False
        ).wait()
        # One fused AR over both staged operands, then the replicated bcast.
        assert ar_numels == [4 + 4]
        assert broadcasts == [True]

    def test_stride_chunks_cover_stride_groups_exactly_once(self):
        layout = NonuniformParallelLayout.from_dict(_layout_dict([[0, 1]]))
        runtime = _build_runtime_for_layout(layout, rank=0)
        param = _make_param(
            "decoder.layers.0.mlp.linear_fc1.weight", shape=(6,), partition_dim=0, stride=3
        )
        plan = _plan_for(
            runtime,
            "decoder.layers.0.mlp.linear_fc1.weight",
            logical_shape=(12,),
            dtype=torch.float32,
            partition_dim=0,
            stride=3,
            tp_size=2,
            sync_degree=1,
            sync_rank=0,
        )
        runtime._plan_to_param = {plan: param}
        runtime._ordered_sync_plans = (plan,)
        # cap below one stride group (4 elems * 4 bytes) -> one chunk per group
        runtime._exchange_window_cap_bytes = 8
        runtime._build_grad_exchange_schedule()

        chunks = [
            chunk
            for window in runtime._grad_exchange_windows
            for chunk in window.chunks
            if chunk.plan == plan
        ]
        covered = sorted(
            (chunk.axis_start, chunk.axis_length) for chunk in chunks
        )
        assert covered == [(0, 1), (1, 1), (2, 1)]
        assert all(chunk.mode is GradExchangeMode.STAGED for chunk in chunks)

    def test_chunk_boundaries_are_rank_invariant(self):
        """Same logical shapes + cap => identical chunk boundaries on every
        reshard rank regardless of local TP size / ownership. The min-TP
        replica (sync_degree == local tp) stays a single NO_EXCHANGE chunk."""
        ranks_per_replica = [[0, 1, 2, 3], [4, 5, 6, 7, 8, 9], [10, 11, 12, 13, 14, 15]]
        layout = NonuniformParallelLayout.from_dict(_layout_dict(ranks_per_replica))
        boundaries = []
        min_tp_modes = set()
        for rank in range(16):
                runtime = _build_runtime_for_layout(layout, rank)
                local_tp = runtime.metadata.stage_rank.local_tp_size
                full_axis = 24
                param = _make_param(
                    "decoder.layers.0.mlp.linear_fc1.weight",
                    shape=(full_axis // local_tp,),
                    partition_dim=0,
                )
                plan = _plan_for(
                    runtime,
                    "decoder.layers.0.mlp.linear_fc1.weight",
                    logical_shape=(full_axis,),
                    dtype=torch.float32,
                    partition_dim=0,
                    stride=1,
                    tp_size=local_tp,
                    sync_degree=4,
                    sync_rank=(
                        runtime.metadata.stage_rank.tp_rank
                        if runtime.metadata.stage_rank.tp_rank < 4
                        else None
                    ),
                )
                runtime._plan_to_param = {plan: param}
                runtime._ordered_sync_plans = (plan,)
                runtime._exchange_window_cap_bytes = 8 * 4  # 8 float32
                runtime._build_grad_exchange_schedule()
                chunks = [
                    chunk
                    for window in runtime._grad_exchange_windows
                    for chunk in window.chunks
                ]
                if rank < 4:
                    min_tp_modes.update(chunk.mode for chunk in chunks)
                    continue
                boundaries.append(
                    tuple((chunk.axis_start, chunk.axis_length) for chunk in chunks)
                )
        assert min_tp_modes == {GradExchangeMode.NO_EXCHANGE}
        assert len(set(boundaries)) == 1
        # cap 8 elements over axis 24 -> 3 chunks with floor-division boundaries
        assert boundaries[0] == ((0, 8), (8, 8), (16, 8))

    def test_windows_are_dtype_pure_and_budget_bounded(self):
        layout = NonuniformParallelLayout.from_dict(_layout_dict([[0, 1]]))
        runtime = _build_runtime_for_layout(layout, rank=0)
        plans = []
        params = {}
        specs = [
            ("decoder.layers.0.mlp.linear_fc1.weight", (16,), torch.float32),
            ("decoder.layers.0.mlp.linear_fc2.weight", (16,), torch.bfloat16),
            ("decoder.layers.0.input_layernorm.weight", (16,), torch.bfloat16),
        ]
        for name, shape, dtype in specs:
            param = _make_param(name, shape=shape, partition_dim=0)
            param.data = torch.zeros(shape, dtype=dtype)
            param.grad = torch.zeros(shape, dtype=dtype)
            plans.append(
                _plan_for(
                    runtime,
                    name,
                    logical_shape=(32,),
                    dtype=dtype,
                    partition_dim=0,
                    stride=1,
                    tp_size=2,
                    sync_degree=1,
                    sync_rank=0,
                )
            )
            params[plans[-1]] = param
        runtime._plan_to_param = params
        runtime._ordered_sync_plans = tuple(plans)
        runtime._build_grad_exchange_schedule()

        windows = runtime._grad_exchange_windows
        for window in windows:
            assert all(
                chunk.plan.dtype is window.dtype for chunk in window.chunks
            )
        # float32 window, then the two bfloat16 plans share one window
        assert [window.dtype for window in windows] == [torch.float32, torch.bfloat16]
        assert len(windows[1].chunks) == 2

    def test_ring_slots_bound_memory_and_chain_events_at_depth(self):
        """Pool memory stays <= depth * cap per dtype; every slot-owning window
        records exactly one post event and waits exactly the previous window's
        event on its (dtype, residue) slot. Windows are plan-atomic, so the
        ring is driven by many small plans."""
        layout = NonuniformParallelLayout.from_dict(_layout_dict([[0, 1]]))
        runtime = _build_runtime_for_layout(layout, rank=0)
        params = []
        plans = []
        for idx in range(6):
            name = f"decoder.layers.{idx}.mlp.linear_fc1.weight"
            param = _make_param(name, shape=(8,), partition_dim=0)
            params.append(param)
            plans.append(
                _plan_for(
                    runtime,
                    name,
                    logical_shape=(16,),
                    dtype=torch.float32,
                    partition_dim=0,
                    stride=1,
                    tp_size=2,
                    sync_degree=1,
                    sync_rank=0,
                )
            )
        runtime._plan_to_param = dict(zip(plans, params))
        runtime._ordered_sync_plans = tuple(plans)
        runtime._exchange_window_cap_bytes = 4 * 4  # 4 float32
        runtime._build_grad_exchange_schedule()

        windows = runtime._grad_exchange_windows
        depth = runtime._grad_exchange_slot_pool.depth
        assert len(windows) > depth  # exercise ring reuse within one step

        post_stream = _FakeStream("post")
        pre_stream = _FakeStream("pre")
        sync_stream = _FakeStream("sync")
        event_seq = {"n": 0}
        post_records = []

        runtime._nonuniform_parallel_pre_reshard_stream = pre_stream
        runtime._nonuniform_parallel_grad_sync_stream = sync_stream
        runtime._nonuniform_parallel_post_reshard_stream = post_stream
        runtime._stream_context = lambda stream: _FakeStreamContext(stream)
        runtime._record_current_stream_event = lambda: _FakeEvent("grad_ready")

        def fake_record(stream):
            event_seq["n"] += 1
            event = _FakeEvent(f"{stream.name}_done_{event_seq['n']}")
            if stream is post_stream:
                post_records.append(event.name)
            return event

        runtime._record_stream_event = fake_record

        runtime._dispatch_chunk_pre_reshard = (
            lambda chunk, layout, slot, async_op: None
        )
        runtime._all_reduce_sync = lambda tensor, *, group, async_op=False: None
        runtime._dispatch_chunk_post_reshard = lambda chunk, layout, slot, async_op: None

        bucket_group = SimpleNamespace()
        runtime._bucket_group_to_plans[id(bucket_group)] = plans
        handle = runtime._nonuniform_parallel_presync_bucket_group(
            bucket_group, async_op=True, force_all_reduce=False
        )
        handle.wait()

        # exactly one post-stream record per dispatched window
        assert len(post_records) == len(windows)
        pool = runtime._grad_exchange_slot_pool
        # Plan-atomic windows may exceed the packing cap when one plan's own
        # footprint is larger; the hard pool bound is depth x (largest window).
        max_window_bytes = max(w.slot_numel for w in windows) * windows[0].dtype.itemsize
        total_bytes = sum(
            buffer.numel() * buffer.dtype.itemsize
            for buffers in pool._buffers.values()
            for buffer in buffers
            if buffer is not None
        )
        assert total_bytes <= depth * max_window_bytes

        # ring chain: pre stream waited one prior event per slot-owning window
        # after the first per residue
        slot_owning = [w for w in windows if w.slot_numel]
        expected_ring_waits = 0
        seen_residues = set()
        for window in slot_owning:
            residue = (window.dtype, window.window_id % depth)
            if residue in seen_residues:
                expected_ring_waits += 1
            seen_residues.add(residue)
        ring_waits = len(pre_stream.waited) - pre_stream.waited.count("grad_ready")
        assert ring_waits == expected_ring_waits

    def test_per_plan_post_done_is_its_window_event(self):
        """Plan-atomic windows: an oversized parameter chunks inside ONE window
        and its post_done is exactly that window's post event (per-plan
        contract for _finish_ready_sync_plans and the bucket work handle)."""
        layout = NonuniformParallelLayout.from_dict(_layout_dict([[0, 1]]))
        runtime = _build_runtime_for_layout(layout, rank=0)
        param = _make_param(
            "decoder.layers.0.mlp.linear_fc1.weight", shape=(24,), partition_dim=0
        )
        plan = _plan_for(
            runtime,
            "decoder.layers.0.mlp.linear_fc1.weight",
            logical_shape=(48,),
            dtype=torch.float32,
            partition_dim=0,
            stride=1,
            tp_size=2,
            sync_degree=1,
            sync_rank=0,
        )
        runtime._plan_to_param = {plan: param}
        runtime._ordered_sync_plans = (plan,)
        runtime._exchange_window_cap_bytes = 8 * 4  # 8 float32
        runtime._build_grad_exchange_schedule()

        windows = list(runtime._grad_exchange_windows)
        assert len(windows) == 1
        assert len(windows[0].chunks) == 6  # 48 elements / cap-8 chunks stay in-window

        runtime._nonuniform_parallel_pre_reshard_stream = None
        runtime._nonuniform_parallel_grad_sync_stream = None
        runtime._nonuniform_parallel_post_reshard_stream = None
        counter = {"n": 0}

        def fake_record(stream):
            counter["n"] += 1
            return _FakeEvent(f"post_{counter['n']}")

        runtime._record_stream_event = fake_record
        runtime._record_current_stream_event = lambda: _FakeEvent("ready")
        runtime._dispatch_chunk_pre_reshard = lambda chunk, layout, slot, async_op: None
        runtime._all_reduce_sync = lambda tensor, *, group, async_op=False: None
        runtime._dispatch_chunk_post_reshard = lambda chunk, layout, slot, async_op: None

        bucket_group = SimpleNamespace()
        runtime._bucket_group_to_plans[id(bucket_group)] = (plan,)
        runtime._nonuniform_parallel_presync_bucket_group(
            bucket_group, async_op=True, force_all_reduce=False
        ).wait()
        # 3 stream records for the single window; the last one is its post event
        assert runtime._plan_dispatch[plan].post_done_event.name == "post_3"


from torch.distributed import \
    get_process_group_ranks as nonuniform_parallel_dist_get_process_group_ranks


def _patch_a2a_for_gloo():
    """Swap dist.all_to_all_single for an uneven-split-faithful emulation.

    gloo's native alltoallv requires equal per-rank in/out totals, which the
    nonuniform exchange violates by construction, and gloo p2p isend/irecv
    matching proved order-sensitive between rank pairs. The emulation instead
    runs two all_gathers (split tables + padded send regions), which is
    ordering free, and asserts the receiver's expected splits match the
    sender's tables — a free consistency check on top. The engine under test
    stays on its production code path.
    """

    def fake_all_to_all_single(
        output, input, output_split_sizes=None, input_split_sizes=None, group=None, async_op=False
    ):
        group_rank = dist.get_rank(group=group)
        group_size = dist.get_world_size(group=group)
        if input_split_sizes is None:
            input_split_sizes = [input.numel() // group_size] * group_size
        if output_split_sizes is None:
            output_split_sizes = [output.numel() // group_size] * group_size
        real_ranks = tuple(
            nonuniform_parallel_dist_get_process_group_ranks(group)
        )
        my_table = torch.tensor(input_split_sizes or [0] * group_size, dtype=torch.long)
        tables = [torch.zeros(group_size, dtype=torch.long) for _ in range(group_size)]
        dist.all_gather(tables, my_table, group=group)
        send_flat = input.contiguous().view(-1)
        send_totals = [int(t.sum()) for t in tables]
        padded = torch.zeros(max(1, max(send_totals)), dtype=send_flat.dtype)
        padded.narrow(0, 0, send_flat.numel()).copy_(send_flat)
        gathered = [torch.empty_like(padded) for _ in range(group_size)]
        dist.all_gather(gathered, padded, group=group)
        output_flat = output.view(-1)
        out_cursor = 0
        for peer in range(group_size):
            expected = int(tables[peer][group_rank])
            assert expected == output_split_sizes[peer], (
                f"a2a split mismatch: me=real_pos {group_rank} of {real_ranks}, "
                f"peer real_pos {peer} (rank {real_ranks[peer]}) sends {expected}, "
                f"receiver expects {output_split_sizes[peer]}; in={input_split_sizes} "
                f"out={output_split_sizes}"
            )
            if expected == 0:
                continue
            source_cursor = int(tables[peer][:group_rank].sum())
            source = (
                send_flat
                if peer == group_rank
                else gathered[peer]
            )
            output_flat.narrow(0, out_cursor, expected).copy_(
                source.narrow(0, source_cursor, expected)
            )
            out_cursor += expected
        return None

    nonuniform_parallel.dist.all_to_all_single = fake_all_to_all_single


def _init_gloo(rank, world_size, port):
    # Spawned oracle workers form their own world, independent of torchrun.
    os.environ["TORCHELASTIC_USE_AGENT_STORE"] = "False"
    os.environ.update(
        MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world_size)
    )
    dist.init_process_group("gloo", rank=rank, world_size=world_size)


class _FakeBucket:
    def __init__(self, params):
        self.params_list = params
        self.offset = 0
        self.param_to_index = {}
        offset = 0
        for param in params:
            end = offset + param.data.nelement()
            self.param_to_index[param] = (offset, end, 0)
            offset = end


class _FakeBucketGroup:
    def __init__(self, params):
        self.buckets = [_FakeBucket(params)]
        self.presync_hook = None
        self.postsync_hook = None
        self.grad_reduce_handle = None

    def start_grad_sync(self, force_all_reduce=False):
        self.grad_reduce_handle = self.presync_hook(
            self, async_op=True, force_all_reduce=force_all_reduce
        )

    def finish_grad_sync(self, force_all_reduce=False):
        if self.grad_reduce_handle is None:
            self.start_grad_sync(force_all_reduce=force_all_reduce)
        if self.grad_reduce_handle is not None:
            self.grad_reduce_handle.wait()
            self.grad_reduce_handle = None


class _FakeModel:
    def __init__(self, parameters):
        self._parameters = parameters
        self.bucket_groups = [_FakeBucketGroup(list(parameters.values()))]
        self.expert_parallel_bucket_groups = []
        self.config = SimpleNamespace(
            timers=None,
            calculate_per_token_loss=False,
            moe_router_enable_expert_bias=False,
            moe_router_load_balancing_type="none",
        )

    def named_parameters(self):
        return iter(self._parameters.items())

    def modules(self):
        return iter(())

    def register_grad_sync_hooks(self, presync_hook=None, postsync_hook=None):
        for bucket_group in self.bucket_groups + self.expert_parallel_bucket_groups:
            bucket_group.presync_hook = presync_hook
            bucket_group.postsync_hook = postsync_hook

    def finish_grad_sync(self, force_all_reduce=False):
        for bucket_group in self.bucket_groups + self.expert_parallel_bucket_groups:
            bucket_group.finish_grad_sync(force_all_reduce=force_all_reduce)

    def scale_gradients(self, scaling_factor):
        for param in self._parameters.values():
            if param.grad is not None:
                param.grad.mul_(scaling_factor)
            main_grad = getattr(param, "main_grad", None)
            if main_grad is not None:
                main_grad.mul_(scaling_factor)

    def zero_grad_buffer(self):
        for param in self._parameters.values():
            if param.grad is not None:
                param.grad.zero_()
            main_grad = getattr(param, "main_grad", None)
            if main_grad is not None:
                main_grad.zero_()


def _sync_model(runtime, model):
    runtime._build_static_interval_shard_plan([model])
    model.register_grad_sync_hooks(
        runtime._nonuniform_parallel_presync_bucket_group,
        runtime._nonuniform_parallel_postsync_bucket_group,
    )
    model.finish_grad_sync()
    runtime.complete_grad_sync_epoch()


def _split(full, tp_size, tp_rank, dim, stride=1):
    from megatron.core.nonuniform_parallel import split_partitioned_tensor

    return (
        split_partitioned_tensor(
            full, local_tp_size=tp_size, tp_rank=tp_rank, partition_dim=dim, partition_stride=stride
        )
        .contiguous()
        .clone()
    )


_PARAM_SPECS = {
    # name: (full_shape, partition_dim, stride)
    "decoder.layers.0.mlp.linear_fc1.weight": ((24, 4), 0, 1),  # DIRECT
    "decoder.layers.0.mlp.linear_fc2.weight": ((4, 24), 1, 1),  # STAGED (dim>0)
    "decoder.layers.0.self_attention.query_key_value.weight": ((36, 6), 0, 3),  # STAGED (stride)
    "decoder.layers.0.input_layernorm.weight": ((4,), None, 1),  # REPLICATED
}


def _worker_gradient_sync_oracle(
    rank, world_size, port, ranks_per_replica, chunk_cap_bytes, steps, result_queue
):
    _init_gloo(rank, world_size, port)
    try:
        _patch_a2a_for_gloo()

        layout = NonuniformParallelLayout.from_dict(_layout_dict(ranks_per_replica))
        topology = layout.build_topology(untied_embeddings=True)
        args = SimpleNamespace(
            nonuniform_parallel_topology=topology,
            nonuniform_parallel_rank=layout.stage_rank(rank),
            rank=rank,
            transformer_impl="local",
            sequence_parallel=False,
            context_parallel_size=1,
            num_experts=None,
            # exercise the CLI knob path: MiB unit for big values, exact bytes
            # for the tiny caps the ring-reuse tests use
            nonuniform_parallel_exchange_window_cap_mb=chunk_cap_bytes,
            nonuniform_parallel_exchange_ring_depth=3,
        )
        runtime = NonuniformParallelRuntime.from_args(args)

        replica_id = runtime.metadata.stage_rank.replica_id
        stage_rank = runtime.metadata.stage_rank
        tp_size = stage_rank.local_tp_size
        tp_rank = stage_rank.tp_rank
        num_replicas = len(ranks_per_replica)

        def replica_full(r, name):
            shape = _PARAM_SPECS[name][0]
            return (
                torch.arange(torch.Size(shape).numel(), dtype=torch.float32).view(shape)
                + 1000.0 * (r + 1)
            )

        parameters = {}
        for name, (full_shape, partition_dim, stride) in _PARAM_SPECS.items():
            full = replica_full(replica_id, name)
            if partition_dim is None:
                local = full.clone()
                param = torch.nn.Parameter(torch.empty_like(local))
                param.grad = local.clone()
            else:
                local = _split(full, tp_size, tp_rank, partition_dim, stride)
                param = torch.nn.Parameter(torch.empty_like(local))
                param.tensor_model_parallel = True
                param.partition_dim = partition_dim
                param.partition_stride = stride
                param.grad = local.clone()
            parameters[name] = param

        model = _FakeModel(parameters)
        runtime._build_static_interval_shard_plan([model])
        model.register_grad_sync_hooks(
            runtime._nonuniform_parallel_presync_bucket_group,
            runtime._nonuniform_parallel_postsync_bucket_group,
        )

        modes = {}
        for window in runtime._grad_exchange_windows:
            for chunk in window.chunks:
                modes[chunk.mode] = modes.get(chunk.mode, 0) + 1

        for step in range(steps):
            model.zero_grad_buffer()
            # two microbatches accumulate before the sync (grad accumulation)
            for name, (full_shape, partition_dim, stride) in _PARAM_SPECS.items():
                param = parameters[name]
                full = replica_full(replica_id, name)
                if partition_dim is None:
                    param.grad += full
                    param.grad += full * (step + 2)
                else:
                    param.grad += _split(full, tp_size, tp_rank, partition_dim, stride)
                    param.grad += _split(
                        full * (step + 2), tp_size, tp_rank, partition_dim, stride
                    )
            model.finish_grad_sync()
            runtime.complete_grad_sync_epoch()

            for name, (full_shape, partition_dim, stride) in _PARAM_SPECS.items():
                param = parameters[name]
                full_sum = torch.zeros(full_shape, dtype=torch.float32)
                for r in range(num_replicas):
                    full_sum += replica_full(r, name) * (step + 3)
                if partition_dim is None:
                    torch.testing.assert_close(
                        param.grad, full_sum, msg=f"{name} step {step} replicated"
                    )
                else:
                    expected = _split(full_sum, tp_size, tp_rank, partition_dim, stride)
                    torch.testing.assert_close(
                        param.grad, expected, msg=f"{name} step {step} partitioned"
                    )

        result_queue.put((rank, {str(mode): count for mode, count in modes.items()}, None))
        dist.destroy_process_group()
    except Exception:
        import traceback

        result_queue.put((rank, None, traceback.format_exc()))
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def _run_gradient_sync_oracle(ranks_per_replica, *, chunk_cap_bytes, steps=3):
    world_size = sum(len(replica_ranks) for replica_ranks in ranks_per_replica)
    # Workers exercise the CPU/gloo data plane: keep them off the DCU devices
    # (ten spawned HIP contexts contend badly) and strip the DAS extension dir
    # from their import path — transformer_engine hard-initializes a device at
    # import time and dies under masked CUDA, which would kill the spawn
    # children before they can report. The CUDA/RCCL stream protocol is covered
    # by the protocol nails and the cluster gates.
    repo_root = str(_REPO_ROOT)
    saved_env = {
        key: os.environ.get(key)
        for key in ("CUDA_VISIBLE_DEVICES", "PYTHONPATH", "NU_ORACLE_STRIP_EXT")
    }
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    submodule_root = str(Path(repo_root, "Megatron-LM"))
    os.environ["PYTHONPATH"] = os.pathsep.join([submodule_root, repo_root])
    os.environ["NU_ORACLE_STRIP_EXT"] = "1"
    try:
        return _run_gradient_sync_oracle_inner(world_size, ranks_per_replica, chunk_cap_bytes, steps)
    finally:
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _run_gradient_sync_oracle_inner(world_size, ranks_per_replica, chunk_cap_bytes, steps):
    ctx = mp.get_context("spawn")
    result_queue = ctx.SimpleQueue()
    processes = [
        ctx.Process(
            target=_worker_gradient_sync_oracle,
            args=(rank, world_size, _FREE_PORT[0], ranks_per_replica, chunk_cap_bytes, steps, result_queue),
        )
        for rank in range(world_size)
    ]
    _FREE_PORT[0] += 1
    for process in processes:
        process.start()
    results = [result_queue.get() for _ in range(world_size)]
    for process in processes:
        process.join(timeout=180)
    failures = [tb for _, _, tb in results if tb is not None]
    assert not failures, "worker failure:\n" + "\n".join(failures)
    return {rank: modes for rank, modes, _ in results}


_FREE_PORT = [hash("nonuniform-grad-exchange") % 20000 + 20000]


class TestGradExchangeOracleEquivalence:
    def test_tp2_tp6_family_direct_and_staged_chunking(self):
        modes = _run_gradient_sync_oracle([[0, 1], [2, 3, 4, 5, 6, 7]], chunk_cap_bytes=64)
        # sync_degree = 2: dim-0 stride-1 params take DIRECT; dim-1 / stride-3
        # params take STAGED; replicated takes its own mode.
        all_modes = set().union(*[set(m) for m in modes.values()])
        assert "GradExchangeMode.DIRECT" in all_modes
        assert "GradExchangeMode.STAGED" in all_modes
        assert "GradExchangeMode.REPLICATED" in all_modes

    def test_tp6_tp4_nondivisible_family(self):
        _run_gradient_sync_oracle([[0, 1, 2, 3, 4, 5], [6, 7, 8, 9]], chunk_cap_bytes=96)

    def test_mixed_mode_replicas_in_one_family(self):
        """F1 regression nail: within one family (sync=2), the tp2 replica is
        NO_EXCHANGE, the ascending-order tp3 replica routes DIRECT, and the tp3
        replica whose stage lists ranks in descending order has a genuinely
        non-ascending TP peer order and routes STAGED — all three converge
        element-wise against the oracle."""
        modes = _run_gradient_sync_oracle(
            [[0, 1], [2, 3, 4], [7, 6, 5]],
            chunk_cap_bytes=1 << 30,
        )
        staged = set(modes[5]) | set(modes[6]) | set(modes[7])
        direct = set(modes[2]) | set(modes[3]) | set(modes[4])
        no_exchange = set(modes[0]) | set(modes[1])
        assert "GradExchangeMode.STAGED" in staged
        assert "GradExchangeMode.DIRECT" in direct
        assert "GradExchangeMode.NO_EXCHANGE" in no_exchange

    def test_ring_reuse_over_multiple_steps_with_small_cap(self):
        _run_gradient_sync_oracle([[0, 1], [2, 3, 4]], chunk_cap_bytes=32, steps=4)


class TestExchangeKnobs:
    def test_arguments_parse_and_validate_defaults(self, monkeypatch):
        import sys as _sys

        monkeypatch.setattr(_sys, "argv", ["t"])
        from megatron.training.arguments import parse_args, validate_args

        args = parse_args()
        assert args.nonuniform_parallel_exchange_window_cap_mb == 512
        assert args.nonuniform_parallel_exchange_ring_depth == 2
        args.nonuniform_parallel_exchange_window_cap_mb = 0
        with pytest.raises(AssertionError, match="window-cap-mb"):
            validate_args(args)

    def test_from_topology_threads_knobs(self):
        import megatron.core.nonuniform_parallel as nup

        layout = NonuniformParallelLayout.from_dict(_layout_dict([[0, 1]]))
        topology = layout.build_topology(untied_embeddings=True)
        runtime = NonuniformParallelRuntime.from_topology(
            topology,
            rank=0,
            exchange_window_cap_bytes=3,  # MiB unit
            exchange_ring_depth=5,
        )
        assert runtime._exchange_window_cap_bytes == 3 * 1024 * 1024
        assert runtime._exchange_ring_depth == 5
        # exact byte counts above 1 MiB pass through unchanged
        runtime = NonuniformParallelRuntime.from_topology(
            topology, rank=0, exchange_window_cap_bytes=5 * 1024 * 1024
        )
        assert runtime._exchange_window_cap_bytes == 5 * 1024 * 1024

    def test_recovery_rebuild_call_threads_knobs(self):
        """The from_topology call inside the recovery rebuild keeps the
        operator's exchange knobs (static contract on the training-loop source)."""
        source = Path(
            _REPO_ROOT, "hcu_megatron", "training", "training_nu.py"
        ).read_text(encoding="utf-8")
        assert "exchange_window_cap_bytes=getattr(\n            args, \"nonuniform_parallel_exchange_window_cap_mb\", None\n        )" in source
        assert 'exchange_ring_depth=getattr(args, "nonuniform_parallel_exchange_ring_depth", None)' in source
