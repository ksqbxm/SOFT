# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import os
import time
from types import SimpleNamespace

import megatron.core.nonuniform_parallel as nonuniform_parallel
import megatron.core.nonuniform_parallel_recovery_transfer as recovery_transfer
import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from megatron.core.nonuniform_parallel import (
    NonuniformParallelLayout, NonuniformParallelRuntime, ParameterSemanticId,
    gather_partitioned_tensor, set_active_nonuniform_parallel_runtime,
    split_partitioned_tensor)
from megatron.core.nonuniform_parallel_migration import (DONOR, INTRA_REPLICA,
                                                         SELF, ParameterSpec,
                                                         build_migration_plan,
                                                         build_ownership_index)
from megatron.core.nonuniform_parallel_recovery_transfer import (
    RecoveryContext, RecoveryStateKey, RecoveryStateKind,
    RecoveryTransferHandle, connect_recovery_peers, launch_async_segments)
from megatron.core.optimizer.optimizer import MixedPrecisionOptimizer

pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="nonuniform parallel distributed tests require CUDA"
    ),
    pytest.mark.skipif(
        int(os.environ.get("WORLD_SIZE", "1")) != 8,
        reason="nonuniform parallel distributed tests must be launched with torchrun --nproc-per-node 8",
    ),
]


def _initialize_distributed() -> None:
    # Initialize exactly like the production entry (initialize_nonuniform_
    # distributed): torchrun env rendezvous with a device-bound default PG.
    # dist.split_group — the recovery batch path — requires the binding.
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if not dist.is_initialized():
        dist.init_process_group(
            backend="nccl", device_id=torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
        )
    dist.barrier()


def _full_tensors_for_roundtrip() -> dict[str, tuple[torch.Tensor, int | None, int]]:
    return {
        "replicated": (torch.arange(30, dtype=torch.float32, device="cuda").view(6, 5), None, 1),
        "column": (torch.arange(120, dtype=torch.float32, device="cuda").view(24, 5), 0, 1),
        "row": (torch.arange(120, dtype=torch.float32, device="cuda").view(5, 24), 1, 1),
        "stride_qkv": (torch.arange(144, dtype=torch.float32, device="cuda").view(36, 4), 0, 3),
    }


def test_real_nccl_tp_full_local_roundtrip_for_supported_shard_kinds():
    _initialize_distributed()
    rank = dist.get_rank()

    for tp_size in (1, 2, 3, 4, 6):
        tp_group = dist.new_group(ranks=list(range(tp_size)), backend="nccl")
        if rank < tp_size:
            for kind, (
                full_tensor,
                partition_dim,
                partition_stride,
            ) in _full_tensors_for_roundtrip().items():
                if partition_dim is None:
                    local_tensor = full_tensor.clone()
                    gathered = [torch.empty_like(local_tensor) for _ in range(tp_size)]
                    dist.all_gather(gathered, local_tensor, group=tp_group)
                    for gathered_tensor in gathered:
                        torch.testing.assert_close(gathered_tensor, full_tensor, msg=kind)
                    continue

                local_tensor = split_partitioned_tensor(
                    full_tensor,
                    local_tp_size=tp_size,
                    tp_rank=rank,
                    partition_dim=partition_dim,
                    partition_stride=partition_stride,
                ).contiguous()
                gathered = [torch.empty_like(local_tensor) for _ in range(tp_size)]
                dist.all_gather(gathered, local_tensor, group=tp_group)
                roundtrip = gather_partitioned_tensor(
                    tuple(gathered), partition_dim=partition_dim, partition_stride=partition_stride
                )

                torch.testing.assert_close(roundtrip, full_tensor, msg=kind)
        dist.barrier()


def _two_replica_tp2_tp6_layout() -> NonuniformParallelLayout:
    return NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "num_microbatches": 4,
                    "stages": [{"layers": [0, 1], "tp_size": 2, "ranks": [0, 1]}],
                },
                {
                    "num_microbatches": 4,
                    "stages": [{"layers": [0, 1], "tp_size": 6, "ranks": [2, 3, 4, 5, 6, 7]}],
                },
            ],
        }
    )


def _runtime_for_rank() -> NonuniformParallelRuntime:
    rank = dist.get_rank()
    layout = _two_replica_tp2_tp6_layout()
    topology = layout.build_topology(untied_embeddings=True)
    args = SimpleNamespace(
        nonuniform_parallel_topology=topology,
        nonuniform_parallel_rank=layout.stage_rank(rank),
        rank=rank,
        transformer_impl="local",
        sequence_parallel=False,
        context_parallel_size=1,
        num_experts=None,
    )
    return NonuniformParallelRuntime.from_args(args)


def _two_replica_uniform_tp4_layout() -> NonuniformParallelLayout:
    return NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "num_microbatches": 4,
                    "stages": [{"layers": [0, 1], "tp_size": 4, "ranks": [0, 1, 2, 3]}],
                },
                {
                    "num_microbatches": 4,
                    "stages": [{"layers": [0, 1], "tp_size": 4, "ranks": [4, 5, 6, 7]}],
                },
            ],
        }
    )


def _rank_exit_recovery_target_layout() -> NonuniformParallelLayout:
    return NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": 0,
                    "num_microbatches": 4,
                    "stages": [{"layers": [0, 1], "tp_size": 3, "ranks": [1, 2, 3]}],
                },
                {
                    "replica_id": 1,
                    "num_microbatches": 4,
                    "stages": [{"layers": [0, 1], "tp_size": 4, "ranks": [4, 5, 6, 7]}],
                },
            ],
        }
    )


def _uniform_runtime_for_rank() -> NonuniformParallelRuntime:
    rank = dist.get_rank()
    layout = _two_replica_uniform_tp4_layout()
    topology = layout.build_topology(untied_embeddings=True)
    args = SimpleNamespace(
        nonuniform_parallel_topology=topology,
        nonuniform_parallel_rank=layout.stage_rank(rank),
        rank=rank,
        transformer_impl="local",
        sequence_parallel=False,
        context_parallel_size=1,
        num_experts=None,
    )
    return NonuniformParallelRuntime.from_args(args)


class _FakeBucket:
    def __init__(self, params: list[torch.nn.Parameter]):
        self.params_list = params
        self.offset = 0
        self.param_to_index = {}
        offset = 0
        for param in params:
            end = offset + param.data.nelement()
            self.param_to_index[param] = (offset, end, 0)
            offset = end


class _FakeBucketGroup:
    def __init__(self, params: list[torch.nn.Parameter]):
        self.buckets = [_FakeBucket(params)]
        self.presync_hook = None
        self.postsync_hook = None
        self.grad_reduce_handle = None

    def start_grad_sync(self, force_all_reduce=False):
        assert self.presync_hook is not None
        self.grad_reduce_handle = self.presync_hook(
            self, async_op=True, force_all_reduce=force_all_reduce
        )
        if self.postsync_hook is not None:
            self.postsync_hook(self, self.grad_reduce_handle)

    def finish_grad_sync(self, force_all_reduce=False):
        if self.grad_reduce_handle is None:
            self.start_grad_sync(force_all_reduce=force_all_reduce)
        if self.grad_reduce_handle is not None:
            self.grad_reduce_handle.wait()
            self.grad_reduce_handle = None


class _FakeModel:
    def __init__(self, parameters: dict[str, torch.nn.Parameter]):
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

    def scale_gradients(self, scaling_factor: float):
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


def _sync_model_with_nonuniform_parallel_bucket_hook(
    runtime: NonuniformParallelRuntime, model: _FakeModel
):
    runtime._build_static_interval_shard_plan([model])
    model.register_grad_sync_hooks(
        runtime._nonuniform_parallel_presync_bucket_group,
        runtime._nonuniform_parallel_postsync_bucket_group,
    )
    model.finish_grad_sync()
    runtime.complete_grad_sync_epoch()


def test_real_nccl_nonuniform_parallel_full_tensor_gradient_sync_tp2_tp6():
    _initialize_distributed()
    runtime = _runtime_for_rank()
    stage_rank = runtime.metadata.stage_rank

    full0 = torch.arange(48, dtype=torch.float32, device="cuda").view(12, 4)
    full1 = torch.arange(48, dtype=torch.float32, device="cuda").view(12, 4) + 1000
    replica_full = full0 if stage_rank.replica_id == 0 else full1
    local_partitioned_grad = split_partitioned_tensor(
        replica_full,
        local_tp_size=stage_rank.local_tp_size,
        tp_rank=stage_rank.tp_rank,
        partition_dim=0,
    ).contiguous()

    partitioned_param = torch.nn.Parameter(torch.empty_like(local_partitioned_grad))
    partitioned_param.tensor_model_parallel = True
    partitioned_param.partition_dim = 0
    partitioned_param.partition_stride = 1
    partitioned_param.grad = local_partitioned_grad.clone()

    leader_value = 1.0 if stage_rank.replica_id == 0 else 10.0
    local_replicated_grad = torch.full(
        (4,),
        leader_value if stage_rank.tp_rank == 0 else 1000.0 + stage_rank.global_rank,
        dtype=torch.float32,
        device="cuda",
    )
    replicated_param = torch.nn.Parameter(torch.empty_like(local_replicated_grad))
    replicated_param.grad = local_replicated_grad.clone()

    model = _FakeModel(
        {
            "decoder.layers.0.mlp.linear_fc1.weight": partitioned_param,
            "decoder.layers.0.input_layernorm.weight": replicated_param,
        }
    )

    _sync_model_with_nonuniform_parallel_bucket_hook(runtime, model)

    expected_full = full0 + full1
    expected_partitioned = split_partitioned_tensor(
        expected_full,
        local_tp_size=stage_rank.local_tp_size,
        tp_rank=stage_rank.tp_rank,
        partition_dim=0,
    )
    torch.testing.assert_close(partitioned_param.grad, expected_partitioned)
    torch.testing.assert_close(replicated_param.grad, torch.full((4,), 11.0, device="cuda"))


def test_real_nccl_nonuniform_parallel_canonical_init_is_repeatable_across_tp2_tp6():
    _initialize_distributed()
    runtime = _runtime_for_rank()
    stage_rank = runtime.metadata.stage_rank

    full_shape = (12, 4)
    local_shape = (full_shape[0] // stage_rank.local_tp_size, full_shape[1])
    param = torch.nn.Parameter(
        torch.full(local_shape, float(stage_rank.global_rank), dtype=torch.float32, device="cuda")
    )
    param.tensor_model_parallel = True
    param.partition_dim = 0
    param.partition_stride = 1

    def init_method(tensor: torch.Tensor) -> None:
        torch.nn.init.uniform_(tensor, a=-0.5, b=0.5)

    param._nonuniform_parallel_init_method = init_method
    model = _FakeModel({"decoder.layers.0.mlp.linear_fc1.weight": param})

    runtime.canonicalize_model_parameters_after_build([model], base_seed=1234)
    first_checksum = runtime._canonical_parameter_checksum(param)

    with torch.no_grad():
        param.fill_(float(stage_rank.global_rank + 100))
    runtime.canonicalize_model_parameters_after_build([model], base_seed=1234)
    second_checksum = runtime._canonical_parameter_checksum(param)

    torch.testing.assert_close(second_checksum, first_checksum)
    gathered = [torch.empty_like(second_checksum) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, second_checksum)
    assert len({int(checksum.item()) for checksum in gathered}) == 1


def test_real_nccl_nonuniform_parallel_found_inf_control_plane_unifies_skip_decision(monkeypatch):
    _initialize_distributed()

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
    optimizer.found_inf = torch.tensor(
        [1.0 if dist.get_rank() == 3 else 0.0], dtype=torch.float32, device="cuda"
    )
    optimizer._unscale_main_grads_and_check_for_nan = lambda: optimizer.found_inf.item() > 0

    set_active_nonuniform_parallel_runtime(_uniform_runtime_for_rank())
    try:
        assert MixedPrecisionOptimizer.prepare_grads(optimizer) is True
        assert optimizer.found_inf.item() == 1.0
        assert optimizer.grad_scaler.updated_with == [True]
    finally:
        set_active_nonuniform_parallel_runtime(None)


def _recovery_group(layout: NonuniformParallelLayout):
    group = dist.new_group(ranks=list(layout.active_ranks), backend="nccl")
    # Production gathers metadata on this group before subset-only P2P.
    if dist.get_rank() in layout.active_ranks:
        dist.all_reduce(torch.zeros(1, device="cuda"), group=group)
    return group


def _make_transfer_handle(context, schema, state_keys, source_tensors, *, rank, allocate_targets):
    device = torch.device("cuda", torch.cuda.current_device())
    old_index = build_ownership_index(context.old_layout, schema)
    new_index = build_ownership_index(context.new_layout, schema)
    targets = (
        recovery_transfer._allocate_local_targets(state_keys, rank, device, schema, new_index)
        if allocate_targets
        else {}
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    handle = RecoveryTransferHandle(
        context=context,
        param_schema=schema,
        state_keys=state_keys,
        local_source_tensors=source_tensors,
        optimizer_state_metadata={},
        rank=rank,
        device=device,
        old_ownership_index=old_index,
        new_ownership_index=new_index,
        local_targets=targets,
        report=recovery_transfer._planned_recovery_report(context, state_keys, schema),
        recovery_stream=stream,
    )
    # prepare_recovery_transfer opens every connection before any launch.
    connect_recovery_peers(handle)
    return handle


@pytest.mark.parametrize("partition_dim,partition_stride", [(0, 1), (1, 1), (0, 2), (1, 2)])
@pytest.mark.parametrize("sync_waves", ["0", "1"])
def test_real_nccl_nonuniform_parallel_recovery_p2p_places_target_shards(
    monkeypatch, partition_dim, partition_stride, sync_waves
):
    _initialize_distributed()
    monkeypatch.setenv("NU_RECOVERY_SYNC_WAVES", sync_waves)
    monkeypatch.setattr(recovery_transfer, "RECOVERY_WAVE_MAX_OPS", 1)
    rank = dist.get_rank()
    semantic = ParameterSemanticId("decoder", 0, "mlp.linear_fc1.weight")
    old = NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "num_microbatches": 4,
                    "stages": [{"layers": [0, 1], "tp_size": 2, "ranks": [0, 1]}],
                },
                {
                    "num_microbatches": 4,
                    "stages": [{"layers": [0, 1], "tp_size": 2, "ranks": [2, 3]}],
                },
            ],
        }
    )
    new = NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {"num_microbatches": 4, "stages": [{"layers": [0, 1], "tp_size": 1, "ranks": [0]}]},
                {
                    "num_microbatches": 4,
                    "stages": [{"layers": [0, 1], "tp_size": 2, "ranks": [2, 3]}],
                },
            ],
        }
    )
    schema = {semantic: ParameterSpec(partition_dim, partition_stride, (16, 4))}
    plan = build_migration_plan(old, new, schema, failed_ranks={1})
    recovery_group = _recovery_group(new)
    context = RecoveryContext(
        old_layout=old,
        new_layout=new,
        plan=plan,
        failed_ranks=frozenset({1}),
        epoch=0,
        step=0,
        recovery_group=recovery_group,
    )
    full_tensor = torch.arange(64, dtype=torch.float32, device="cuda").view(16, 4)
    state_keys = tuple(
        RecoveryStateKey(semantic, kind, torch.float32) for kind in RecoveryStateKind
    )
    source_tensors = {}
    if rank in old.active_ranks:
        old_stage_rank = old.stage_rank(rank)
        for idx, key in enumerate(state_keys):
            source_tensors[key] = split_partitioned_tensor(
                full_tensor + idx * 1000,
                local_tp_size=old_stage_rank.local_tp_size,
                tp_rank=old_stage_rank.tp_rank,
                partition_dim=partition_dim,
                partition_stride=partition_stride,
            ).contiguous()
    recover_local_state = rank in new.active_ranks and (
        rank not in old.active_ranks
        or old.stage_rank(rank).replica_id == old.stage_rank(1).replica_id
    )

    handle = _make_transfer_handle(
        context, schema, state_keys, source_tensors, rank=rank, allocate_targets=recover_local_state
    )
    wave_sync_kwargs = {}
    if sync_waves == "1" and rank in new.active_ranks:
        wave_sync_kwargs = {
            "wave_sync_store": dist.PrefixStore(
                f"recovery-wave-test/{partition_dim}/{partition_stride}",
                dist.distributed_c10d._get_default_store().clone(),
            ),
            "wave_sync_ranks": tuple(sorted(new.active_ranks)),
        }
    if rank in new.active_ranks:
        launch_async_segments(handle, {DONOR}, **wave_sync_kwargs)
    donor_requests = list(handle.requests)
    handle.wait()
    assert all(request.is_completed() for request in donor_requests)
    if recover_local_state:
        if wave_sync_kwargs:
            wave_sync_kwargs["wave_sync_ranks"] = (0,)
        launch_async_segments(handle, {SELF, INTRA_REPLICA}, **wave_sync_kwargs)
        handle.wait()
    recovered, report = handle.local_targets, handle.report

    if recover_local_state:
        new_stage_rank = new.stage_rank(rank)
        for idx, key in enumerate(state_keys):
            expected = split_partitioned_tensor(
                full_tensor + idx * 1000,
                local_tp_size=new_stage_rank.local_tp_size,
                tp_rank=new_stage_rank.tp_rank,
                partition_dim=partition_dim,
                partition_stride=partition_stride,
            )
            torch.testing.assert_close(recovered[key], expected)
    else:
        assert recovered == {}
    assert report.bytes_moved == len(state_keys) * 8 * 4 * full_tensor.element_size()
    assert report.chunks_moved == len(state_keys)
    assert report.rebuilt_params == 1
    assert report.rebuilt_optimizer_states == 3


def test_real_nccl_nonuniform_parallel_recovery_is_idempotent_from_same_source_tensors():
    _initialize_distributed()
    rank = dist.get_rank()
    semantic = ParameterSemanticId("decoder", 0, "mlp.linear_fc1.weight")
    old = NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "num_microbatches": 4,
                    "stages": [{"layers": [0, 1], "tp_size": 2, "ranks": [0, 1]}],
                },
                {
                    "num_microbatches": 4,
                    "stages": [{"layers": [0, 1], "tp_size": 2, "ranks": [2, 3]}],
                },
            ],
        }
    )
    new = NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {"num_microbatches": 4, "stages": [{"layers": [0, 1], "tp_size": 1, "ranks": [0]}]},
                {
                    "num_microbatches": 4,
                    "stages": [{"layers": [0, 1], "tp_size": 2, "ranks": [2, 3]}],
                },
            ],
        }
    )
    schema = {semantic: ParameterSpec(0, 1, (16, 4))}
    plan = build_migration_plan(old, new, schema, failed_ranks={1})
    recovery_group = _recovery_group(new)
    context = RecoveryContext(
        old_layout=old,
        new_layout=new,
        plan=plan,
        failed_ranks=frozenset({1}),
        epoch=0,
        step=0,
        recovery_group=recovery_group,
    )
    state_keys = tuple(
        RecoveryStateKey(semantic, kind, torch.float32) for kind in RecoveryStateKind
    )
    source_tensors = {}
    if rank in old.active_ranks:
        old_stage_rank = old.stage_rank(rank)
        full_tensor = torch.arange(64, dtype=torch.float32, device="cuda").view(16, 4)
        for idx, key in enumerate(state_keys):
            source_tensors[key] = split_partitioned_tensor(
                full_tensor + idx * 1000,
                local_tp_size=old_stage_rank.local_tp_size,
                tp_rank=old_stage_rank.tp_rank,
                partition_dim=0,
            ).contiguous()

    handles = [
        _make_transfer_handle(
            context,
            schema,
            state_keys,
            source_tensors,
            rank=rank,
            allocate_targets=rank in new.active_ranks,
        )
        for _ in range(2)
    ]
    for handle in handles:
        launch_async_segments(handle, {DONOR, SELF, INTRA_REPLICA})
        handle.wait()
        handle.wait()
    first_recovered, second_recovered = (handle.local_targets for handle in handles)
    first_report, second_report = (handle.report for handle in handles)

    assert second_report == first_report
    if rank in new.active_ranks:
        for key in state_keys:
            torch.testing.assert_close(second_recovered[key], first_recovered[key])
    else:
        assert first_recovered == {}
        assert second_recovered == {}


def _run_two_step_nonuniform_parallel_oracle(
    runtime: NonuniformParallelRuntime,
) -> tuple[torch.Tensor, ...]:
    stage_rank = runtime.metadata.stage_rank
    x = torch.arange(20, dtype=torch.float32, device="cuda").view(5, 4) / 100.0
    learning_rate = 0.25

    full_weight = torch.linspace(-0.2, 0.3, steps=12 * 4, device="cuda").view(12, 4)
    full_replicated = torch.linspace(0.1, 0.4, steps=4, device="cuda")
    oracle_weight = full_weight.clone()
    oracle_replicated = full_replicated.clone()
    max_weight_error = torch.zeros((), dtype=torch.float32, device="cuda")
    max_replicated_error = torch.zeros((), dtype=torch.float32, device="cuda")
    max_loss_error = torch.zeros((), dtype=torch.float32, device="cuda")

    partitioned_param = torch.nn.Parameter(
        split_partitioned_tensor(
            full_weight,
            local_tp_size=stage_rank.local_tp_size,
            tp_rank=stage_rank.tp_rank,
            partition_dim=0,
        ).contiguous()
    )
    partitioned_param.tensor_model_parallel = True
    partitioned_param.partition_dim = 0
    partitioned_param.partition_stride = 1

    replicated_param = torch.nn.Parameter(full_replicated.clone())
    model = _FakeModel(
        {
            "decoder.layers.0.mlp.linear_fc1.weight": partitioned_param,
            "decoder.layers.0.input_layernorm.weight": replicated_param,
        }
    )

    observed_losses = []
    for _ in range(2):
        for param in (partitioned_param, replicated_param):
            param.grad = None

        local_output = F.linear(x, partitioned_param)
        local_partition_loss = 0.5 * local_output.float().pow(2).sum()
        replicated_loss = 0.5 * replicated_param.float().pow(2).sum()
        loss = local_partition_loss + replicated_loss
        loss.backward()

        tp_reduced_partition_loss = local_partition_loss.detach().clone()
        if runtime.tp_group is not None and stage_rank.local_tp_size > 1:
            dist.all_reduce(tp_reduced_partition_loss, group=runtime.tp_group)
        full_replica_loss = tp_reduced_partition_loss + replicated_loss.detach()

        oracle_weight_for_step = oracle_weight.detach().clone().requires_grad_(True)
        oracle_replicated_for_step = oracle_replicated.detach().clone().requires_grad_(True)
        oracle_loss = (
            0.5 * F.linear(x, oracle_weight_for_step).float().pow(2).sum()
            + 0.5 * oracle_replicated_for_step.float().pow(2).sum()
        )
        oracle_loss.backward()
        max_loss_error = torch.maximum(
            max_loss_error, (full_replica_loss - oracle_loss.detach()).abs()
        )

        _sync_model_with_nonuniform_parallel_bucket_hook(runtime, model)

        with torch.no_grad():
            partitioned_param -= learning_rate * partitioned_param.grad
            replicated_param -= learning_rate * replicated_param.grad
            oracle_weight -= learning_rate * 2.0 * oracle_weight_for_step.grad
            oracle_replicated -= learning_rate * 2.0 * oracle_replicated_for_step.grad

        expected_partition = split_partitioned_tensor(
            oracle_weight,
            local_tp_size=stage_rank.local_tp_size,
            tp_rank=stage_rank.tp_rank,
            partition_dim=0,
        )
        max_weight_error = torch.maximum(
            max_weight_error, (partitioned_param - expected_partition).abs().max()
        )
        max_replicated_error = torch.maximum(
            max_replicated_error, (replicated_param - oracle_replicated).abs().max()
        )
        observed_losses.append(full_replica_loss.detach().clone())

    final_weight_checksum = runtime._canonical_parameter_checksum(partitioned_param)
    final_replicated_checksum = runtime._canonical_parameter_checksum(replicated_param)
    return (
        final_weight_checksum,
        final_replicated_checksum,
        max_weight_error,
        max_replicated_error,
        max_loss_error,
        *observed_losses,
    )


def test_real_nccl_nonuniform_parallel_two_step_training_matches_full_tensor_oracle_and_is_repeatable():
    _initialize_distributed()
    runtime = _runtime_for_rank()

    first_run = _run_two_step_nonuniform_parallel_oracle(runtime)
    second_run = _run_two_step_nonuniform_parallel_oracle(runtime)

    gathered_pairs = []
    for first, second in zip(first_run, second_run):
        gathered_first = [torch.empty_like(first) for _ in range(dist.get_world_size())]
        gathered_second = [torch.empty_like(second) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered_first, first)
        dist.all_gather(gathered_second, second)
        gathered_pairs.append((gathered_first, gathered_second))

    for result_idx, (gathered_first, gathered_second) in enumerate(gathered_pairs):
        for first, second in zip(gathered_first, gathered_second):
            assert torch.equal(first, second)
        if result_idx < 2:
            assert len({int(value.item()) for value in gathered_first}) == 1
        elif result_idx in (2, 3):
            assert max(float(value.item()) for value in gathered_first) <= 5e-5
        elif result_idx == 4:
            assert max(float(value.item()) for value in gathered_first) <= 5e-5
        else:
            for value in gathered_first:
                torch.testing.assert_close(value, gathered_first[0], rtol=2e-4, atol=1e-6)


@pytest.mark.parametrize("per_token", [False, True])
def test_real_nccl_deferred_zero_contributor_matches_same_order_exact_oracle(per_token):
    _initialize_distributed()
    rank = dist.get_rank()
    layout = _rank_exit_recovery_target_layout()
    topology = layout.build_topology(untied_embeddings=True)
    nonuniform_parallel._create_ordered_groups(
        NonuniformParallelRuntime._process_group_specs(topology),
        namespace=nonuniform_parallel._RUNTIME_PROCESS_GROUP_NAMESPACE,
    )
    nonuniform_parallel._create_ordered_groups(
        topology.tp_groups,
        namespace=nonuniform_parallel._RESHARD_PRE_PROCESS_GROUP_NAMESPACE,
    )
    nonuniform_parallel._create_ordered_groups(
        topology.tp_groups,
        namespace=nonuniform_parallel._RESHARD_POST_PROCESS_GROUP_NAMESPACE,
    )
    recovery_group = dist.new_group(ranks=list(layout.active_ranks), backend="nccl")

    if rank == 0:
        dist.barrier()
        return

    runtime = NonuniformParallelRuntime.from_topology(
        topology, rank=rank, active_group=recovery_group
    )
    stage_rank = runtime.metadata.stage_rank
    full_initial = torch.linspace(-0.25, 0.5, steps=48, device="cuda").view(12, 4)
    full_healthy_grad = torch.arange(48, dtype=torch.float32, device="cuda").view(12, 4)
    denominator = 17 if per_token else layout.total_num_microbatches
    raw_full_grad = full_healthy_grad * denominator
    local_initial = split_partitioned_tensor(
        full_initial,
        local_tp_size=stage_rank.local_tp_size,
        tp_rank=stage_rank.tp_rank,
        partition_dim=0,
    ).contiguous()
    param = torch.nn.Parameter(local_initial.clone())
    param.tensor_model_parallel = True
    param.partition_dim = 0
    param.partition_stride = 1
    if stage_rank.replica_id == 0:
        param.grad = torch.zeros_like(param)
    else:
        param.grad = split_partitioned_tensor(
            raw_full_grad,
            local_tp_size=stage_rank.local_tp_size,
            tp_rank=stage_rank.tp_rank,
            partition_dim=0,
        ).contiguous()
    local_before_finalize = param.grad.clone()
    model = _FakeModel({"decoder.layers.0.mlp.linear_fc1.weight": param})
    model.config.calculate_per_token_loss = per_token
    runtime._build_static_interval_shard_plan([model])
    model.register_grad_sync_hooks(
        runtime._nonuniform_parallel_presync_bucket_group,
        runtime._nonuniform_parallel_postsync_bucket_group,
    )

    runtime.begin_deferred_grad_sync()
    model.bucket_groups[0].start_grad_sync()
    assert torch.equal(param.grad, local_before_finalize)
    num_tokens = (
        torch.tensor(
            denominator if stage_rank.replica_id == 1 else 0, dtype=torch.int, device="cuda"
        )
        if per_token
        else None
    )
    runtime.finalize_model_grads([model], num_tokens=num_tokens)
    runtime.end_deferred_grad_sync()

    expected_grad = split_partitioned_tensor(
        full_healthy_grad,
        local_tp_size=stage_rank.local_tp_size,
        tp_rank=stage_rank.tp_rank,
        partition_dim=0,
    )
    assert torch.equal(param.grad, expected_grad)
    learning_rate = 0.25
    with torch.no_grad():
        param -= learning_rate * param.grad
    expected_updated = split_partitioned_tensor(
        full_initial - learning_rate * full_healthy_grad,
        local_tp_size=stage_rank.local_tp_size,
        tp_rank=stage_rank.tp_rank,
        partition_dim=0,
    )
    assert torch.equal(param, expected_updated)

    next_full_grad = full_healthy_grad + 100 * stage_rank.replica_id
    param.grad = split_partitioned_tensor(
        next_full_grad,
        local_tp_size=stage_rank.local_tp_size,
        tp_rank=stage_rank.tp_rank,
        partition_dim=0,
    ).contiguous()
    model.bucket_groups[0].start_grad_sync()
    assert runtime._dispatched_sync_plan_count == len(runtime._ordered_sync_plans)
    next_num_tokens = torch.ones((), dtype=torch.int, device="cuda") if per_token else None
    runtime.finalize_model_grads([model], num_tokens=next_num_tokens)
    dist.barrier()


def test_real_nccl_exchange_pool_memory_and_timing_smoke(capsys):
    """Record-only smoke: pooled exchange memory and per-step sync wall time.

    Replaces the retired per-plan FusedShardExchangeBuffers (llama8B measured
    +10.5 GB persistent) with the window/ring pool; this prints the numbers a
    gate can archive instead of asserting a threshold.
    """
    _initialize_distributed()
    runtime = _runtime_for_rank()
    stage_rank = runtime.metadata.stage_rank

    # ~1.2 GB of fp32 exchange per replica (three big dim-0 params + one row)
    specs = {
        "decoder.layers.0.mlp.linear_fc1.weight": ((24576, 128), 0, 1),
        "decoder.layers.0.self_attention.query_key_value.weight": ((24576, 128), 0, 1),
        "decoder.layers.0.self_attention.dense.weight": ((24576, 128), 0, 1),
        "decoder.layers.0.mlp.linear_fc2.weight": ((128, 24576), 1, 1),
    }
    parameters = {}
    for name, (shape, pdim, stride) in specs.items():
        local = split_partitioned_tensor(
            torch.ones(shape, dtype=torch.float32, device="cuda"),
            local_tp_size=stage_rank.local_tp_size,
            tp_rank=stage_rank.tp_rank,
            partition_dim=pdim,
            partition_stride=stride,
        ).contiguous()
        param = torch.nn.Parameter(torch.empty_like(local))
        param.tensor_model_parallel = True
        param.partition_dim = pdim
        param.partition_stride = stride
        param.grad = local
        parameters[name] = param

    model = _FakeModel(parameters)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_allocated = torch.cuda.memory_allocated()

    _sync_model_with_nonuniform_parallel_bucket_hook(runtime, model)

    pool = runtime._grad_exchange_slot_pool
    pool_bytes = sum(
        buf.numel() * buf.element_size()
        for bufs in pool._buffers.values()
        for buf in bufs
        if buf is not None
    )
    assert pool_bytes <= 3 * runtime._exchange_window_cap_bytes * 4 / 3, pool_bytes

    torch.cuda.synchronize()
    start = time.time()
    steps = 5
    for _ in range(steps):
        model.zero_grad_buffer()
        for name, (shape, pdim, stride) in specs.items():
            parameters[name].grad += split_partitioned_tensor(
                torch.ones(shape, dtype=torch.float32, device="cuda"),
                local_tp_size=stage_rank.local_tp_size,
                tp_rank=stage_rank.tp_rank,
                partition_dim=pdim,
                partition_stride=stride,
            ).contiguous()
        model.finish_grad_sync()
        runtime.complete_grad_sync_epoch()
    torch.cuda.synchronize()
    per_step_ms = (time.time() - start) / steps * 1e3

    print(
        f"[exchange-smoke] rank={dist.get_rank()} windows={len(runtime._grad_exchange_windows)} "
        f"pool_bytes={pool_bytes / 1e6:.1f}MB depth={pool.depth} "
        f"peak_delta={(torch.cuda.max_memory_allocated() - base_allocated) / 1e6:.1f}MB "
        f"per_step_ms={per_step_ms:.1f}",
        flush=True,
    )


def test_real_rccl_reconfigure_force_recreate_batches_through_split_group():
    """B1 acceptance: a real reconfigure(force_recreate=True) on 8 ranks.

    The full rebuild drives ``dist.split_group`` batch rounds for every
    namespace (runtime specs including the per-rank singleton partition,
    reshard-pre, reshard-post, active). After the rebuild, collectives on
    representative groups from every namespace must return correct results:
    this is the recovery-path PG rebuild the destroy-and-restart flow uses.
    """
    _initialize_distributed()
    rank = dist.get_rank()

    def _layout():
        return NonuniformParallelLayout.from_dict(
            {
                "version": 2,
                "replicas": [
                    {
                        "replica_id": 0,
                        "num_microbatches": 4,
                        "stages": [
                            {"layers": [0, 2], "tp_size": 2, "ranks": [0, 1]},
                            {"layers": [2, 4], "tp_size": 2, "ranks": [2, 3]},
                        ],
                    },
                    {
                        "replica_id": 1,
                        "num_microbatches": 4,
                        "stages": [
                            {"layers": [0, 2], "tp_size": 2, "ranks": [4, 5]},
                            {"layers": [2, 4], "tp_size": 2, "ranks": [6, 7]},
                        ],
                    },
                ],
            }
        )

    topology = _layout().build_topology(untied_embeddings=True)
    from megatron.core.nonuniform_parallel import (
        _NONUNIFORM_PARALLEL_PROCESS_GROUP_CACHE,
        _destroy_cached_process_groups,
        reconfigure_nonuniform_parallel_process_groups)

    # Two full rebuilds: between rounds, destroy the cached subgroups exactly
    # like reinitialize_nonuniform_distributed_world does before a
    # force-recreate, so the second round is a true batched rebuild over every
    # spec rather than a cache-hit no-op (the default world stays up here; its
    # destroy-and-rebuild is covered by the recovery unit tests).
    started = time.perf_counter()
    reconfigure_nonuniform_parallel_process_groups(topology, topology, force_recreate=True)
    _destroy_cached_process_groups(
        tuple(_NONUNIFORM_PARALLEL_PROCESS_GROUP_CACHE), ignore_errors=True
    )
    reconfigure_nonuniform_parallel_process_groups(topology, topology, force_recreate=True)
    elapsed_s = time.perf_counter() - started

    runtime = NonuniformParallelRuntime.from_topology(topology, rank=rank)
    set_active_nonuniform_parallel_runtime(runtime)

    def _allreduce_sum(group, ranks):
        payload = torch.tensor([rank + 1], dtype=torch.float64, device="cuda")
        dist.all_reduce(payload, group=group)
        assert payload.item() == float(sum(r + 1 for r in ranks))

    # One representative group per namespace: this rank's TP group (runtime +
    # both reshard namespaces share its membership) and the singleton.
    _allreduce_sum(runtime.tp_group, runtime.metadata.tp_group)
    _allreduce_sum(runtime.process_groups.singleton, (rank,))
    _allreduce_sum(runtime.process_groups.active, tuple(range(8)))

    if rank == 0:
        print(
            f"[split-batch-e2e] two full force-recreate rebuilds + collectives "
            f"OK in {elapsed_s:.1f}s (B1: specs shrank, singleton round batched)",
            flush=True,
        )
    set_active_nonuniform_parallel_runtime(None)


def test_real_rccl_sequence_parallel_grads_include_all_replicas():
    _initialize_distributed()
    runtime = _runtime_for_rank()  # TP2 + TP6 replicas.
    params = {}
    for index, path in enumerate(("input_layernorm.weight", "input_layernorm.bias")):
        param = torch.nn.Parameter(torch.zeros(12, device="cuda"))
        param.sequence_parallel = True
        param.main_grad = torch.full_like(param, float((dist.get_rank() + 1) * (index + 1)))
        params["decoder.layers.0." + path] = param
    model = _FakeModel(params)
    _sync_model_with_nonuniform_parallel_bucket_hook(runtime, model)
    for index, param in enumerate(params.values()):
        torch.testing.assert_close(param.main_grad, torch.full_like(param, 36.0 * (index + 1)))
    dist.barrier()
