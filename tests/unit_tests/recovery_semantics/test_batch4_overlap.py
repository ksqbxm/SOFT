"""CPU checks for the no-fault A/B switch and schedule-visible P2P timings."""

from argparse import ArgumentParser
from types import SimpleNamespace

import pytest
import torch
from megatron.core.distributed import param_and_grad_buffer as mcore
from megatron.core.distributed.distributed_data_parallel import \
    DistributedDataParallel as DDP
from megatron.core.nonuniform_parallel import NonuniformParallelRuntime
from megatron.core.nonuniform_parallel_p2p import \
    NonuniformPipelineCommunicator
from megatron.core.timers import Timers

from hcu_megatron.core.distributed import param_and_grad_buffer as hcu
from hcu_megatron.features_manager.nonuniform.nonuniform_feature import \
    NonuniformParallelFeature


@pytest.mark.parametrize("choice, enabled", [(None, True), ("on", True), ("off", False)])
def test_grad_overlap_keeps_p2p_overlap(monkeypatch, choice, enabled):
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    feature = NonuniformParallelFeature()
    parser = ArgumentParser()
    feature.register_args(parser)
    args = parser.parse_args([] if choice is None else ["--nonuniform-overlap-grad-reduce", choice])
    vars(args).update(
        rank=0, world_size=2, tensor_model_parallel_size=1, pipeline_model_parallel_size=2,
        micro_batch_size=1, global_batch_size=4, num_layers=4, use_tp_pp_dp_mapping=False,
        decoder_first_pipeline_num_layers=None, decoder_last_pipeline_num_layers=None,
        context_parallel_size=1, untie_embeddings_and_output_weights=True, rampup_batch_size=None,
        step_batch_size_schedule=None, decrease_batch_size_if_needed=False, transformer_impl="local",
        schedule_method="vanilla", enable_vocab_parallel=False, pipe_sp_splits=1, use_bridge=False,
        enable_hyper_connections=False, tp_comm_overlap=False, num_experts=None,
        use_distributed_optimizer=False, use_torch_fsdp2=False, use_megatron_fsdp=False,
        overlap_param_gather=False, overlap_param_gather_with_optimizer_step=False,
        delay_wgrad_compute=False, dataloader_type="single", load=None, save=None,
        pretrained_checkpoint=None, pipeline_model_parallel_layout=None,
        account_for_embedding_in_pipeline_split=False, account_for_loss_in_pipeline_split=False,
        num_layers_per_virtual_pipeline_stage=None, num_virtual_stages_per_pipeline_rank=None,
        cuda_graph_impl="none", optimizer_cuda_graph=False,
    )
    if not enabled:
        args.nonuniform_parallel_prototype_elastic_config = "elastic.yaml"
    feature._validate_nonuniform_parallel_args(args)
    assert args.overlap_grad_reduce is enabled
    assert args.overlap_p2p_comm is True


def _source_ddp(overlap):
    param = torch.nn.Parameter(torch.ones(2))
    param.main_grad = torch.zeros_like(param)
    group = mcore._ParamAndGradBucketGroup.__new__(mcore._ParamAndGradBucketGroup)
    group.ddp_config = SimpleNamespace(overlap_grad_reduce=overlap, grad_reduce_in_fp32=True)
    group.params = {param}
    group.is_first_batch = True
    group.grad_reduce_handle = group.param_gather_handle = None
    group.per_param_grad_ready_counts = group.golden_per_param_grad_ready_counts = {}
    model = DDP.__new__(DDP)
    torch.nn.Module.__init__(model)
    model.config, model.ddp_config = SimpleNamespace(), group.ddp_config
    model.bucket_groups, model.expert_parallel_bucket_groups = [group], []
    model.buffers, model.expert_parallel_buffers = [], []
    model.params_with_grad, model.param_to_bucket_group = [param], {param: group}
    model._param_to_name = {param: 'weight'}
    model.zero_grad_buffer()
    return model, group, param


@pytest.mark.parametrize("overlap", [False, True])
def test_recovery_requires_a_completed_step_and_a_drained_prefix(overlap):
    model, group, param = _source_ddp(overlap)
    with pytest.raises(RuntimeError, match="completed DDP step"):
        with model.recovery_prefix(20):
            pytest.fail("entered without a completed step")
    group.finish_grad_sync = lambda **kw: setattr(group, "grad_reduce_finished", overlap)
    if overlap:
        group.per_param_grad_ready_counts = {param: 1}
    model.finish_grad_sync()
    assert model.has_valid_grad_ready_count_baseline()
    with model.recovery_prefix(20):
        assert not group.is_last_microbatch and not model.has_valid_grad_ready_count_baseline(step=20)
    assert group.is_last_microbatch and model._sync_finishes == 0
    assert model.has_valid_grad_ready_count_baseline(step=20)
    assert not model.has_valid_grad_ready_count_baseline(step=21)
    with pytest.raises(RuntimeError, match="immediately before"):
        model.start_zero_grad_sync()
    group.grad_reduce_handle = object()
    assert not model.has_valid_grad_ready_count_baseline(step=20)
    group.grad_reduce_handle = None
    model.zero_grad_buffer()
    assert not model.has_valid_grad_ready_count_baseline(step=20)


@pytest.mark.parametrize("overlap", [False, True])
def test_recovery_rejects_invalid_buckets_and_aborted_prefix(overlap):
    model, group, param = _source_ddp(overlap)
    group.finish_grad_sync = lambda **kw: setattr(group, "grad_reduce_finished", overlap)
    group.per_param_grad_ready_counts = {param: 2}
    model.finish_grad_sync()
    assert not model.has_valid_grad_ready_count_baseline()
    group.per_param_grad_ready_counts = {param: 1} if overlap else {}
    assert model.has_valid_grad_ready_count_baseline()
    grad = param.main_grad
    for invalid in (None, torch.zeros(1), grad.long(), grad.bfloat16()):
        param.main_grad = invalid
        assert not model.has_valid_grad_ready_count_baseline()
    param.main_grad = grad
    group.param_gather_handle = object()
    assert not model.has_valid_grad_ready_count_baseline()
    group.param_gather_handle = None
    with pytest.raises(RuntimeError, match="prefix exception"):
        with model.recovery_prefix(20):
            raise RuntimeError("prefix exception")
    assert group.is_last_microbatch and not model.has_valid_grad_ready_count_baseline(step=20)


@pytest.mark.parametrize("overlap", [False, True])
def test_prefix_cannot_commit_or_carry_unfinished_communication(overlap):
    model, group, param = _source_ddp(overlap)
    group.finish_grad_sync = lambda **kw: setattr(group, "grad_reduce_finished", overlap)
    group.per_param_grad_ready_counts = {param: 1} if overlap else {}
    model.finish_grad_sync()
    with pytest.raises(RuntimeError, match="invalid gradients or bucket work"):
        with model.recovery_prefix(20):
            group.grad_reduce_handle = object()
    group.grad_reduce_handle = None
    assert not model.has_valid_grad_ready_count_baseline(step=20)


def test_prefix_rejects_unfinished_nonuniform_work():
    runtime = NonuniformParallelRuntime.__new__(NonuniformParallelRuntime)
    runtime._bucket_sync_started = runtime._defer_grad_sync_until_finalize = False
    runtime._bucket_sync_epoch = None
    runtime._pending_recovery_sequence_hash = False
    runtime._plan_dispatch, runtime._next_grad_exchange_window_idx = {}, 0
    runtime.assert_grad_sync_idle()
    for field in ("_plan_dispatch", "_next_grad_exchange_window_idx", "_bucket_sync_started",
                  "_bucket_sync_epoch", "_defer_grad_sync_until_finalize", "_pending_recovery_sequence_hash"):
        old = getattr(runtime, field)
        setattr(runtime, field, True)
        with pytest.raises(RuntimeError):
            runtime.assert_grad_sync_idle()
        setattr(runtime, field, old)


def test_sync_recovery_drains_zero_buckets_once_at_finalize():
    launches = []
    model, group, _ = _source_ddp(False)
    group.finish_grad_sync = lambda **kw: launches.append(kw)
    for _ in range(2):
        DDP.zero_grad_buffer(model)
        assert not DDP.has_valid_grad_ready_count_baseline(model)
        DDP.start_zero_grad_sync(model)
        assert not DDP.has_valid_grad_ready_count_baseline(model)
        with pytest.raises(RuntimeError, match="immediately before"):
            DDP.start_zero_grad_sync(model)
        DDP.finish_grad_sync(model)
        assert DDP.has_valid_grad_ready_count_baseline(model)
    assert launches == [{"force_all_reduce": False}] * 2
    DDP.finish_grad_sync(model)
    assert not DDP.has_valid_grad_ready_count_baseline(model)


@pytest.mark.parametrize("module", [mcore, hcu])
def test_grad_overlap_off_drains_async_hook_every_step(monkeypatch, module):
    monkeypatch.setattr(hcu, "get_args", SimpleNamespace)
    events = []

    def presync(bucket, *, async_op, force_all_reduce):
        assert not async_op
        events.append("launch")
        return SimpleNamespace(wait=lambda: events.append("wait"))

    cls = module._ParamAndGradBucketGroup
    group = cls.__new__(cls)
    group.ddp_config = SimpleNamespace(
        overlap_grad_reduce=False, check_for_nan_in_grad=False, check_for_large_grads=False,
        average_in_collective=False, num_distributed_optimizer_instances=1,
        use_distributed_optimizer=False,
    )
    group.is_first_batch = True
    group.per_param_grad_ready_counts = {}
    group.grad_reduce_handle = group.previous_grad_reduce_bucket_group = None
    group.buckets = []
    group.data_parallel_group = None
    group.presync_hook, group.postsync_hook = presync, None
    group._copy_back_extra_main_grads = lambda: events.append("copy")
    for _ in range(2):
        mcore._ParamAndGradBucketGroup.reset(group)
        group.finish_grad_sync()
    assert events == ["launch", "wait", "copy"] * 2
    assert group.grad_reduce_handle is None


@pytest.mark.parametrize("level", [1, 2])
def test_timing_does_not_block_pending_send(monkeypatch, level):
    events = []

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self):
            events.append("record")

        def synchronize(self):
            events.append("sync")

        def elapsed_time(self, end):
            assert events[-1] == "sync"
            return 2.5

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    config = SimpleNamespace(timers=Timers(level, "all"), overlap_p2p_comm=True)
    runtime = SimpleNamespace(pp_group=SimpleNamespace(size=lambda: 2))
    comm = NonuniformPipelineCommunicator(runtime, config)

    def exchange(**kw):
        assert not kw["wait_on_reqs"]
        if kw["recv_prev"]:
            return "input", None, {"recv_prev": SimpleNamespace(wait=lambda: events.append("recv"))}
        return None, None, {"send_next": SimpleNamespace(wait=lambda: events.append("send"))}

    monkeypatch.setattr(comm, "_communicate", exchange)
    comm.send_forward(["x", "y"], is_last_stage=False)
    assert comm.recv_forward((1, 2, 3), is_first_stage=False) == "input"
    assert [x for x in events if x != "record"] == ["recv"]
    comm.finish_sends()
    comm.finish_sends()
    assert [x for x in events if x != "record"] == ["recv", "send", "send"] + (
        ["sync"] if level == 2 else []
    )
    if level == 2:
        assert config.timers("forward-send").elapsed() == pytest.approx(0.005)
        assert config.timers("forward-recv").elapsed() == pytest.approx(0.0025)
    else:
        assert "record" not in events
