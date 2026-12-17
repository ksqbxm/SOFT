"""Exercise two SOFT recovery cuts with real Megatron DDP on CPU."""
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from experiments.e2e_eval import chain_planner as cp
from hcu_megatron.features_manager.nonuniform import chain_table as chain

from megatron.core import nonuniform_parallel_recovery_landing as landing
from megatron.core import nonuniform_parallel_recovery_transfer as transfer
from megatron.core.distributed import param_and_grad_buffer
from megatron.core.distributed.distributed_data_parallel import (
    DistributedDataParallel,
    DistributedDataParallelConfig,
)
from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout, ParameterSemanticId
from scripts import t3_fast


def _pair(groups, overlap):
    module = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    model = DistributedDataParallel(
        SimpleNamespace(calculate_per_token_loss=False),
        DistributedDataParallelConfig(overlap_grad_reduce=overlap, grad_reduce_in_fp32=True),
        module, pg_collection=groups,
    )
    master = torch.nn.Parameter(module.weight.detach().float())
    optimizer = object.__new__(landing.Float16OptimizerWithFloat16Params)
    optimizer.float16_groups = [[module.weight]]
    optimizer.fp32_from_float16_groups = [[master]]
    optimizer.fp32_from_fp32_groups = [[]]
    optimizer.optimizer = torch.optim.Adam([master])
    return model, optimizer


def _direct_pair(groups, overlap, handle, runtime, monkeypatch):
    raw = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    initial = _storage_weakref(raw.weight)
    spec = landing.DDPBuildSpec(
        SimpleNamespace(calculate_per_token_loss=False),
        DistributedDataParallelConfig(overlap_grad_reduce=overlap, grad_reduce_in_fp32=True),
        pg_collection=groups,
    )
    with monkeypatch.context() as patch:
        patch.setattr(handle, "_wait_complete", False)
        with pytest.raises(RuntimeError, match="drained"):
            landing.wrap_recovered_model(handle, [raw], [spec], target_runtime=runtime)
    [model] = landing.wrap_recovered_model(handle, [raw], [spec], target_runtime=runtime)
    assert initial.expired()
    param = raw.weight
    assert param.data_ptr() == next(t.data_ptr() for k, t in handle.local_targets.items()
                                    if k.state_kind == transfer.RecoveryStateKind.MODEL)
    # Run Megatron's actual FP32 master construction. Only the base optimizer's
    # CUDA loss scale and the CUDA type dispatch need adapting for CPU.
    cls = landing.Float16OptimizerWithFloat16Params
    base = torch.optim.Adam([param])
    with monkeypatch.context() as patch:
        patch.setattr(cls.__base__, "__init__", lambda self, opt, *_: setattr(self, "optimizer", opt))
        patch.setattr(param, "type", lambda: "torch.cuda.BFloat16Tensor")
        patch.setattr(param, "detach", lambda: pytest.fail("master copied from BF16"))
        optimizer = cls(base, None, None, None)
    assert not hasattr(param, "_nu_recovered_master")
    assert param.main_param.data_ptr() == next(t.data_ptr() for k, t in handle.local_targets.items()
                                               if k.state_kind == transfer.RecoveryStateKind.MASTER)
    return model, optimizer


def _train(model, optimizer, count):
    calls = []
    overlap = model.ddp_config.overlap_grad_reduce

    def dispatch(group, *, async_op, force_all_reduce):
        assert async_op == overlap
        calls.append("dispatch")
        return SimpleNamespace(wait=lambda: calls.append("wait"))

    model.register_grad_sync_hooks(dispatch)
    weight = model.module.weight
    master = optimizer.fp32_from_float16_groups[0][0]
    for i in range(count):
        calls.clear()
        model.zero_grad_buffer()
        model(torch.ones(1, 2, dtype=torch.bfloat16)).sum().backward()
        group, = model.bucket_groups
        assert group.per_param_grad_ready_counts == ({weight: 1} if overlap else {})
        assert group.golden_per_param_grad_ready_counts == ({weight: 1} if overlap and i else {})
        assert calls == (["dispatch"] if overlap and i else [])
        model.finish_grad_sync()
        assert calls == ["dispatch", "wait"]
        torch.testing.assert_close(weight.main_grad, torch.ones_like(master))
        master.grad = weight.main_grad
        optimizer.optimizer.step()
        weight.data.copy_(master.detach())
    return calls


def _storage_weakref(tensor):
    from torch.multiprocessing.reductions import StorageWeakRef

    return StorageWeakRef(tensor.untyped_storage())


def test_detached_shards_outlive_owner_but_not_last_use(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    module = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    param = module.weight
    param.main_grad = torch.ones_like(param, dtype=torch.float32)
    master = torch.nn.Parameter(param.detach().float())
    master.grad = param.main_grad
    param.main_param = master
    module.input_tensor = torch.ones(3)
    module.embedding_activation_buffer = [torch.ones(3)]
    module.grad_output_buffer = [torch.ones(3)]
    old = object.__new__(landing.Float16OptimizerWithFloat16Params)
    old.float16_groups = [[param]]
    old.fp32_from_float16_groups = [[master]]
    old.fp32_from_fp32_groups = [[]]
    old.optimizer = torch.optim.Adam([master])
    old.optimizer.step()
    state = old.optimizer.state[master]
    owners = [param, master, state["exp_avg"], state["exp_avg_sq"]]
    expected = [t.detach().clone() for t in owners]
    sources = {i: t.detach() for i, t in enumerate(owners)}
    refs = [_storage_weakref(t) for t in owners]
    grad = _storage_weakref(param.main_grad)
    ready = []
    runtime = SimpleNamespace(release_grad_sync_plan=lambda: ready.append(True))

    def retire():
        landing._retire_transfer_source([module], old, runtime, [SimpleNamespace(param=param)], sources)

    last = sources.pop(3)
    with pytest.raises(RuntimeError, match="uncaptured"):
        retire()
    assert not ready and module.input_tensor is not None and master.grad is not None
    sources[3] = last
    del last
    retire()
    assert ready and grad.expired()
    assert all(t.numel() == 0 for t in owners)
    assert not old.optimizer.param_groups and not old.optimizer.state
    assert module.input_tensor is None and not module.embedding_activation_buffer and not module.grad_output_buffer
    for i, want in enumerate(expected):
        assert not refs[i].expired()
        torch.testing.assert_close(sources.pop(i), want)
        assert refs[i].expired()


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("bounded", [False, True])
def test_two_faults_rebuild_and_park_controller(tmp_path, monkeypatch, overlap, bounded):
    """Rank 11 owns a local copy of layer zero across both directed smoke repairs."""
    table = cp.replay("14b", 2, t3_fast._trace("smoke")[0], 600, 30.6, {}, smoke=True, global_uniform=True)
    assert table["events"][0]["strategy"] == "global_uniform_repair"
    assert [e["failed_ranks"] for e in table["events"]] == [[7], [10]]
    path = tmp_path / "table.json"
    path.write_text(json.dumps(table), encoding="utf-8")
    monkeypatch.setenv("SOFT_CHAIN_TABLE", str(path))
    monkeypatch.setenv("NU_RECOVERY_SYNC_WAVES", "0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(param_and_grad_buffer, "log_on_each_pipeline_stage", lambda *a, **kw: None)
    store = dist.FileStore(str(tmp_path / "store"), -1)
    monkeypatch.setattr(dist.distributed_c10d, "_get_default_store", lambda: store)
    for key in ("_control", "_parking", "_last_fault"):
        monkeypatch.setattr(chain, key, None)
    source = NonuniformParallelLayout.from_dict(table["initial_layout"])
    args = cp.model_args("14b", 600, smoke=True)
    args.overlap_grad_reduce = overlap
    args.rank, args.num_layers, args.global_batch_size = 11, 8, 256
    faults = [SimpleNamespace(kill_ranks=e["failed_ranks"]) for e in table["events"]]
    chain.install(args, source, faults, cp.parameter_schema(args), 64 * 2**30, 30.6 * 2**30)
    group = SimpleNamespace(rank=lambda: 0, size=lambda: 1)
    groups = SimpleNamespace(dp=group, dp_cp=group, pp=group, tp=group, ep=group, expt_dp=group)
    semantic = ParameterSemanticId("decoder", 0, "input_layernorm.weight")
    runtime = SimpleNamespace(pg_collection=groups, _semantic_id_for_param_name=lambda _: semantic)
    source_runtime = SimpleNamespace(**vars(runtime), release_grad_sync_plan=lambda: None)
    model, optimizer = _pair(groups, overlap)
    reference = torch.nn.Parameter(model.module.weight.detach().float())
    reference_optim = torch.optim.Adam([reference])
    with ThreadPoolExecutor(16) as pool:
        try:
            for epoch, (step, fault) in enumerate(zip((20, 26), faults), 1):
                calls = _train(model, optimizer, 20 if epoch == 1 else 6)
                calls.clear()
                with model.recovery_prefix(step):
                    model(torch.full((1, 2), 3., dtype=torch.bfloat16)).sum().backward()
                assert not calls and not model.bucket_groups[0].per_param_grad_ready_counts
                votes = dist.PrefixStore(f"fault-{epoch}", store)

                def decide(rank):
                    context = SimpleNamespace(rank=rank, _chain_targets=args._chain_targets)
                    return chain.lookup(source, fault.kill_ranks, context, votes)

                members = set(source.active_ranks) - set(fault.kill_ranks)
                decision = list(pool.map(decide, members))[0]
                assert 0 not in decision.target_layout.active_ranks
                if epoch == 1:
                    parked = pool.submit(chain.park_chain_controller)
                    chain._control.wait(["parked"], timedelta(seconds=5))
                assert not parked.done()
                expected = model.module.weight.detach().clone()
                original = model.module.weight.data_ptr()
                prior_master = optimizer.fp32_from_float16_groups[0][0]
                master_ptr = prior_master.data_ptr()
                moments = {name: t.data_ptr() for name, t in optimizer.optimizer.state[prior_master].items()
                           if name in ("exp_avg", "exp_avg_sq")}
                grad = _storage_weakref(model.module.weight.main_grad)
                rebuild = decision.target_layout.stage_rank(11).replica_id in landing.rebuild_target_replica_ids(
                    source, decision.target_layout
                )
                retire = bounded and rebuild
                if not rebuild:
                    with pytest.raises(ValueError, match="only a rebuilding rank"):
                        landing.prepare_recovery_transfer(
                            decision, model, optimizer, epoch=epoch, step=step, source_runtime=source_runtime,
                            target_runtime=runtime, rank=11, retire_source=True, bounded_waves=True,
                        )
                handle = landing.prepare_recovery_transfer(
                    decision, model, optimizer, epoch=epoch, step=step,
                    source_runtime=source_runtime, target_runtime=runtime, rank=11,
                    retire_source=retire, bounded_waves=retire,
                )
                if retire:
                    assert grad.expired() and not model.bucket_groups
                    assert not optimizer.optimizer.state
                transfer.launch_async_segments(handle, {transfer.SELF})
                handle.wait()
                if retire:
                    target, next_optimizer = _direct_pair(groups, overlap, handle, runtime, monkeypatch)
                    bucket, = target.bucket_groups
                    grad_buffer = target.module.weight.main_grad
                else:
                    target, next_optimizer = _pair(groups, overlap)
                [rebuilt], report = landing.land_recovered_model_optimizer(
                    handle, target, next_optimizer, target_runtime=runtime, prebound=retire
                )
                assert report.rebuilt_buckets == 1
                if retire:
                    assert rebuilt is target and rebuilt.bucket_groups[0] is bucket
                    assert rebuilt.module.weight.main_grad is grad_buffer
                    del bucket, grad_buffer
                else:
                    assert not target.bucket_groups
                torch.testing.assert_close(rebuilt.module.weight, expected)
                master = rebuilt.module.weight.main_param
                if retire:
                    assert not handle.local_source_tensors and rebuilt.module.weight.data_ptr() == original
                    assert master.data_ptr() == master_ptr
                    assert set(moments) == {"exp_avg", "exp_avg_sq"}
                    for name, ptr in moments.items():
                        assert next_optimizer.optimizer.state[master][name].data_ptr() == ptr
                assert next_optimizer.optimizer.state[master]["step"].item() == step
                if not retire:
                    landing.release_retired_state([model], [rebuilt], optimizer, next_optimizer)
                model, optimizer, source = rebuilt, next_optimizer, decision.target_layout
            _train(model, optimizer, 1)
            for _ in range(27):
                reference.grad = torch.ones_like(reference)
                reference_optim.step()
            master = model.module.weight.main_param
            torch.testing.assert_close(master, reference, rtol=0, atol=0)
            torch.testing.assert_close(
                optimizer.optimizer.state[master], reference_optim.state[reference], rtol=0, atol=0
            )
        finally:
            chain._release_controller()
        parked.result(timeout=5)
    proof = json.loads((tmp_path / "measurements/control_plane.json").read_text(encoding="utf-8"))
    assert proof["parked_after_fault"] == 1 and proof["completed_faults"] == 2 and proof["rank"] == 0
