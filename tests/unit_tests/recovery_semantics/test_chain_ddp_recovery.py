"""Exercise two SOFT recovery cuts with real Megatron DDP on CPU."""
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from megatron.core import nonuniform_parallel_recovery_landing as landing
from megatron.core import nonuniform_parallel_recovery_transfer as transfer
from megatron.core.distributed import param_and_grad_buffer
from megatron.core.distributed.distributed_data_parallel import (
    DistributedDataParallel, DistributedDataParallelConfig)
from megatron.core.nonuniform_parallel_layout import (NonuniformParallelLayout,
                                                      ParameterSemanticId)

from experiments.e2e_eval import chain_planner as cp
from hcu_megatron.features_manager.nonuniform import chain_table as chain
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


@pytest.mark.parametrize("overlap", [False, True])
def test_two_faults_rebuild_and_park_controller(tmp_path, monkeypatch, overlap):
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
    args = cp.model_args("14b", 600)
    args.overlap_grad_reduce = overlap
    args.rank, args.num_layers, args.global_batch_size = 11, 8, 256
    faults = [SimpleNamespace(kill_ranks=e["failed_ranks"]) for e in table["events"]]
    chain.install(args, source, faults, cp.parameter_schema(args), 64 * 2**30, 30.6 * 2**30)
    group = SimpleNamespace(rank=lambda: 0, size=lambda: 1)
    groups = SimpleNamespace(dp=group, dp_cp=group, pp=group, tp=group, ep=group, expt_dp=group)
    semantic = ParameterSemanticId("decoder", 0, "input_layernorm.weight")
    runtime = SimpleNamespace(pg_collection=groups, _semantic_id_for_param_name=lambda _: semantic)
    model, optimizer = _pair(groups, overlap)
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
                handle = landing.prepare_recovery_transfer(
                    decision, model, optimizer, epoch=epoch, step=step,
                    source_runtime=runtime, target_runtime=runtime, rank=11,
                )
                transfer.launch_async_segments(handle, {transfer.SELF})
                handle.wait()
                target, next_optimizer = _pair(groups, overlap)
                [rebuilt], report = landing.land_recovered_model_optimizer(
                    handle, target, next_optimizer, target_runtime=runtime
                )
                assert report.rebuilt_buckets == 1 and not target.bucket_groups
                torch.testing.assert_close(rebuilt.module.weight, model.module.weight)
                master = rebuilt.module.weight.main_param
                assert next_optimizer.optimizer.state[master]["step"].item() == step
                landing.release_retired_state([model], [rebuilt], optimizer, next_optimizer)
                model, optimizer, source = rebuilt, next_optimizer, decision.target_layout
            _train(model, optimizer, 1)
        finally:
            chain._release_controller()
        parked.result(timeout=5)
    proof = json.loads((tmp_path / "measurements/control_plane.json").read_text(encoding="utf-8"))
    assert proof["parked_after_fault"] == 1 and proof["completed_faults"] == 2 and proof["rank"] == 0
