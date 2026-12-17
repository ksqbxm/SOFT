"""CPU recovery contracts, independent of the GPU-only hcu import bootstrap.

Execute production definitions without importing the GPU extension graph. Only
communication/model construction are replaced in the orchestration test; these
checks do not claim to exercise RCCL, GPT kernels, or distributed convergence.
"""

import ast
import copy
import dataclasses
import enum
import gc
import json
import math
import os
import runpy
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace as NS
from typing import NamedTuple
from unittest.mock import Mock, call

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[3]
CORE = ROOT / "Megatron-LM/megatron/core"
TRAINING = ROOT / "hcu_megatron/training/training_nu.py"


def load_source(path, injected=None, names=None):
    """Load unchanged definitions, omitting only imports of GPU-dependent packages."""
    tree = ast.parse(path.read_text())
    if names is not None:
        tree.body = [
            n
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names
        ]
    else:
        tree.body = [
            n
            for n in tree.body
            if not (
                isinstance(n, ast.ImportFrom)
                and n.module
                and n.module.startswith(("megatron", "hcu_megatron"))
            )
        ]
    tree.body = [
        n for n in tree.body if not (isinstance(n, ast.ImportFrom) and n.module == "__future__")
    ]
    tree.body.insert(
        0, ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    )
    ast.fix_missing_locations(tree)
    module = types.ModuleType(f"_recovery_cpu_{path.stem}_{len(sys.modules)}")
    sys.modules[module.__name__] = module
    if path.parent == CORE:
        module.__package__ = "_recovery_cpu_core"
    module.__dict__.update({k: v for k, v in (injected or {}).items() if not k.startswith("__")})
    exec(compile(tree, str(path), "exec"), module.__dict__)
    return module


@pytest.fixture
def modules(monkeypatch):
    enums = runpy.run_path(str(CORE / "transformer/enums.py"))
    # Resolve the real layout's lazy relative imports without bootstrapping GPU extensions.
    monkeypatch.setitem(sys.modules, "_recovery_cpu_core.transformer.enums", NS(**enums))
    layout = load_source(
        CORE / "nonuniform_parallel_layout.py",
        {
            "LayerType": enums["LayerType"],
        },
    )
    monkeypatch.setitem(sys.modules, "_recovery_cpu_core.nonuniform_parallel_layout", layout)
    policy = load_source(CORE / "nonuniform_parallel_recovery_policy.py", vars(layout))
    stub = load_source(CORE / "nonuniform_parallel_recovery_stub.py", vars(policy))
    pipeline = load_source(CORE / "transformer/pipeline_parallel_layer_layout.py", enums)
    states = load_source(
        CORE / "nonuniform_parallel.py",
        {
            "dataclass": dataclasses.dataclass,
            "Enum": enum.Enum,
        },
        {"MembershipEpoch", "RecoveryStepRole", "RecoveryStepState"},
    )
    samplers = load_source(
        ROOT / "Megatron-LM/megatron/training/datasets/data_samplers.py", vars(layout)
    )
    return NS(
        layout=layout, policy=policy, stub=stub, pipeline=pipeline, states=states, samplers=samplers
    )


def source_and_target(modules):
    def replica(replica_id, ranks, cuts, mb):
        start = 0
        stages = []
        for stage_ranks, end in zip(ranks, cuts):
            stages.append(dict(layers=[start, end], tp_size=len(stage_ranks), ranks=stage_ranks))
            start = end
        return dict(replica_id=replica_id, num_microbatches=mb, stages=stages)

    make = modules.layout.NonuniformParallelLayout.from_dict
    source = make(
        dict(
            version=2,
            replicas=[
                replica(0, [[0, 1], [2, 3]], [4, 8], 4),
                replica(1, [[4, 5], [6, 7]], [4, 8], 4),
            ],
        )
    )
    target = make(
        dict(
            version=2,
            replicas=[
                replica(0, [[1], [2], [3], [4]], [2, 4, 6, 8], 3),
                replica(1, [[5], [6]], [4, 8], 3),
                replica(2, [[7]], [8], 2),
            ],
        )
    )
    return source, target


def test_cache_tracks_layout_args_and_config_class():
    mod = runpy.run_path(str(ROOT / "hcu_megatron/training/argument_utils.py"))
    builder = Mock(
        side_effect=lambda args, config_class=None: NS(layout=args.nonuniform_parallel_layout)
    )
    cached = mod["core_transformer_config_from_args_wrapper"](builder)
    args = NS(nonuniform_parallel_layout=object())
    original = cached(args)
    assert cached(args) is original
    args.nonuniform_parallel_layout = object()
    recovered = cached(args)
    assert recovered is not original
    assert original.layout is not recovered.layout
    assert cached(args, config_class=dict) is not recovered
    assert cached(NS(nonuniform_parallel_layout=args.nonuniform_parallel_layout)) is not recovered
    assert builder.call_count == 4


@pytest.mark.parametrize("rank", range(1, 8))
@pytest.mark.parametrize("container", [False, True])
def test_builder_config_changes_pp_scope(modules, monkeypatch, rank, container):
    source, target = source_and_target(modules)
    pipeline = modules.pipeline.PipelineParallelLayerLayout

    @dataclasses.dataclass
    class Config:
        tensor_model_parallel_size: int
        pipeline_model_parallel_size: int
        pipeline_model_parallel_layout: object

    args = NS(nonuniform_parallel_layout=source, rank=rank)

    def build(args, config_class=None):
        local = args.nonuniform_parallel_layout.stage_rank(rank)
        return Config(
            local.local_tp_size,
            local.local_pp_size,
            pipeline(
                args.nonuniform_parallel_layout.pipeline_model_parallel_layout(local.replica_id),
                local.local_pp_size,
            ),
        )

    cached = runpy.run_path(str(ROOT / "hcu_megatron/training/argument_utils.py"))[
        "core_transformer_config_from_args_wrapper"
    ](build)
    donor = cached(args)
    old_layout = copy.deepcopy(donor.pipeline_model_parallel_layout.layout)
    arguments = types.ModuleType("megatron.training.arguments")
    arguments.core_transformer_config_from_args = cached
    monkeypatch.setitem(sys.modules, "megatron.training.arguments", arguments)
    helpers = load_source(
        TRAINING,
        {
            "PipelineParallelLayerLayout": pipeline,
            "get_args": lambda: args,
            "dataclasses": dataclasses,
        },
        {"_refresh_nonuniform_parallel_model_config_after_recovery"},
    )
    args.nonuniform_parallel_layout = target
    cfg = NS(model=NS(transformer=donor)) if container else NS(model=None)
    runtime = NS(metadata=NS(stage_rank=target.stage_rank(rank)), topology=NS(layout=target))
    helpers._refresh_nonuniform_parallel_model_config_after_recovery(cfg, runtime)
    result = cfg.model.transformer if container else cached(args)
    assert result.pipeline_model_parallel_size == target.stage_rank(rank).local_pp_size
    assert result.tensor_model_parallel_size == 1
    assert donor.pipeline_model_parallel_layout.layout == old_layout
    assert result is not donor
    expected = pipeline(
        target.pipeline_model_parallel_layout(target.stage_rank(rank).replica_id),
        result.pipeline_model_parallel_size,
    )
    assert result.pipeline_model_parallel_layout.layout == expected.layout
    # A cache that ignores recovery must fail before model construction.
    if not container:
        arguments.core_transformer_config_from_args = lambda args: donor
        with pytest.raises(RuntimeError, match="target TP/PP"):
            helpers._refresh_nonuniform_parallel_model_config_after_recovery(cfg, runtime)


def test_retired_references_release_without_touching_active_state(capsys):
    landing = load_source(
        CORE / "nonuniform_parallel_recovery_landing.py",
        {"_resolve_float16_optimizer": lambda opt: opt},
        {"release_retired_state", "_clear_old_wrapper_references", "_is_ddp_like_wrapper",
         "_clear_ddp_like_wrapper", "_clear_bucket_group_references", "_clear_stale_parameter_references"},
    )
    methods = load_source(
        CORE / "nonuniform_parallel.py", {},
        {"release_grad_sync_plan", "_assert_bucket_membership_mutable", "_has_pending_bucket_dispatch_state"},
    )
    memory = runpy.run_path(str(TRAINING.with_name("recovery_memory.py")))

    def installed():
        ddp = torch.nn.Module()
        ddp.module = torch.nn.Linear(3, 2, bias=False, dtype=torch.bfloat16)
        param = ddp.module.weight
        master = param.detach().float()
        param.main_param = master
        param.main_grad = torch.ones_like(master)
        ddp.bucket_groups = [NS(buckets=[NS(params_list=[param])])]
        ddp.buffers = [param.main_grad]
        ddp.param_to_bucket_group = {param: ddp.bucket_groups[0]}
        state = {master: dict(exp_avg=torch.zeros_like(master), exp_avg_sq=torch.zeros_like(master))}
        optimizer = NS(optimizer=NS(state=state, param_groups=[dict(params=[master])]),
                       float16_groups=[[param]], fp32_from_float16_groups=[[master]],
                       fp32_from_fp32_groups=[], model_chunks=[ddp])
        return [ddp], optimizer

    model, old = installed()
    runtime_cls = type("Runtime", (), {k: v for k, v in vars(methods).items() if callable(v)})
    runtime = runtime_cls()
    runtime._bucket_sync_started = False
    runtime._bucket_sync_epoch = None
    runtime._next_grad_exchange_window_idx = 0
    runtime._plan_to_param = {"p": model[0].module.weight}
    runtime._plan_dispatch = {"p": object()}
    with pytest.raises(RuntimeError, match="unfinished"):
        runtime.release_grad_sync_plan()
    runtime._plan_dispatch.clear()
    runtime._bucket_group_to_plans = {id(model[0]): model[0].bucket_groups}
    new_model, active = installed()
    retired = tuple(model)
    logical, weak = memory["local_state"](retired, old)
    assert all(logical.values())
    model[:] = new_model
    with pytest.raises(RuntimeError, match="active optimizer"):
        landing.release_retired_state(retired, model, active, active)
    with pytest.raises(RuntimeError, match="active model parameters"):
        landing.release_retired_state(model, model, old, active)
    runtime.release_grad_sync_plan()
    landing.release_retired_state(retired, model, old, active)
    assert not old.optimizer.state and not old.model_chunks
    assert not retired[0].buffers and not retired[0].param_to_bucket_group
    del retired
    gc.collect()
    assert all(ref.expired() for ref, _, _ in weak.values())
    assert memory["local_state"](model, active)[0] == logical
    memory["report_release"](4, 0, model, active, weak, dict(allocated_before_gc=120))
    row = json.loads(capsys.readouterr().out)
    assert row["event"] == "recovery_state_release"
    assert row["allocated_before_gc"] == 120
    assert row["live_old_only_storage_bytes"] == dict.fromkeys(logical, 0)


def rank13_layouts(modules, first_mb, world=32):
    """Keep the healthy replica, retire rank 15 and rebuild around failed rank 13."""
    make = modules.layout.NonuniformParallelLayout.from_dict

    def replica(replica_id, mb, groups, cuts):
        stages = [
            dict(layers=[lo, hi], tp_size=len(ranks), ranks=ranks)
            for lo, hi, ranks in zip(cuts, cuts[1:], groups)
        ]
        return dict(replica_id=replica_id, num_microbatches=mb, stages=stages)

    groups = [list(range(i, i + 4)) for i in range(0, world, 4)]
    cuts = (0, 10, 20, 30, 36)
    initial = [replica(i, 16, groups[4 * i:4 * (i + 1)], cuts) for i in range(world // 16)]
    source = make(dict(version=2, replicas=initial))
    target = make(dict(version=2, replicas=[
        replica(0, first_mb, [*groups[:3], [12, 14]], (0, 11, 21, 31, 36)),
        replica(1, 32 - first_mb, groups[4:8], cuts),
        *initial[2:],
    ]))
    return source, target


def test_normal_recovery_guards_and_idle_source(modules):
    source, target = rank13_layouts(modules, 16)
    policy = modules.policy
    decision = policy.RecoveryDecision(policy.RecoveryAction.RECONFIGURE, source, target, {13}, (), "pin")
    assert policy.unavailable_source_ranks(decision) == {13, 15}
    assert set(target.active_ranks) == set(range(32)) - {13, 15}
    assert target.microbatch_plan(0, 1).global_sample_offset == 0
    assert target.microbatch_plan(1, 1).global_sample_offset == 16


@pytest.mark.parametrize("kind", ["full", "partial", "retire", "identity", "rank13"])
@pytest.mark.parametrize("sync_waves", [False, True])
def test_executor_roles_and_groups_after_migration(modules, monkeypatch, kind, sync_waves):
    monkeypatch.setenv("NU_RECOVERY_SYNC_WAVES", "1" if sync_waves else "0")
    store = object()
    clone = Mock(return_value=store)
    get_store = Mock(return_value=NS(clone=clone))
    monkeypatch.setattr(torch.distributed.distributed_c10d, "_get_default_store", get_store)
    source, full = source_and_target(modules)
    if kind == "rank13":
        source, target = rank13_layouts(modules, 16)
        action = modules.policy.RecoveryAction.RECONFIGURE
    elif kind == "full":
        target = full
        action = modules.policy.RecoveryAction.RECONFIGURE
    else:
        directives = {
            frozenset({0}): modules.stub._StubDirective(
                action=(
                    modules.policy.RecoveryAction.RETIRE_REPLICA
                    if kind in ("retire", "identity")
                    else modules.policy.RecoveryAction.RECONFIGURE
                )
            )
        }
        decision = modules.stub.StubRecoveryEngine(directives).decide(source, [0])
        target, action = decision.target_layout, decision.action
        if kind == "identity":
            action = modules.policy.RecoveryAction.RECONFIGURE
    victim = 13 if kind == "rank13" else 0
    decision = modules.policy.RecoveryDecision(
        action, source, target, frozenset({victim}), (), "cpu-test"
    )
    rebuilt = modules.layout.rebuild_target_replica_ids(source, target)
    old_pg, new_pg = object(), object()
    states = modules.states
    rng = types.ModuleType("megatron.core.tensor_parallel.random")
    rng._get_all_rng_states = lambda: (torch.get_rng_state(),)
    rng._set_all_rng_states = lambda state: torch.set_rng_state(state)
    monkeypatch.setitem(sys.modules, "megatron.core.tensor_parallel.random", rng)
    # Topology construction is not under test; use real layout and stage mappings.
    monkeypatch.setattr(type(target), "validate_stage_local_model_dims", lambda *a, **k: None)
    monkeypatch.setattr(type(target), "build_topology", lambda self, **k: NS(layout=self))
    for rank in target.active_ranks:
        get_store.reset_mock()
        clone.reset_mock()
        args = NS(
            rank=rank,
            micro_batch_size=1,
            load="checkpoint",
            pretrained_checkpoint=None,
            iteration=6,
            num_floating_point_operations_so_far=100,
            consumed_train_samples=48,
        )
        runtime = NS(
            topology=NS(layout=target),
            metadata=NS(stage_rank=target.stage_rank(rank)),
            pg_collection=new_pg,
            process_groups=NS(mp=new_pg),
            configure_parallel_state_overrides=Mock(),
            build_p2p_communicator=Mock(return_value=None),
            finalize_model_grads=Mock(),
            rebuild_grad_sync_plan_after_recovery=Mock(),
        )
        runtime.set_membership_epoch = lambda epoch: setattr(runtime, "membership_epoch", epoch)
        old_runtime = NS(
            topology=NS(layout=source),
            membership_epoch=NS(epoch_id=0),
            release_grad_sync_plan=Mock(),
            metadata=NS(stage_rank=source.stage_rank(rank)),
        )
        scheduler = NS(state_dict=lambda: {"num_steps": 6}, load_state_dict=Mock())
        config = NS(finalize_model_grads_func=None, no_sync_func=Mock(), grad_scale_func=Mock())
        target_config = NS() if target.stage_rank(rank).replica_id in rebuilt else config
        model = [object()]
        optimizer = NS(scale_loss=Mock(), step=Mock())
        calls = Mock()
        transfer = NS(
            wait=calls.wait,
            report=NS(
                bytes_moved=0,
                chunks_moved=0,
                rebuilt_params=0,
                rebuilt_buckets=0,
                rebuilt_optimizer_states=0,
            ),
        )
        rerun, timers = Mock(), Mock()

        def build(*a, **kw):
            calls.build()
            torch.rand(17)  # Random initialization must not consume training RNG.
            return [object()], NS(scale_loss=Mock(), step=Mock()), scheduler

        injected = dict(vars(states))
        injected.update(vars(modules.policy))
        injected.update(
            {
                "Any": object,
                "NamedTuple": NamedTuple,
                "train_step": NS(chain=None),
                "get_active_nonuniform_parallel_runtime": lambda: old_runtime,
                "decide_recovery": lambda *a: decision,
                "json": json,
                "os": os,
                "torch": torch,
                "time": time,
                "get_nonuniform_parallel_logical_rank": lambda: rank,
                "_log_nonuniform_parallel_recovery_event": Mock(),
                "stage_local_model_dims": lambda args: {},
                "reinitialize_nonuniform_distributed_world": Mock(),
                "get_attr_wrapped_model": lambda *a: old_pg,
                "reconfigure_nonuniform_parallel_process_groups": Mock(),
                "get_or_create_nonuniform_parallel_group": lambda *a, **k: new_pg,
                "_ACTIVE_PROCESS_GROUP_NAMESPACE": "test",
                "NonuniformParallelRuntime": NS(from_topology=lambda *a, **k: runtime),
                "set_active_nonuniform_parallel_runtime": Mock(),
                "_rebind_nonuniform_parallel_optimizer_process_groups": Mock(),
                "_refresh_nonuniform_parallel_args_after_recovery": Mock(),
                "_refresh_nonuniform_parallel_model_config_after_recovery": Mock(),
                "prepare_recovery_transfer": lambda *a, **k: transfer,
                "release_retired_state": Mock(),
                "local_state": lambda model, optimizer: ({}, {}),
                "launch_async_segments": calls.launch,
                "DONOR": "donor",
                "SELF": "self",
                "INTRA_REPLICA": "intra",
                "setup_model_and_optimizer": build,
                "land_recovered_model_optimizer": lambda handle, model, optimizer, **k: (
                    model,
                    transfer.report,
                ),
                "_rebind_nonuniform_parallel_model_process_groups": Mock(),
                "get_model_config": lambda m: target_config,
                "_refresh_train_step_model_hooks": Mock(),
                "nonuniform_parallel_boundary_logical_shape": Mock(),
                "_rebuild_forward_backward_func_after_nonuniform_parallel_recovery": Mock(),
                "_nonuniform_parallel_recovery_barrier": Mock(),
                "get_rerun_state_machine": lambda: rerun,
                "get_timers": lambda: timers,
                "print_rank_0": Mock(),
            }
        )
        executor = load_source(
            TRAINING,
            injected,
            {
                "NonuniformParallelRecoveryResult",
                "_run_nonuniform_parallel_prototype_elastic_recovery",
            },
        )
        before = torch.get_rng_state().clone()
        result = executor._run_nonuniform_parallel_prototype_elastic_recovery(
            args=args,
            fault_event=NS(kill_ranks=[victim]),
            iteration=6,
            model=model,
            optimizer=optimizer,
            opt_param_scheduler=scheduler,
            config=config,
            pg_collection=old_pg,
            cfg_container=None,
            model_type=None,
            model_provider=None,
            checkpointing_context=None,
        )
        assert torch.equal(before, torch.get_rng_state())
        # Recovery P2P runs alone on a rank: every phase is host-waited before
        # the rank allocates the new model or uses another communicator (64
        # cards froze in-flight waves while the optimizer's first mp
        # all_gather ran next to them).
        donor_kwargs = {}
        local_kwargs = {}
        if sync_waves:
            donor_kwargs = dict(wave_sync_store=store, wave_sync_ranks=tuple(sorted(target.active_ranks)))
            local_kwargs = dict(wave_sync_store=store, wave_sync_ranks=tuple(sorted(
                r for replica in target.replicas if replica.replica_id in rebuilt for r in replica.ranks
            )))
        if action is not modules.policy.RecoveryAction.RECONFIGURE or not rebuilt:
            assert calls.mock_calls == []
        elif target.stage_rank(rank).replica_id in rebuilt:
            assert calls.mock_calls == [
                call.launch(transfer, {"donor"}, **donor_kwargs),
                call.wait(),
                call.launch(transfer, {"self", "intra"}, **local_kwargs),
                call.wait(),
                call.build(),
            ]
        else:
            assert calls.mock_calls == [call.launch(transfer, {"donor"}, **donor_kwargs), call.wait()]
        if sync_waves and action is modules.policy.RecoveryAction.RECONFIGURE and rebuilt:
            get_store.assert_called_once_with()
            clone.assert_called_once_with()
        else:
            get_store.assert_not_called()
            clone.assert_not_called()
        assert result.recovery_step_state.role is states.RecoveryStepRole.NORMAL
        assert result.recovery_step_state.normal_microbatch_plan == target.microbatch_plan(
            target.stage_rank(rank).replica_id, 1
        )
        assert result.recovery_step_state.recovery_microbatch_plan is None
        executor._nonuniform_parallel_recovery_barrier.assert_called_once_with(target.active_ranks, new_pg)
        rerun.set_reduction_group.assert_called_once_with(new_pg)
        timers.set_barrier_group.assert_called_once_with(new_pg)
        runtime.rebuild_grad_sync_plan_after_recovery.assert_called_once_with(model, defer_sequence_hash=False)
        old_runtime.release_grad_sync_plan.assert_called_once_with()
        if target.stage_rank(rank).replica_id in rebuilt:
            executor.release_retired_state.assert_called_once()
        else:
            executor.release_retired_state.assert_not_called()
        assert args.load == "checkpoint" and args.iteration == 6
        assert args.consumed_train_samples == 48
        result.optimizer.step.assert_not_called()
        assert result.config.grad_scale_func is result.optimizer.scale_loss
        if target.stage_rank(rank).replica_id in rebuilt:
            assert config.no_sync_func is config.grad_scale_func is None
            assert result.retired_storages == {}
            scheduler.load_state_dict.assert_called_once_with({"num_steps": 6})
        else:
            assert config.no_sync_func is not None and result.retired_storages is None
            scheduler.load_state_dict.assert_not_called()


def test_retire_and_repeated_faults_preserve_batch(modules):
    raw = yaml.safe_load(
        (ROOT / "tests/unit_tests/nonuniform/golden/stub_decisions.yaml").read_text()
    )
    for case in raw["cases"]:
        if "abort" in case.get("expect", {}):
            continue
        layout = modules.layout.NonuniformParallelLayout.from_dict(raw["layouts"][case["layout"]])
        total = layout.total_num_microbatches
        for entry in case.get("chain", [case]):
            action = modules.policy.RecoveryAction(entry["directive"])
            engine = modules.stub.StubRecoveryEngine(
                {frozenset(entry["kill_ranks"]): modules.stub._StubDirective(action)}
            )
            layout = engine.decide(layout, entry["kill_ranks"]).target_layout
            assert layout.total_num_microbatches == total
        assert layout.to_dict() == case["expect"].get("final_target", case["expect"].get("target"))


@pytest.mark.parametrize("cyclic", [False, True])
@pytest.mark.parametrize("kind", ["full", "partial", "retire", "equal32", "unequal32", "equal64"])
def test_sample_windows_and_adam_updates_match_baseline(modules, cyclic, kind):
    source, target = source_and_target(modules)
    if kind in ("equal32", "unequal32", "equal64"):
        source, target = rank13_layouts(modules, 15 if kind == "unequal32" else 16, int(kind[-2:]))
    elif kind != "full":
        action = (
            modules.policy.RecoveryAction.RETIRE_REPLICA
            if kind == "retire"
            else modules.policy.RecoveryAction.RECONFIGURE
        )
        engine = modules.stub.StubRecoveryEngine(
            {frozenset({0}): modules.stub._StubDirective(action)}
        )
        decision = engine.decide(source, [0])
        target = decision.target_layout
    # A non-divisible dataset tests epoch-tail handling in the cyclic sampler.
    batch = source.total_num_microbatches
    dataset = list(range(batch * 10 + 3))

    def windows(layout, consumed):
        result = []
        plans = [layout.microbatch_plan(r.replica_id, 1) for r in layout.replicas]
        for plan in plans:
            sampler = modules.samplers.build_nonuniform_pretraining_batch_sampler(
                dataset,
                consumed,
                microbatch_plan=plan,
                dataloader_type="cyclic" if cyclic else "single",
                data_sharding=False,
                global_batch_size=batch,
            )
            it = iter(sampler)
            result.append([next(it)[0] for _ in range(plan.local_num_microbatches)])
        return result

    config = NS(timers=None, calculate_per_token_loss=False)
    finalizer = load_source(
        CORE / "nonuniform_parallel.py",
        {
            "get_model_config": lambda model: config,
        },
        {"finalize_model_grads"},
    ).finalize_model_grads
    baseline = torch.nn.Linear(2, 1, dtype=torch.float64)
    recovered = copy.deepcopy(baseline)
    base_opt = torch.optim.AdamW(baseline.parameters(), lr=0.001)
    rec_opt = torch.optim.AdamW(recovered.parameters(), lr=0.001)
    for consumed in range(0, 8 * batch, batch):
        base_ids = sum(windows(source, consumed), [])
        layout = source if consumed < 3 * batch else target
        rec_windows = windows(layout, consumed)
        assert sum(rec_windows, []) == base_ids
        x = torch.tensor([[i / len(dataset), (i % 5) / 5] for i in base_ids], dtype=torch.float64)
        loss = (baseline(x) - x[:, :1]).square().mean()
        base_opt.zero_grad()
        loss.backward()
        # Accumulate the heterogeneous replicas' unnormalized contributions,
        # then use the PRODUCTION global normalization before the Adam update.
        rec_opt.zero_grad()
        rec_loss = 0.0
        for ids in rec_windows:
            x = torch.tensor([[i / len(dataset), (i % 5) / 5] for i in ids], dtype=torch.float64)
            contribution = (recovered(x) - x[:, :1]).square().sum()
            contribution.backward()
            rec_loss += contribution.item() / batch

        def scale(factor):
            for p in recovered.parameters():
                p.grad.mul_(factor)

        wrapper = NS(finish_grad_sync=Mock(), scale_gradients=scale)
        runtime = NS(
            topology=NS(layout=layout),
            _recovery_grad_sync_enter_callback=None,
            _pending_recovery_sequence_hash=False,
            _finish_ready_sync_plans=Mock(),
            _scale_grads_by_num_tokens=Mock(),
            _reset_model_temporary_tensors=Mock(),
            complete_grad_sync_epoch=Mock(),
        )
        finalizer(runtime, [wrapper])
        assert rec_loss == pytest.approx(loss.item(), rel=1e-12, abs=1e-14)
        for p, q in zip(baseline.parameters(), recovered.parameters()):
            torch.testing.assert_close(p.grad, q.grad, rtol=1e-12, atol=1e-14)
        base_opt.step()
        rec_opt.step()
        for p, q in zip(baseline.parameters(), recovered.parameters()):
            torch.testing.assert_close(p, q, rtol=1e-12, atol=1e-14)
            for key in ("step", "exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(
                    base_opt.state[p][key], rec_opt.state[q][key], rtol=1e-12, atol=1e-14
                )


def test_cursor_never_rounds_backwards_and_normal_path_reuses_dataset(modules):
    states = modules.states
    helper = load_source(
        TRAINING,
        {"RecoveryStepRole": states.RecoveryStepRole},
        {
            "_aligned_recovery_consumed",
            "_activate_nonuniform_parallel_recovery_step_data_path",
            "_restore_nonuniform_parallel_data_path_after_recovery_step",
        },
    )
    args = NS(global_batch_size=8, consumed_train_samples=24)
    plan = NS(global_num_samples=8)
    assert helper._aligned_recovery_consumed(args, plan) == 24
    args.consumed_train_samples = 25
    with pytest.raises(RuntimeError, match="cursor"):
        helper._aligned_recovery_consumed(args, plan)
    dataset = object()
    helper._set_nonuniform_parallel_microbatch_plan = Mock()
    helper._build_recovery_iterator_from_dataset = Mock(return_value="iterator")
    provider = Mock(side_effect=AssertionError("dataset must not be rebuilt"))
    result = helper._activate_nonuniform_parallel_recovery_step_data_path(
        args=args,
        config=None,
        recovery_step_state=NS(role=states.RecoveryStepRole.NORMAL, normal_microbatch_plan=plan),
        train_valid_test_dataset_provider=provider,
        recovery_train_dataset=dataset,
    )
    assert result == "iterator"
    after = helper._restore_nonuniform_parallel_data_path_after_recovery_step(
        args=args, recovery_step_state=NS(role=states.RecoveryStepRole.NORMAL),
        recovery_train_dataset=dataset, train_data_iterator=result,
    )
    assert after is result
    helper._set_nonuniform_parallel_microbatch_plan.assert_called_once_with(args, plan)
    helper._build_recovery_iterator_from_dataset.assert_called_once_with(args=args, dataset=dataset)
    provider.assert_not_called()


@pytest.mark.parametrize(
    "partition_dim,stride,shape", [(0, 3, (12, 2)), (1, 1, (2, 12)), (None, 1, (2,))]
)
def test_real_migration_and_optimizer_landing_across_pp_scopes(
    modules, partition_dim, stride, shape
):
    """Exercise actual slicing/landing, including strided QKV and Adam's next update."""
    source, target = source_and_target(modules)
    migration = load_source(CORE / "nonuniform_parallel_migration.py", vars(modules.layout))
    injected = {**vars(modules.layout), **vars(modules.policy), **vars(migration)}
    transfer = load_source(CORE / "nonuniform_parallel_recovery_transfer.py", injected)

    class Float16Wrapper:
        pass

    class ChainedWrapper:
        pass

    landing = load_source(
        CORE / "nonuniform_parallel_recovery_landing.py",
        {
            **injected,
            **vars(transfer),
            "Float16OptimizerWithFloat16Params": Float16Wrapper,
            "ChainedOptimizer": ChainedWrapper,
            "tensor_parallel": NS(copy_tensor_model_parallel_attributes=lambda dst, src: None),
            "copy_optimizer_param_metadata": lambda dst, src: None,
        },
    )
    semantics = [modules.layout.ParameterSemanticId("decoder", i, "weight") for i in range(8)]
    semantics += [
        modules.layout.ParameterSemanticId("embedding", None, "word_embeddings.weight"),
        modules.layout.ParameterSemanticId("final_norm", None, "weight"),
        modules.layout.ParameterSemanticId("output", None, "weight"),
    ]
    semantic_index = {sid: index for index, sid in enumerate(semantics)}
    schema = {sid: migration.ParameterSpec(partition_dim, stride, shape) for sid in semantics}
    plan = migration.build_migration_plan(source, target, schema, failed_ranks=frozenset({0}))
    context = transfer.RecoveryContext(source, target, plan, frozenset({0}), epoch=1, step=6)
    ownership = migration.build_ownership_index(source, schema)
    canonical = {}
    references = {}
    # Give each layer and state distinct values: a shape-only check cannot pass
    # accidentally if any layer, shard, moment, or master tensor is misrouted.
    for sid in semantics:
        initial = (
            torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape) / 100
            + semantic_index[sid]
        )
        master = torch.nn.Parameter(initial.clone())
        opt = torch.optim.AdamW([master], lr=0.001, betas=(0.9, 0.95), weight_decay=0.1)
        for step in range(3):
            master.grad = torch.full_like(master, 0.1 * (semantic_index[sid] + step + 1))
            opt.step()
        references[sid] = (master, opt)
        values = {
            transfer.RecoveryStateKind.MODEL: master.detach().to(torch.bfloat16),
            transfer.RecoveryStateKind.MASTER: master.detach().clone(),
            transfer.RecoveryStateKind.EXP_AVG: opt.state[master]["exp_avg"].clone(),
            transfer.RecoveryStateKind.EXP_AVG_SQ: opt.state[master]["exp_avg_sq"].clone(),
        }
        for kind, value in values.items():
            canonical[transfer.RecoveryStateKey(sid, kind, value.dtype)] = value
    shards = {}
    for key, full in canonical.items():
        shards[key] = {}
        for (sid, rank), entry in ownership.items():
            if sid != key.semantic_id or rank == 0:
                continue
            if partition_dim is None:
                value = full.clone()
            else:
                stage = source.stage_rank(rank)
                # Independent source sharding oracle: each stride piece is
                # partitioned by TP rank before concatenation.
                value = torch.cat(
                    [
                        piece.chunk(stage.local_tp_size, dim=partition_dim)[stage.tp_rank]
                        for piece in full.chunk(stride, dim=partition_dim)
                    ],
                    dim=partition_dim,
                ).clone()
            shards[key][rank] = value
    recovered, report = transfer.recover_state_tensors_from_plan(context, schema, shards)
    state_keys = tuple(sorted(shards))
    for key, rank_values in recovered.items():
        for value in rank_values.values():
            torch.testing.assert_close(value, canonical[key], rtol=0, atol=0)
    # Baseline performs the very next update from the pre-migration state.
    for sid, (master, opt) in references.items():
        master.grad = torch.full_like(master, 0.07 * (semantic_index[sid] + 1))
        opt.step()
    for rank in target.active_ranks:
        local_sids = [
            sid
            for sid in semantics
            if (sid, rank) in migration.build_ownership_index(target, schema)
        ]
        model = torch.nn.Module()
        names = {}
        for sid in local_sids:
            name = f"p{semantic_index[sid]}"
            model.register_parameter(
                name, torch.nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16))
            )
            names[name] = sid
        wrapper = Float16Wrapper()
        params = list(model.parameters())
        mains = [torch.nn.Parameter(p.float()) for p in params]
        wrapper.float16_groups = [params]
        wrapper.fp32_from_float16_groups = [mains]
        wrapper.fp32_from_fp32_groups = [[]]
        wrapper.optimizer = torch.optim.AdamW(mains, lr=0.001, betas=(0.9, 0.95), weight_decay=0.1)
        old_ids = {id(p) for p in params + mains}
        handle = NS(
            _wait_complete=True,
            rank=rank,
            context=context,
            param_schema=schema,
            local_targets={key: ranks[rank] for key, ranks in recovered.items() if rank in ranks},
            state_keys=state_keys,
            report=report,
            optimizer_state_metadata={sid: {"step": torch.tensor(3.0)} for sid in local_sids},
        )
        runtime = NS(topology=NS(layout=target), _semantic_id_for_param_name=names.get)
        models, _ = landing.land_recovered_model_optimizer(
            handle, model, wrapper, target_runtime=runtime
        )
        for name, p in models[0].named_parameters():
            sid = names[name]
            assert id(p) not in old_ids and id(p.main_param) not in old_ids
            for kind, tensor in (
                (transfer.RecoveryStateKind.MODEL, p),
                (transfer.RecoveryStateKind.MASTER, p.main_param),
            ):
                key = transfer.RecoveryStateKey(sid, kind, tensor.dtype)
                torch.testing.assert_close(tensor, canonical[key], rtol=0, atol=0)
            p.main_param.grad = torch.full_like(p.main_param, 0.07 * (semantic_index[sid] + 1))
        wrapper.optimizer.step()
        for name, p in models[0].named_parameters():
            ref, opt = references[names[name]]
            torch.testing.assert_close(p.main_param, ref, rtol=0, atol=0)
            for state in ("step", "exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(
                    wrapper.optimizer.state[p.main_param][state],
                    opt.state[ref][state],
                    rtol=0,
                    atol=0,
                )


@pytest.mark.parametrize("overlap", [False, True])
def test_refresh_only_binds_current_ddp_gradient_hooks(overlap):
    class Wrapper:
        def __init__(self):
            self.ddp_config = NS(overlap_grad_reduce=overlap)
            self.no_sync = Mock()

    hooks = load_source(
        TRAINING,
        dict(DDP=Wrapper, megatron_FSDP=Wrapper, get_active_nonuniform_parallel_runtime=lambda: object()),
        names={"_assert_align_grad_reduce_locked_off", "_refresh_train_step_model_hooks"},
    )
    args = NS(overlap_grad_reduce=overlap, align_grad_reduce=False, overlap_param_gather=False)
    config = NS(no_sync_func=Mock(), grad_sync_func=Mock())
    current = Wrapper()
    hooks._refresh_train_step_model_hooks(args, config, [current])
    assert config.no_sync_func is (current.no_sync if overlap else None)
    assert config.grad_sync_func is None
    current.ddp_config.overlap_grad_reduce = not overlap
    with pytest.raises(RuntimeError, match="overlap mode"):
        hooks._refresh_train_step_model_hooks(args, config, [current])
