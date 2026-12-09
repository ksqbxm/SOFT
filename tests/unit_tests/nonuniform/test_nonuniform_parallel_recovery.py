# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""CPU-only unit tests for the nonuniform parallel prototype repair control plane.

Rewritten for the DCU port: destroy-and-rebuild is the only elastic recovery
path (no ncclCommShrink), the deterministic stub engine replaces the planner,
and the ``use_local_synchronization`` parameter no longer exists.
"""

from types import SimpleNamespace
from unittest import mock

import megatron.core.nonuniform_parallel as nonuniform_parallel
import megatron.core.nonuniform_parallel_recovery_landing as recovery_landing
import megatron.core.nonuniform_parallel_recovery_transfer as recovery_transfer
import pytest
import torch
from megatron.core.nonuniform_parallel import (
    NonuniformParallelLayout, NonuniformParallelRankMapping,
    ParameterSemanticId, get_or_create_nonuniform_parallel_group,
    reconfigure_nonuniform_parallel_process_groups,
    reinitialize_nonuniform_distributed_world)
from megatron.core.nonuniform_parallel_layout import rebuild_target_replica_ids
from megatron.core.nonuniform_parallel_migration import (ParameterSpec,
                                                         build_migration_plan)
from megatron.core.nonuniform_parallel_recovery_policy import (
    RecoveryAction, RecoveryDecision, build_recovery_microbatch_plans,
    load_nonuniform_parallel_prototype_elastic_config)
from megatron.core.nonuniform_parallel_recovery_stub import (
    AbortRecovery, StubRecoveryEngine, decide_recovery,
    set_active_recovery_engine)
from megatron.core.nonuniform_parallel_recovery_transfer import (
    RecoveryStateKey, RecoveryStateKind, prepare_topology_reconfiguration_plan)
from megatron.core.optimizer.optimizer import Float16OptimizerWithFloat16Params

from hcu_megatron.features_manager.nonuniform.nonuniform_feature import \
    NonuniformParallelFeature


def _decoder_semantic(layer_id=0):
    return ParameterSemanticId("decoder", layer_id, "self_attention.linear_qkv.weight")


def _source_layout():
    return NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": 0,
                    "num_microbatches": 4,
                    "stages": [{"layers": [0, 1], "tp_size": 2, "ranks": [0, 1]}],
                },
                {
                    "replica_id": 1,
                    "num_microbatches": 4,
                    "stages": [{"layers": [0, 1], "tp_size": 2, "ranks": [2, 3]}],
                },
                {
                    "replica_id": 2,
                    "num_microbatches": 4,
                    "stages": [{"layers": [0, 1], "tp_size": 2, "ranks": [4, 5]}],
                },
            ],
        }
    )


def _pp_layout():
    return NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": 0,
                    "num_microbatches": 4,
                    "stages": [
                        {"layers": [0, 2], "tp_size": 1, "ranks": [0]},
                        {"layers": [2, 4], "tp_size": 1, "ranks": [1]},
                        {"layers": [4, 8], "tp_size": 1, "ranks": [2]},
                    ],
                },
                {
                    "replica_id": 1,
                    "num_microbatches": 4,
                    "stages": [
                        {"layers": [0, 4], "tp_size": 1, "ranks": [3]},
                        {"layers": [4, 8], "tp_size": 1, "ranks": [4]},
                    ],
                },
            ],
        }
    )


def _install_engine(failed_ranks, *, retire=False):
    """Install the stub engine with the directive the test wants."""
    from megatron.core.nonuniform_parallel_recovery_stub import _StubDirective

    directives = {}
    if retire:
        directives[frozenset(failed_ranks)] = _StubDirective(
            action=RecoveryAction.RETIRE_REPLICA
        )
    set_active_recovery_engine(StubRecoveryEngine(directives))


def _decide(layout, failed_ranks, *, retire=False):
    _install_engine(failed_ranks, retire=retire)
    return decide_recovery(layout, failed_ranks)



def test_prototype_elastic_config_loads_fault_schedule(tmp_path):
    layout = _source_layout()
    path = tmp_path / "elastic.yaml"
    path.write_text(
        """
faults:
  - iteration: 7
    kill_ranks: [2]
""",
        encoding="utf-8",
    )

    config = load_nonuniform_parallel_prototype_elastic_config(path, source_layout=layout)

    assert config.faults[0].iteration == 7
    assert config.faults[0].kill_ranks == (2,)


def test_prototype_elastic_config_loads_multi_fault_schedule(tmp_path):
    layout = _source_layout()
    path = tmp_path / "elastic.yaml"
    path.write_text(
        """
inject_faults: true
faults:
  - iteration: 2
    kill_ranks: [2]
  - iteration: 4
    kill_ranks: [4, 5]
""",
        encoding="utf-8",
    )

    config = load_nonuniform_parallel_prototype_elastic_config(path, source_layout=layout)

    assert [event.iteration for event in config.faults] == [2, 4]
    assert config.faults[0].kill_ranks == (2,)
    assert config.faults[0].inject_fault
    assert config.faults[1].kill_ranks == (4, 5)


def test_prototype_elastic_config_rejects_legacy_topology_fields(tmp_path):
    path = tmp_path / "elastic.yaml"
    path.write_text(
        """
fault_iteration: 3
damaged_replica_id: 1
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="no longer accepts legacy topology fields"):
        load_nonuniform_parallel_prototype_elastic_config(path, source_layout=_source_layout())


def test_prototype_elastic_config_rejects_manual_target_topology(tmp_path):
    path = tmp_path / "elastic.yaml"
    path.write_text(
        """
faults:
  - iteration: 3
    kill_ranks: [2]
target_topology: manual-layout.yaml
""",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError, match="target topology is produced by the recovery decision engine"
    ):
        load_nonuniform_parallel_prototype_elastic_config(path, source_layout=_source_layout())


def test_training_args_validate_prototype_elastic_config(tmp_path):
    layout = _source_layout()
    path = tmp_path / "elastic.yaml"
    path.write_text(
        """
faults:
  - iteration: 3
    kill_ranks: [2]
""",
        encoding="utf-8",
    )
    args = SimpleNamespace(
        nonuniform_parallel_layout=layout,
        nonuniform_parallel_prototype_elastic_config=str(path),
        world_size=8,
        dataloader_type="single",
        cuda_graph_impl="none",
        bf16=True,
    )

    NonuniformParallelFeature()._validate_nonuniform_parallel_prototype_elastic_args(args)

    assert args.nonuniform_parallel_prototype_elastic.faults[0].kill_ranks == (2,)


def test_recovery_microbatch_plans_cover_full_window_on_healthy_replicas():
    decision = _decide(_source_layout(), [2])

    plans = build_recovery_microbatch_plans(decision, micro_batch_size=2)

    # Donors are exactly the replicas whose ownership survived intact; the
    # shrunk (TP1) replica is the rebuild target and must not carry a plan.
    rebuild_ids = rebuild_target_replica_ids(decision.source_layout, decision.target_layout)
    assert rebuild_ids
    assert rebuild_ids.isdisjoint(plans)
    total_microbatches = decision.target_layout.total_num_microbatches
    assert sum(plan.local_num_microbatches for plan in plans.values()) == total_microbatches
    expected_offset = 0
    for plan in plans.values():
        assert plan.global_sample_offset == expected_offset
        expected_offset += plan.local_num_samples
    assert expected_offset == total_microbatches * 2
    assert {plan.global_num_samples for plan in plans.values()} == {total_microbatches * 2}


def test_recovery_microbatch_plans_empty_when_every_replica_rebuilds():
    # Both replicas change ownership (replica 0 drops a rank; replica 1 is layer
    # re-balanced), so there is no donor: plans must be empty (synchronous rebuild, then normal training).
    source = NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": 0,
                    "num_microbatches": 4,
                    "stages": [
                        {"layers": [0, 2], "tp_size": 2, "ranks": [0, 1]},
                        {"layers": [2, 4], "tp_size": 2, "ranks": [4, 5]},
                    ],
                },
                {
                    "replica_id": 1,
                    "num_microbatches": 4,
                    "stages": [
                        {"layers": [0, 2], "tp_size": 2, "ranks": [2, 3]},
                        {"layers": [2, 4], "tp_size": 2, "ranks": [6, 7]},
                    ],
                },
            ],
        }
    )
    target = NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": 0,
                    "num_microbatches": 4,
                    "stages": [
                        {"layers": [0, 2], "tp_size": 1, "ranks": [1]},
                        {"layers": [2, 4], "tp_size": 2, "ranks": [4, 5]},
                    ],
                },
                {
                    "replica_id": 1,
                    "num_microbatches": 4,
                    "stages": [
                        {"layers": [0, 1], "tp_size": 2, "ranks": [2, 3]},
                        {"layers": [1, 4], "tp_size": 2, "ranks": [6, 7]},
                    ],
                },
            ],
        }
    )
    assert rebuild_target_replica_ids(source, target) == frozenset({0, 1})
    decision = RecoveryDecision(
        action=RecoveryAction.RECONFIGURE,
        source_layout=source,
        target_layout=target,
        failed_ranks=frozenset({0}),
        retired_replica_ids=(),
        reason="empty-donor fixture",
    )
    assert build_recovery_microbatch_plans(decision, micro_batch_size=2) == {}

@pytest.mark.parametrize(("step", "previous_iteration_skipped"), [(0, False), (3, True)])
def test_survivor_baseline_rejects_without_a_previous_training_step(
    step, previous_iteration_skipped
):
    validator = mock.Mock(return_value=True)
    model = [SimpleNamespace(has_valid_grad_ready_count_baseline=validator)]

    with pytest.raises(RuntimeError, match="complete grad-ready count baseline"):
        recovery_landing._validate_survivor_grad_ready_baseline(
            model,
            recovery_group=None,
            step=step,
            previous_iteration_skipped=previous_iteration_skipped,
        )

    validator.assert_not_called()


def test_prepare_topology_reconfiguration_plan_excludes_failed_source():
    layout = _source_layout()
    semantic = _decoder_semantic()
    schema = {semantic: ParameterSpec(0, 1, (8, 2))}
    decision = _decide(layout, [2])
    plan = prepare_topology_reconfiguration_plan(decision, schema)

    assert all(
        segment.source_rank not in decision.failed_ranks for segment in plan.migration_plan.segments
    )


def test_replica_retirement_cannot_build_migration_plan():
    layout = _source_layout()
    semantic = _decoder_semantic()
    schema = {semantic: ParameterSpec(0, 1, (8, 2))}
    decision = _decide(layout, [2, 3], retire=True)
    with pytest.raises(ValueError, match="must not build a migration plan"):
        prepare_topology_reconfiguration_plan(decision, schema)


def test_reconfigure_process_groups_replaces_stale_healthy_only_group(monkeypatch):
    old_topology = _source_layout().build_topology(untied_embeddings=False)
    new_topology = _decide(
        _source_layout(), [2]
    ).target_layout.build_topology(untied_embeddings=False)
    stale_group = object()
    shared_group = object()
    pre_reshard_group = object()
    post_reshard_group = object()
    old_active_group = object()
    cache = {
        ("nonuniform-parallel-runtime", (1, 3, 5)): stale_group,
        ("nonuniform-parallel-runtime", (3,)): shared_group,
        ("nonuniform-parallel-reshard-pre", (2, 3)): pre_reshard_group,
        ("nonuniform-parallel-reshard-post", (2, 3)): post_reshard_group,
        ("nonuniform-parallel-active", (0, 1, 2, 3, 4, 5)): old_active_group,
    }
    destroyed = []
    created = []
    barriers = []
    monkeypatch.setattr(nonuniform_parallel, "_NONUNIFORM_PARALLEL_PROCESS_GROUP_CACHE", cache)
    monkeypatch.setattr(nonuniform_parallel.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(nonuniform_parallel.dist, "get_rank", lambda: 3)
    monkeypatch.setattr(
        nonuniform_parallel.dist, "destroy_process_group", lambda group: destroyed.append(group)
    )
    monkeypatch.setattr(
        nonuniform_parallel.dist, "new_group", lambda **kwargs: created.append(kwargs) or object()
    )
    monkeypatch.setattr(nonuniform_parallel.dist, "barrier", lambda group: barriers.append(group))
    monkeypatch.setattr(
        nonuniform_parallel, "_align_torch_process_group_name_counter", lambda: None
    )

    reconfigure_nonuniform_parallel_process_groups(old_topology, new_topology)

    assert destroyed == [stale_group, pre_reshard_group, post_reshard_group, old_active_group]
    assert ("nonuniform-parallel-runtime", (1, 3, 5)) not in cache
    assert cache[("nonuniform-parallel-runtime", (3,))] is shared_group
    # Stub-landmark topology: leaders (0, 3, 4) and rank 3's shrunk TP group (3,).
    assert ("nonuniform-parallel-runtime", (0, 3, 4)) in cache
    assert ("nonuniform-parallel-runtime", (3,)) in cache
    assert ("nonuniform-parallel-reshard-pre", (3,)) in cache
    assert ("nonuniform-parallel-reshard-post", (3,)) in cache
    assert {tuple(call["ranks"]) for call in created} == {(0, 3, 4), (0, 1, 3, 4, 5), (3,)}
    assert all("use_local_synchronization" not in call for call in created)
    assert len(barriers) == 1


def test_rank_mapping_keeps_logical_ids_stable_after_world_shrink():
    mapping = NonuniformParallelRankMapping((0, 1, 3, 4, 5, 6, 7))

    assert mapping.world_size == 7
    assert mapping.distributed_rank(3) == 2
    assert mapping.distributed_rank(7) == 6
    assert mapping.logical_rank(2) == 3
    assert mapping.distributed_ranks((0, 3, 4)) == (0, 2, 3)


def test_dynamic_group_creation_translates_logical_ranks(monkeypatch):
    group = object()
    calls = []
    monkeypatch.setattr(nonuniform_parallel, "_NONUNIFORM_PARALLEL_PROCESS_GROUP_CACHE", {})
    monkeypatch.setattr(
        nonuniform_parallel,
        "_NONUNIFORM_PARALLEL_RANK_MAPPING",
        NonuniformParallelRankMapping((0, 1, 3, 4)),
    )
    monkeypatch.setattr(nonuniform_parallel.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(nonuniform_parallel.dist, "get_rank", lambda: 2)
    monkeypatch.setattr(
        nonuniform_parallel.dist, "new_group", lambda **kwargs: calls.append(kwargs) or group
    )
    monkeypatch.setattr(
        nonuniform_parallel, "_align_torch_process_group_name_counter", lambda: None
    )

    result = get_or_create_nonuniform_parallel_group(
        (0, 3, 4), namespace="nonuniform-parallel-active"
    )

    assert result is group
    assert calls == [{"ranks": [0, 2, 3]}]


def test_reconfigure_force_recreate_rebuilds_specs_shared_with_old_world(monkeypatch):
    topology = _decide(_source_layout(), [2]).target_layout.build_topology(
        untied_embeddings=False
    )
    cache = {}
    created = []
    split_calls = []
    barriers = []
    monkeypatch.setattr(nonuniform_parallel, "_NONUNIFORM_PARALLEL_PROCESS_GROUP_CACHE", cache)
    monkeypatch.setattr(nonuniform_parallel.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(nonuniform_parallel.dist, "get_rank", lambda: 3)
    # The E2-1 name-counter alignment round is a real-world collective; this
    # test has no live default group, so stub the sync primitive it uses.
    monkeypatch.setattr(
        nonuniform_parallel, "_align_torch_process_group_name_counter", lambda: None
    )
    monkeypatch.setattr(
        nonuniform_parallel.dist, "new_group", lambda **kwargs: created.append(kwargs) or object()
    )
    monkeypatch.setattr(
        nonuniform_parallel.dist,
        "split_group",
        lambda **kwargs: split_calls.append(kwargs) or object(),
    )
    monkeypatch.setattr(nonuniform_parallel.dist, "barrier", lambda group: barriers.append(group))
    # The split batch path requires a device-bound default PG; this mock world
    # has no real one, so install a fake bound PG for the capability gate.
    monkeypatch.setattr(
        nonuniform_parallel.dist.distributed_c10d._world,
        "default_pg",
        SimpleNamespace(bound_device_id=torch.device("cuda:0")),
        raising=False,
    )

    reconfigure_nonuniform_parallel_process_groups(topology, topology, force_recreate=True)

    # The stub's reconfigure shrinks the damaged replica to its survivor:
    # rank 3's new TP group is the (3,) singleton.
    assert ("nonuniform-parallel-runtime", (3,)) in cache
    assert ("nonuniform-parallel-reshard-pre", (3,)) in cache
    assert ("nonuniform-parallel-reshard-post", (3,)) in cache
    assert not created
    assert split_calls
    assert len(split_calls) < sum(len(call["split_ranks"]) for call in split_calls)
    for call in split_calls:
        occupied_ranks = set()
        for ranks in call["split_ranks"]:
            assert occupied_ranks.isdisjoint(ranks)
            occupied_ranks.update(ranks)
    assert not barriers

def test_optimizer_recovery_preserves_all_direct_state_entries():
    semantic = _decoder_semantic()
    layout = NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {"num_microbatches": 1, "stages": [{"layers": [0, 1], "tp_size": 1, "ranks": [0]}]}
            ],
        }
    )
    schema = {semantic: ParameterSpec(0, 1, (4,))}
    context = recovery_transfer.RecoveryContext(
        old_layout=layout,
        new_layout=layout,
        plan=build_migration_plan(layout, layout, schema),
        failed_ranks=frozenset(),
        epoch=0,
        step=99,
    )
    model_param = torch.nn.Parameter(torch.arange(4, dtype=torch.float32))
    main_param = torch.nn.Parameter(model_param.detach().clone() + 10)
    inner_optimizer = torch.optim.SGD([main_param], lr=0.1, momentum=0.9)
    inner_optimizer.param_groups[0]["step"] = 13
    inner_optimizer.state[main_param] = {
        "momentum_buffer": torch.tensor([1.0, 2.0, 3.0, 4.0]),
        "step": torch.tensor(7, dtype=torch.int64),
        "counter": 11,
        "optional": None,
    }
    optimizer = object.__new__(Float16OptimizerWithFloat16Params)
    optimizer.float16_groups = [[model_param]]
    optimizer.fp32_from_float16_groups = [[main_param]]
    optimizer.fp32_from_fp32_groups = [[]]
    optimizer.optimizer = inner_optimizer
    record = recovery_landing._LocalParameterRecord(
        semantic_id=semantic,
        module=torch.nn.Module(),
        qualified_name="decoder.layers.0.self_attention.linear_qkv.weight",
        leaf_name="weight",
        param=model_param,
    )
    optimizer_records = recovery_landing._collect_optimizer_records(optimizer, [record])

    source_tensors, source_metadata = recovery_landing._collect_local_source_tensors(
        [record], optimizer, optimizer_records, rank=0, context=context
    )
    recovered_by_rank, _ = recovery_transfer.recover_state_tensors_from_plan(
        context, schema, {key: {0: value} for key, value in source_tensors.items()}
    )
    recovered_tensors = {key: values[0] for key, values in recovered_by_rank.items()}
    recovered_metadata = recovery_landing._gather_optimizer_state_metadata(
        source_metadata, context=context
    )
    new_model_param = torch.nn.Parameter(torch.zeros_like(model_param))

    rebuilt = recovery_landing._rebuild_float16_optimizer(
        optimizer,
        optimizer_records,
        {semantic: new_model_param},
        recovered_tensors,
        recovered_metadata,
    )

    new_main_param = new_model_param.main_param
    state = inner_optimizer.state[new_main_param]
    assert rebuilt == 5
    torch.testing.assert_close(state["momentum_buffer"], torch.tensor([1.0, 2.0, 3.0, 4.0]))
    assert state["step"].dtype is torch.int64
    assert state["step"].device == new_main_param.device
    assert state["step"].item() == 7
    assert state["counter"] == 11
    assert state["optional"] is None
    assert inner_optimizer.param_groups[0]["step"] == 13
    assert main_param not in inner_optimizer.state


def test_landing_uses_target_runtime_semantics_for_changed_pp_scope(monkeypatch):
    semantic = _decoder_semantic()
    source_param = torch.nn.Parameter(torch.ones(1))
    target_param = torch.nn.Parameter(torch.zeros(1))
    source_model = torch.nn.Module()
    source_model.register_parameter("weight", source_param)
    target_model = torch.nn.Module()
    target_model.register_parameter("weight", target_param)
    target_runtime = SimpleNamespace(_semantic_id_for_param_name=lambda name: semantic)
    seen = {}
    collect_records = recovery_landing._collect_local_parameter_records

    def collect(raw_chunks, *, semantic_id_for_param_name):
        records = collect_records(raw_chunks, semantic_id_for_param_name=semantic_id_for_param_name)
        seen.setdefault("semantic_ids", []).append(tuple(record.semantic_id for record in records))
        return records

    monkeypatch.setattr(recovery_landing, "_collect_local_parameter_records", collect)
    monkeypatch.setattr(
        recovery_landing,
        "_validate_recovered_tensor_keys",
        lambda *args: (_ for _ in ()).throw(RuntimeError("stop after parameter collection")),
    )
    handle = SimpleNamespace(
        _wait_complete=True, rank=0, context=SimpleNamespace(), param_schema={}, local_targets={}
    )
    monkeypatch.setattr(recovery_landing, "_validate_runtime_target_layout", lambda *args: None)
    monkeypatch.setattr(recovery_landing, "_validate_runtime_recovery_epoch", lambda *args: None)

    with pytest.raises(RuntimeError, match="stop after parameter collection"):
        recovery_landing.land_recovered_model_optimizer(
            handle, target_model, object(), target_runtime=target_runtime
        )

    assert seen["semantic_ids"] == [(semantic,)]


def test_rebuild_lands_model_master_param_and_optimizer_state_on_target_objects(monkeypatch):
    semantic = _decoder_semantic()
    layout = NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {"num_microbatches": 1, "stages": [{"layers": [0, 1], "tp_size": 1, "ranks": [0]}]}
            ],
        }
    )
    decision = SimpleNamespace(
        action=RecoveryAction.RECONFIGURE,
        source_layout=layout,
        target_layout=layout,
        failed_ranks=frozenset(),
    )
    mapper = lambda name: semantic
    runtime = SimpleNamespace(_semantic_id_for_param_name=mapper)

    source_model = torch.nn.Module()
    source_model.has_valid_grad_ready_count_baseline = lambda expected_count: expected_count == 1
    source_param = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float16))
    source_model.register_parameter("weight", source_param)
    source_main = torch.nn.Parameter(torch.tensor([11.0, 12.0, 13.0, 14.0]))
    source_inner = torch.optim.Adam([source_main], lr=0.1)
    source_inner.param_groups[0]["step"] = 3
    source_inner.state[source_main] = {
        "step": torch.tensor(7, dtype=torch.int64),
        "exp_avg": torch.tensor([21.0, 22.0, 23.0, 24.0]),
        "exp_avg_sq": torch.tensor([31.0, 32.0, 33.0, 34.0]),
    }
    source_optimizer = object.__new__(Float16OptimizerWithFloat16Params)
    source_optimizer.float16_groups = [[source_param]]
    source_optimizer.fp32_from_float16_groups = [[source_main]]
    source_optimizer.fp32_from_fp32_groups = [[]]
    source_optimizer.optimizer = source_inner

    target_model = torch.nn.Module()
    old_target_param = torch.nn.Parameter(torch.zeros(4, dtype=torch.float16))
    target_model.register_parameter("weight", old_target_param)
    old_target_main = torch.nn.Parameter(torch.zeros(4))
    target_inner = torch.optim.Adam([old_target_main], lr=0.1)
    target_optimizer = object.__new__(Float16OptimizerWithFloat16Params)
    target_optimizer.float16_groups = [[old_target_param]]
    target_optimizer.fp32_from_float16_groups = [[old_target_main]]
    target_optimizer.fp32_from_fp32_groups = [[]]
    target_optimizer.optimizer = target_inner

    connect = mock.Mock(wraps=recovery_landing.connect_recovery_peers)
    monkeypatch.setattr(recovery_landing, "connect_recovery_peers", connect)
    handle = recovery_landing.prepare_recovery_transfer(
        decision,
        source_model,
        source_optimizer,
        epoch=0,
        step=1,
        source_runtime=runtime,
        target_runtime=runtime,
        rank=0,
    )
    connect.assert_called_once_with(handle)
    recovery_transfer.launch_async_segments(handle, {recovery_transfer.SELF})
    handle.wait()
    rebuilt_model, report = recovery_landing.land_recovered_model_optimizer(
        handle, target_model, target_optimizer, target_runtime=runtime
    )

    new_target_param = rebuilt_model[0].weight
    new_target_main = new_target_param.main_param
    assert new_target_param is not old_target_param
    assert new_target_main is not old_target_main
    assert target_optimizer.float16_groups == [[new_target_param]]
    assert target_optimizer.fp32_from_float16_groups == [[new_target_main]]
    assert target_inner.param_groups[0]["params"] == [new_target_main]
    torch.testing.assert_close(new_target_param, source_param)
    torch.testing.assert_close(new_target_main, source_main)
    torch.testing.assert_close(
        target_inner.state[new_target_main]["exp_avg"], source_inner.state[source_main]["exp_avg"]
    )
    torch.testing.assert_close(
        target_inner.state[new_target_main]["exp_avg_sq"],
        source_inner.state[source_main]["exp_avg_sq"],
    )
    assert target_inner.param_groups[0]["step"] == 3
    assert target_inner.state[new_target_main]["step"].item() == 7
    assert source_model.weight is source_param
    assert source_inner.state[source_main]["step"].item() == 7
    assert report.rebuilt_params == 1
    assert report.rebuilt_optimizer_states == 4


def _fake_transfer_handle(*, requests=()):
    device = torch.device("cpu")
    return recovery_transfer.RecoveryTransferHandle(
        context=SimpleNamespace(new_layout=SimpleNamespace(active_ranks=(0,))),
        param_schema={},
        state_keys=(),
        local_source_tensors={},
        optimizer_state_metadata={},
        rank=0,
        device=device,
        old_ownership_index={},
        new_ownership_index={},
        local_targets={},
        report=recovery_transfer.RecoveryReport(0, 0, 0, 0, 0),
        recovery_stream=None,
        requests=list(requests),
    )


def test_recovery_transfer_wait_is_idempotent_and_releases_lifetime_buffers():
    request = SimpleNamespace(wait=mock.Mock())
    handle = _fake_transfer_handle(requests=(request,))
    handle.send_buffers.append(torch.ones(1))
    handle.received_payloads.append(
        (
            RecoveryStateKey(_decoder_semantic(), RecoveryStateKind.MODEL, torch.float32),
            SimpleNamespace(),
            SimpleNamespace(),
            torch.ones(1),
        )
    )
    monkeypatch_payloads = handle.received_payloads
    handle.local_targets[monkeypatch_payloads[0][0]] = torch.zeros(1)
    write = mock.Mock()

    with mock.patch.object(recovery_transfer, "_write_segment_payload", write):
        handle.wait()
        handle.wait()

    request.wait.assert_called_once_with()
    write.assert_called_once()
    assert handle.requests == []
    assert handle.send_buffers == []
    assert handle.received_payloads == []


def test_recovery_transfer_wait_propagates_error_and_never_lands_payload():
    error = RuntimeError("p2p failed")
    request = SimpleNamespace(wait=mock.Mock(side_effect=error))
    handle = _fake_transfer_handle(requests=(request,))
    write = mock.Mock()

    with mock.patch.object(recovery_transfer, "_write_segment_payload", write):
        with pytest.raises(RuntimeError, match="p2p failed"):
            handle.wait()
        with pytest.raises(RuntimeError, match="p2p failed"):
            handle.wait()

    request.wait.assert_called_once_with()
    write.assert_not_called()
    assert not handle._wait_complete


def test_recovery_transfer_wait_blocks_host_on_each_phase(monkeypatch):
    # Each phase completes on the host before the rank allocates memory or
    # uses another communicator; a later phase is drained by the next wait.
    events = []
    handle = _fake_transfer_handle(
        requests=(SimpleNamespace(wait=lambda: events.append("first")),)
    )
    handle.device = torch.device("cuda", 2)
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda device: events.append(("synchronize", device))
    )

    handle.wait()
    handle.requests.append(SimpleNamespace(wait=lambda: events.append("second")))
    handle.wait()

    assert events == [
        "first", ("synchronize", handle.device), "second", ("synchronize", handle.device)
    ]
    assert handle.requests == []


def test_launch_requires_a_new_wait_before_landing():
    handle = _fake_transfer_handle()
    handle.context = SimpleNamespace(plan=SimpleNamespace(segments=()), recovery_group=object())
    handle.wait()
    assert handle._wait_complete

    recovery_transfer.launch_async_segments(handle, {recovery_transfer.DONOR})

    assert not handle._wait_complete


def test_recovery_chunk_constant_and_report_boundary():
    assert recovery_transfer.RECOVERY_CHUNK_NUMEL == 16 * 1024 * 1024
    payload = torch.empty(recovery_transfer.RECOVERY_CHUNK_NUMEL + 1)
    assert tuple(
        chunk.numel()
        for chunk in recovery_transfer._tensor_chunks(
            payload, recovery_transfer.RECOVERY_CHUNK_NUMEL
        )
    ) == (recovery_transfer.RECOVERY_CHUNK_NUMEL, 1)


def _wire_leg_schema():
    schema = {
        ParameterSemanticId("embedding", None, "emb.weight"): ParameterSpec(0, 1, (64, 12)),
        ParameterSemanticId("final_norm", None, "norm.weight"): ParameterSpec(None, 1, (12,)),
        ParameterSemanticId("output", None, "lm_head.weight"): ParameterSpec(0, 1, (12, 64)),
    }
    for layer in range(4):
        schema[
            ParameterSemanticId("decoder", layer, f"l{layer}.weight")
        ] = ParameterSpec(0, 1, (24, 12))
    return schema


def _wire_leg_layouts():
    old_layout = NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": 0,
                    "num_microbatches": 2,
                    "stages": [
                        {"layers": [0, 2], "tp_size": 2, "ranks": [0, 1]},
                        {"layers": [2, 4], "tp_size": 2, "ranks": [2, 3]},
                    ],
                },
                {
                    "replica_id": 1,
                    "num_microbatches": 2,
                    "stages": [
                        {"layers": [0, 4], "tp_size": 4, "ranks": [4, 5, 6, 7]},
                    ],
                },
            ],
        }
    )
    new_layout = NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": 0,
                    "num_microbatches": 2,
                    "stages": [
                        {"layers": [0, 2], "tp_size": 2, "ranks": [1, 2]},
                        {"layers": [2, 4], "tp_size": 2, "ranks": [3, 5]},
                    ],
                },
                {
                    "replica_id": 1,
                    "num_microbatches": 2,
                    "stages": [
                        {"layers": [0, 2], "tp_size": 2, "ranks": [4, 6]},
                        {"layers": [2, 4], "tp_size": 1, "ranks": [7]},
                    ],
                },
            ],
        }
    )
    return old_layout, new_layout


def test_transfer_handle_rejects_rank_local_state_key_schedule():
    """A rank-local key set drops the receive schedule of stage-mover ranks.

    Rank 2 of the wire layout sources stage-1 shards (l2/l3/norm/lm) but
    targets stage-0 shards (l0/l1/emb).  Building its handle with only the
    keys it sourced allocates no targets and posts no recvs — peers' sends
    stall and multi-source assembly lands stale memory.  The handle must
    fail loudly instead; prepare_recovery_transfer derives the global
    schedule that satisfies the contract.
    """

    old_layout, new_layout = _wire_leg_layouts()
    schema = _wire_leg_schema()
    plan = build_migration_plan(old_layout, new_layout, schema, frozenset({0}))
    context = recovery_transfer.RecoveryContext(
        old_layout=old_layout,
        new_layout=new_layout,
        plan=plan,
        failed_ranks=frozenset({0}),
        epoch=1,
        step=7,
    )
    rank_local_keys = tuple(
        sorted(
            RecoveryStateKey(semantic_id, RecoveryStateKind.MODEL, torch.float32)
            for semantic_id in schema
            if semantic_id.component in ("final_norm", "output")
            or (semantic_id.component == "decoder" and (semantic_id.layer_id or 0) >= 2)
        )
    )
    assert rank_local_keys, "expected rank 2 to source stage-1 semantics only"

    with pytest.raises(ValueError, match="state_keys are missing the MODEL key"):
        recovery_transfer.build_recovery_transfer_handle(
            context,
            schema,
            rank_local_keys,
            {},
            {},
            rank=2,
            device=torch.device("cpu"),
            allocate_local_targets=True,
        )

    global_keys = tuple(
        sorted(
            RecoveryStateKey(semantic_id, RecoveryStateKind.MODEL, torch.float32)
            for semantic_id in schema
        )
    )
    handle = recovery_transfer.build_recovery_transfer_handle(
        context,
        schema,
        global_keys,
        {},
        {},
        rank=2,
        device=torch.device("cpu"),
        allocate_local_targets=True,
    )
    landed_semantics = {key.semantic_id.parameter_path for key in handle.local_targets}
    assert landed_semantics == {"emb.weight", "l0.weight", "l1.weight"}


# ---------------------------------------------------------------------------
# Stub-engine decision semantics (rewritten from the planner tests: the stub
# shrinks damaged stages to their survivors instead of re-placing layouts).
# ---------------------------------------------------------------------------


def test_decision_single_rank_shrinks_only_failed_stage_tp():
    layout = _source_layout()
    decision = _decide(layout, [2])

    assert decision.action is RecoveryAction.RECONFIGURE
    assert decision.failed_ranks == frozenset({2})
    assert decision.retired_replica_ids == ()
    target = decision.target_layout
    # The damaged TP2 stage shrinks to its survivor rank; the two healthy
    # replicas keep their TP2 groups unchanged.
    assert sorted(
        tuple(stage.tp_size for stage in replica.stages) for replica in target.replicas
    ) == [(1,), (2,), (2,)]
    tp1_replica = next(replica for replica in target.replicas if replica.stages[0].tp_size == 1)
    assert tp1_replica.stages[0].tp_ranks == (3,)
    assert 2 not in target.active_ranks
    assert target.get_replica(0).stages == layout.get_replica(0).stages
    assert target.total_num_microbatches == layout.total_num_microbatches


@pytest.mark.parametrize(
    ("failed_rank", "expected_replicas", "expected_microbatches"),
    [
        # Killing any stage of replica 0 drops that whole replica (a stage
        # without survivors cannot live); replica 1 absorbs the microbatches
        # so the global total is preserved.
        (0, ((3, 4),), (8,)),
        (1, ((3, 4),), (8,)),
        (2, ((3, 4),), (8,)),
    ],
)
def test_decision_dead_stage_drops_replica_and_preserves_microbatch_total(
    failed_rank, expected_replicas, expected_microbatches
):
    decision = _decide(_pp_layout(), [failed_rank])

    assert decision.action is RecoveryAction.RECONFIGURE
    target = decision.target_layout
    assert tuple(replica.ranks for replica in target.replicas) == expected_replicas
    assert tuple(replica.num_microbatches for replica in target.replicas) == (
        expected_microbatches
    )
    assert failed_rank not in target.active_ranks
    assert target.total_num_microbatches == _pp_layout().total_num_microbatches


def test_decision_two_failures_retires_every_affected_replica():
    layout = _source_layout()
    decision = _decide(layout, [2, 4], retire=True)

    assert decision.action is RecoveryAction.RETIRE_REPLICA
    assert decision.retired_replica_ids == (1, 2)
    assert decision.target_layout.replica_ids == (0,)
    assert decision.target_layout.get_replica(0).stages == layout.get_replica(0).stages
    # Retiring hardware must not change the optimizer's global batch size.
    assert decision.target_layout.get_replica(0).num_microbatches == 12
    assert set(decision.failed_ranks).isdisjoint(decision.target_layout.active_ranks)


def test_decision_rejects_unknown_and_empty_failures():
    layout = _source_layout()
    _install_engine([2])
    with pytest.raises(ValueError, match="must not be empty"):
        decide_recovery(layout, [])
    with pytest.raises(ValueError, match="absent from the source layout"):
        decide_recovery(layout, [99])


def test_decision_aborts_on_unrecoverable_coverage_gap():
    # A single-replica layout where the failed rank owns a full stage: the
    # layer range has no surviving owner, so no legal target layout exists.
    layout = NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "num_microbatches": 1,
                    "stages": [
                        {"layers": [0, 1], "tp_size": 1, "ranks": [0]},
                        {"layers": [1, 2], "tp_size": 1, "ranks": [1]},
                    ],
                }
            ],
        }
    )
    _install_engine([0])
    with pytest.raises(AbortRecovery, match="COVERAGE_GAP"):
        decide_recovery(layout, [0])


# ---------------------------------------------------------------------------
# Destroy-and-rebuild default-world recovery semantics (single path).
# ---------------------------------------------------------------------------


class _FakeStore:
    pass


def _install_reinitialize_mocks(monkeypatch, *, active, logical_rank):
    """Install destroy/rebuild mocks and return the call ledgers."""

    destroyed_groups = []
    destroyed_default = []
    inits = []
    prefix_stores = []
    cache = {
        ("nonuniform-parallel-runtime", tuple(sorted(active))): object(),
        ("nonuniform-parallel-reshard-pre", (logical_rank,)): object(),
    }
    monkeypatch.setattr(nonuniform_parallel, "_NONUNIFORM_PARALLEL_PROCESS_GROUP_CACHE", cache)
    monkeypatch.setattr(nonuniform_parallel, "_NONUNIFORM_PARALLEL_RENDEZVOUS_STORE", _FakeStore())
    monkeypatch.setattr(nonuniform_parallel.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        nonuniform_parallel.dist,
        "destroy_process_group",
        lambda group=None: destroyed_default.append(group) if group is None else destroyed_groups.append(group),
    )

    class _FakePrefixStore:
        def __init__(self, prefix, store):
            prefix_stores.append((prefix, store))
            self.prefix = prefix
            self.store = store

    monkeypatch.setattr(nonuniform_parallel.dist, "PrefixStore", _FakePrefixStore)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)

    def fake_init_process_group(**kwargs):
        inits.append(kwargs)

    monkeypatch.setattr(nonuniform_parallel.dist, "init_process_group", fake_init_process_group)

    # E3 contract: cached groups are DETACHED (registered for background
    # abort), never destroyed inline.
    detached = []

    def fake_detach():
        groups = [group for group in cache.values() if group is not None]
        detached.extend(groups)
        return list(detached)

    monkeypatch.setattr(
        nonuniform_parallel, "_detach_all_process_groups_from_registry", fake_detach
    )
    abort_calls = []

    def fake_abort_async():
        abort_calls.append(tuple(detached))

    monkeypatch.setattr(
        nonuniform_parallel, "_abort_retired_process_groups_async", fake_abort_async
    )
    return destroyed_groups, destroyed_default, inits, prefix_stores, cache, detached, abort_calls


def test_reinitialize_excluded_rank_is_teardown_only(monkeypatch):
    """A rank absent from active_logical_ranks destroys and never re-joins."""

    (
        destroyed_groups,
        destroyed_default,
        inits,
        _prefix_stores,
        cache,
        detached,
        abort_calls,
    ) = _install_reinitialize_mocks(monkeypatch, active=(0, 1, 2, 3), logical_rank=7)

    mapping = reinitialize_nonuniform_distributed_world(
        (0, 1, 2, 3), rendezvous_id="epoch-1", logical_rank=7, local_rank=0
    )

    assert mapping.logical_ranks == (0, 1, 2, 3)
    # E3: cached groups are detached (never destroyed inline); a leaving rank
    # schedules their background abort, destroys the default group, and never
    # joins a replacement world.
    assert not destroyed_groups
    assert len(detached) == 2
    assert len(abort_calls) == 1
    assert destroyed_default == [None]
    assert inits == []
    assert not cache


def test_reinitialize_survivor_rebuilds_on_prefix_store_of_captured_store(monkeypatch):
    (
        destroyed_groups,
        destroyed_default,
        inits,
        prefix_stores,
        cache,
        detached,
        abort_calls,
    ) = _install_reinitialize_mocks(monkeypatch, active=(0, 1, 2, 3), logical_rank=2)

    # local_rank deliberately differs from logical_rank: the rebuild must bind
    # the device from local_rank, not the (world-logical) rank.
    mapping = reinitialize_nonuniform_distributed_world(
        (0, 1, 2, 3), rendezvous_id="epoch-1", logical_rank=2, local_rank=5
    )

    # E3: old cached groups are detached (aborted later, after the new world's
    # subgroups exist) — reinitialize itself only destroys the default group
    # and never fires the abort pass.
    assert not destroyed_groups
    assert len(detached) == 2
    assert abort_calls == []
    assert destroyed_default == [None]
    assert not cache
    # The rebuild rendezvous is a PrefixStore over the previously captured
    # store, keyed by the rendezvous epoch.
    assert len(prefix_stores) == 1
    prefix, store = prefix_stores[0]
    assert prefix == "nonuniform-parallel-recovery/epoch-1"
    assert isinstance(store, _FakeStore)
    # The survivor joins the replacement world at its new contiguous rank, and
    # the replacement default world carries its identity rank mapping so that a
    # later dist.split_group can still build subgroups: torch's groupRanks()
    # only synthesises that mapping for the process's first process group.
    assert inits == [
        {
            "backend": "nccl",
            "store": inits[0]["store"],
            "rank": mapping.distributed_rank(2),
            "world_size": 4,
            "device_id": torch.device("cuda:5"),
            "pg_options": inits[0]["pg_options"],
        }
    ]
    assert inits[0]["pg_options"].global_ranks_in_group == [0, 1, 2, 3]
    # The store handed to init_process_group is the recovery PrefixStore (the
    # one built over the captured rendezvous store), not a bare store.
    assert inits[0]["store"].prefix == "nonuniform-parallel-recovery/epoch-1"
    assert inits[0]["store"].store is store
    assert mapping.distributed_rank(2) == 2


def test_replacement_default_world_seeds_identity_group_ranks():
    """The rebuilt world must carry the rank mapping torch's split() reads.

    ``ProcessGroupNCCL::groupRanks()`` returns the iota rank mapping only for
    the process's first process group; a default world rebuilt after a
    destroy falls through to ``options_->global_ranks_in_group``, which is
    empty unless ``split()`` itself filled it. ``split()`` then indexes that
    empty vector and dies with a null dereference, which is why every survivor
    used to SIGSEGV the moment recovery rebuilt its subgroups through
    ``dist.split_group``.
    """

    pg_options = nonuniform_parallel._replacement_default_world_pg_options(7)

    assert pg_options is not None
    assert pg_options.global_ranks_in_group == [0, 1, 2, 3, 4, 5, 6]
    # A fresh object each call: the options are handed to init_process_group,
    # which keeps them for the lifetime of the replacement world.
    assert pg_options is not nonuniform_parallel._replacement_default_world_pg_options(7)


def test_reinitialize_unchanged_world_still_rebuilds(monkeypatch):
    """Single-path semantics: no member lost still means destroy + rebuild.

    Upstream later grew a shrink/warmup gate that refuses destroy+reinit for
    an unchanged world; the DCU port deliberately flips that — there is no
    ncclCommShrink here, so destroy-and-rebuild is the only path and must
    stay correct even when the active set did not shrink.
    """

    (
        destroyed_groups,
        destroyed_default,
        inits,
        _prefix_stores,
        _cache,
        _detached,
        _abort_calls,
    ) = _install_reinitialize_mocks(monkeypatch, active=(0, 1, 2, 3), logical_rank=1)

    reinitialize_nonuniform_distributed_world(
        (0, 1, 2, 3), rendezvous_id="epoch-2", logical_rank=1, local_rank=1
    )

    assert destroyed_default == [None]
    assert len(inits) == 1


def test_reinitialize_detaches_cached_groups_and_destroys_only_default(monkeypatch):
    order = []
    cached_group = object()
    cache = {("nonuniform-parallel-runtime", (0, 1)): cached_group}
    monkeypatch.setattr(nonuniform_parallel, "_NONUNIFORM_PARALLEL_PROCESS_GROUP_CACHE", cache)
    monkeypatch.setattr(nonuniform_parallel, "_NONUNIFORM_PARALLEL_RENDEZVOUS_STORE", _FakeStore())
    monkeypatch.setattr(nonuniform_parallel.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(nonuniform_parallel, "get_nonuniform_parallel_logical_rank", lambda: 0)
    monkeypatch.setattr(
        nonuniform_parallel,
        "_detach_all_process_groups_from_registry",
        lambda: [cached_group],
    )
    abort_calls = []
    monkeypatch.setattr(
        nonuniform_parallel,
        "_abort_retired_process_groups_async",
        lambda: abort_calls.append(1),
    )

    def fake_destroy(group=None):
        order.append("default" if group is None else "cached")

    monkeypatch.setattr(nonuniform_parallel.dist, "destroy_process_group", fake_destroy)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(nonuniform_parallel.dist, "PrefixStore", lambda prefix, store: None)
    monkeypatch.setattr(nonuniform_parallel.dist, "init_process_group", lambda **kwargs: None)
    # isolate the module-level retirement list from other tests in this file
    monkeypatch.setattr(
        nonuniform_parallel, "_NONUNIFORM_PARALLEL_RETIRED_PROCESS_GROUPS", []
    )

    reinitialize_nonuniform_distributed_world(
        (0,), rendezvous_id="epoch-3", logical_rank=0, local_rank=0
    )

    # E3 ordering: old-generation subgroups are detached WITHOUT abort, the
    # default world is destroyed synchronously, and the retired abort pass is
    # NOT fired here (the post-rebuild reconfigure fires it once every new
    # subgroup exists).
    assert order == ["default"]
    assert nonuniform_parallel._NONUNIFORM_PARALLEL_RETIRED_PROCESS_GROUPS == [
        cached_group
    ]
    assert abort_calls == []
    assert not cache


def test_recovery_dataset_materialization_sees_source_dataloader():
    """The initial train iterator must retain its dataloader for recovery rebuilds.

    Regression test for a port gap: 0.18.2's iterator construction dropped the
    ``_megatron_source_dataloader`` reference soft carried, so
    ``_materialized_recovery_dataset`` returned None and every elastic recovery
    crashed with no dataset to rebuild rank-local samplers from.
    """

    from megatron.training.training import build_rerun_data_iterator

    from hcu_megatron.training.training_nu import \
        _materialized_recovery_dataset

    class _Dataset(torch.utils.data.Dataset):
        def __len__(self):
            return 4

        def __getitem__(self, index):
            return index

    dataloader = torch.utils.data.DataLoader(_Dataset(), batch_size=2)
    iterator = build_rerun_data_iterator("single", dataloader)
    assert iterator._megatron_source_dataloader is dataloader
    assert _materialized_recovery_dataset(iterator) is dataloader.dataset


@pytest.mark.parametrize("partition_dim", [None, 0, 1])
def test_remote_recovery_receives_directly_only_for_contiguous_target(monkeypatch, partition_dim):
    from megatron.core.nonuniform_parallel_migration import (OwnershipEntry,
                                                             ShardSegment)

    monkeypatch.setattr(nonuniform_parallel, "_NONUNIFORM_PARALLEL_RANK_MAPPING", None)
    monkeypatch.setattr(recovery_transfer, "nonuniform_parallel_distributed_rank", lambda rank: rank)

    semantic = _decoder_semantic()
    key = RecoveryStateKey(semantic, RecoveryStateKind.MODEL, torch.float32)
    shape = (4, 4)
    segment = ShardSegment(semantic, 1, 0, recovery_transfer.DONOR, shape,
                           partition_dim, 1, 0, 1 if partition_dim is None else 2)
    source_entry = OwnershipEntry(semantic, 1, 0, 1, 0, partition_dim, 1, shape)
    target_entry = OwnershipEntry(semantic, 0, 0, 1, 0, partition_dim, 1, shape)
    handle = _fake_transfer_handle()
    handle.state_keys = (key,)
    handle.context = SimpleNamespace(plan=SimpleNamespace(segments=(segment,)),
                                     recovery_group=object())
    handle.old_ownership_index = {(semantic, 1): source_entry}
    handle.new_ownership_index = {(semantic, 0): target_entry}
    target = torch.zeros(shape)
    handle.local_targets = {key: target}
    monkeypatch.setattr(recovery_transfer.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(recovery_transfer.dist, "P2POp", lambda op, tensor, peer, group:
                        SimpleNamespace(tensor=tensor))
    buffers = []
    def batch(ops):
        for op in ops:
            buffers.append(op.tensor)
            op.tensor.fill_(7)
        return [SimpleNamespace(wait=lambda: None)]
    monkeypatch.setattr(recovery_transfer.dist, "batch_isend_irecv", batch)
    write = mock.Mock(wraps=recovery_transfer._write_segment_payload)
    monkeypatch.setattr(recovery_transfer, "_write_segment_payload", write)
    recovery_transfer.launch_async_segments(handle, {recovery_transfer.DONOR})
    handle.wait()
    direct = partition_dim != 1
    assert write.call_count == (0 if direct else 1)
    assert (buffers[0].untyped_storage().data_ptr() == target.untyped_storage().data_ptr()) == direct
    expected = torch.zeros_like(target)
    if partition_dim is None:
        expected.fill_(7)
    else:
        expected.narrow(partition_dim, 0, 2).fill_(7)
    torch.testing.assert_close(target, expected)
