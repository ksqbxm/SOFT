# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import itertools
import random
from types import SimpleNamespace

import pytest

from megatron.core.nonuniform_parallel import MembershipEpoch, RecoveryStepRole, RecoveryStepState
from megatron.core.nonuniform_parallel_layout import (
    NonuniformParallelLayout,
    ParameterSemanticId,
    rebuild_target_replica_ids,
)
from megatron.core.nonuniform_parallel_migration import ParameterSpec
from megatron.core.nonuniform_parallel_recovery_policy import (
    NonuniformParallelPrototypeElasticConfig,
    NonuniformParallelPrototypeFaultEvent,
    RecoveryAction,
    RecoveryDecision,
    build_recovery_microbatch_plans,
)
from megatron.core.nonuniform_parallel_recovery_transfer import (
    prepare_topology_reconfiguration_plan,
)
from megatron.core.recovery_decision.compiler import compile_recovery_portfolio
from megatron.core.recovery_decision.context import canonicalize, template_id_of_layout
from megatron.core.recovery_decision.engine import (
    COVERAGE_GAP,
    UNSEEN_RECOVERY_CONTEXT,
    AbortRecovery,
    decide_recovery,
    set_active_recovery_engine,
)
from megatron.core.recovery_decision.shape_space import ReplicaProfile, Shape, materialize
from megatron.core.recovery_decision.skeleton_library import enumerate_skeletons, realize_skeleton
from megatron.training import arguments as training_arguments
from recovery_decision_test_utils import (
    compiler_args,
    layout_three_replicas,
    layout_two_replicas_pp2_tp2,
    single_node_topology,
)


def _decision(source, failed, profiles):
    """Structurally select the landmark shape and realize it on ordered survivors."""

    expected = template_id_of_layout(
        materialize(
            Shape(tuple(ReplicaProfile(sizes, cut) for sizes, cut in profiles)),
            source.total_num_microbatches,
        )
    )
    skeleton = next(
        candidate
        for candidate in enumerate_skeletons(source, failed)
        if not candidate.is_retire and template_id_of_layout(candidate.layout) == expected
    )
    surviving = tuple(rank for rank in source.active_ranks if rank not in failed)
    return RecoveryDecision(
        action=RecoveryAction.RECONFIGURE,
        source_layout=source,
        target_layout=realize_skeleton(skeleton, surviving),
        failed_ranks=frozenset(failed),
        retired_replica_ids=(),
        reason="test",
    )


def _tp4_layout():
    return NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": replica_id,
                    "num_microbatches": 4,
                    "stages": [
                        {
                            "layers": [0, 2],
                            "tp_size": 4,
                            "ranks": list(range(4 * replica_id, 4 * replica_id + 4)),
                        }
                    ],
                }
                for replica_id in range(3)
            ],
        }
    )


def test_reconfigure_multi_rank_within_one_replica():
    # Landmark: the damaged TP4 replica shrinks to TP2 while the healthy ones stay TP4.
    decision = _decision(_tp4_layout(), [4, 5], (((4,), (2,)), ((4,), (2,)), ((2,), (2,))))
    plans = build_recovery_microbatch_plans(decision, 2)
    assert sorted(replica.stages[0].tp_size for replica in decision.target_layout.replicas) == [
        2,
        4,
        4,
    ]
    assert sum(plan.local_num_microbatches for plan in plans.values()) == 12


def test_reconfigure_multi_rank_across_replicas():
    # Fault [2, 4] damages replicas 1 and 2; the canonical landmark keeps the healthy
    # donor as the largest part, so it occupies slot 0 and retains replica id 0.
    decision = _decision(
        layout_three_replicas(), [2, 4], (((2,), (2,)), ((1,), (2,)), ((1,), (2,)))
    )
    plans = build_recovery_microbatch_plans(decision, 1)
    # Replicas 1 and 2 rebuild; the ownership-unchanged donor is replica 0.
    assert rebuild_target_replica_ids(decision.source_layout, decision.target_layout) == frozenset(
        {1, 2}
    )
    assert set(plans) == {0}


def test_build_recovery_microbatch_plans_partitions_undamaged_set():
    decision = _decision(
        layout_three_replicas(), [2, 4], (((2,), (2,)), ((1,), (2,)), ((1,), (2,)))
    )
    plans = build_recovery_microbatch_plans(decision, 2)
    assert sum(plan.local_num_microbatches for plan in plans.values()) == 12
    assert tuple(plan.global_sample_offset for plan in plans.values()) == (0,)
    assert tuple(plan.local_num_samples for plan in plans.values()) == (24,)


@pytest.mark.parametrize("case", ("same_replica", "cross_replica"))
def test_recovery_transfer_handles_multi_rank_failed_set(case):
    source, failed, profiles = (
        (_tp4_layout(), [4, 5], (((4,), (2,)), ((4,), (2,)), ((2,), (2,))))
        if case == "same_replica"
        else (layout_three_replicas(), [2, 4], (((2,), (2,)), ((1,), (2,)), ((1,), (2,))))
    )
    decision = _decision(source, failed, profiles)
    semantic = ParameterSemanticId("decoder", 0, "self_attention.linear_qkv.weight")
    plan = prepare_topology_reconfiguration_plan(decision, {semantic: ParameterSpec(0, 1, (8, 2))})
    assert all(
        segment.source_rank not in decision.failed_ranks for segment in plan.migration_plan.segments
    )


def test_recovery_step_state_accepts_rebuild_target_replica_ids_set():
    layout = layout_three_replicas()
    normal = layout.microbatch_plan(0, 1)
    recovery = RecoveryStepState(
        iteration=3,
        membership_epoch=MembershipEpoch(1, 3, layout.active_ranks),
        role=RecoveryStepRole.ZERO_GRADIENT_PARTICIPANT,
        rebuild_target_replica_ids=frozenset({0, 1}),
        normal_microbatch_plan=normal,
        recovery_microbatch_plan=None,
    )
    assert recovery.rebuild_target_replica_ids == frozenset({0, 1})


def test_train_step_catchup_guards_use_set_membership():
    # The recovery-step role guards live in the DCU training loop (the
    # executor's own entry point), not in the upstream submodule training.py.
    import os

    here = os.path.dirname(os.path.abspath(__file__))
    dcu_root = os.path.dirname(os.path.dirname(os.path.dirname(here)))
    source = open(
        os.path.join(dcu_root, "hcu_megatron", "training", "training_nu.py"), encoding="utf-8"
    ).read()
    assert "rebuild_target_replica_ids" in source
    assert "local_replica_id" in source


def test_engine_decide_end_to_end_with_monkeypatched_dist():
    source = layout_three_replicas()
    runtime = SimpleNamespace(topology=source.build_topology(untied_embeddings=False))
    engine = compile_recovery_portfolio(
        args=compiler_args(6), runtime=runtime, source_layout=source
    )
    set_active_recovery_engine(engine)
    decision = decide_recovery(source, [0])
    assert decision.failed_ranks == frozenset({0})


def test_decision_store_produces_nonempty_domain():
    source = layout_three_replicas()
    runtime = SimpleNamespace(topology=source.build_topology(untied_embeddings=False))
    engine = compile_recovery_portfolio(
        args=compiler_args(6), runtime=runtime, source_layout=source
    )
    key = canonicalize(source, [0], engine.topology).recovery_key
    assert key in engine.covered_keys
    assert engine.decisions


def test_coverage_domain_includes_all_single_fault_keys():
    source = layout_three_replicas()
    runtime = SimpleNamespace(topology=source.build_topology(untied_embeddings=False))
    engine = compile_recovery_portfolio(
        args=compiler_args(6), runtime=runtime, source_layout=source
    )
    # The reachable-state BFS must cover every single-rank fault's recovery key.
    for rank in source.active_ranks:
        key = canonicalize(source, [rank], engine.topology).recovery_key
        assert key in engine.covered_keys, f"uncovered single-fault recovery key for rank {rank}"


def test_out_of_coverage_fault_is_rejected_at_startup():
    # A scheduled fault on a rank that is not in the layout recovered after
    # the previous fault is a misconfiguration: the engine's startup replay
    # must name it, not abort opaquely at runtime.
    layout = layout_three_replicas()
    runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))
    engine = compile_recovery_portfolio(
        args=compiler_args(6), runtime=runtime, source_layout=layout
    )
    schedule = (
        NonuniformParallelPrototypeFaultEvent(1, (0,)),
        NonuniformParallelPrototypeFaultEvent(2, (99,)),
    )
    with pytest.raises(ValueError, match="not present in the layout recovered"):
        engine.validate_recovery_schedule(layout, schedule)


def test_scheduled_chain_within_coverage_validates():
    # The happy path of the same startup check: a chain the compile covered
    # replays cleanly and returns the final layout.
    layout = layout_three_replicas()
    runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))
    # depth must reach the layout recovered after the previous fault, so a
    # two-fault chain needs depth 2 (required_coverage_bounds).
    args = compiler_args(6)
    args.recovery_coverage_depth = 2
    engine = compile_recovery_portfolio(args=args, runtime=runtime, source_layout=layout)
    schedule = (
        NonuniformParallelPrototypeFaultEvent(1, (0,)),
        NonuniformParallelPrototypeFaultEvent(2, (5,)),
    )
    final = engine.validate_recovery_schedule(layout, schedule)
    assert final.active_ranks


def test_required_coverage_bounds_track_the_schedule():
    # The configured coverage bounds must reach the schedule, or the chain
    # is absent from the compiled domain and would abort mid-flight.
    from megatron.core.nonuniform_parallel_recovery_policy import required_coverage_bounds

    schedule = (
        NonuniformParallelPrototypeFaultEvent(1, (0,)),
        NonuniformParallelPrototypeFaultEvent(2, (5, 6)),
    )
    assert required_coverage_bounds(schedule) == (2, 2)
    assert required_coverage_bounds(()) == (1, 1)


def test_recoverable_all_damaged_fault_reconfigures():
    # Fault [0, 3] damages both replicas (no healthy donor) but every shard still
    # has a surviving owner, so the full shape space still yields a valid target
    # (dp-changing shapes being present is pinned by the landmark tests).
    source = layout_two_replicas_pp2_tp2()
    runtime = SimpleNamespace(topology=source.build_topology(untied_embeddings=False))
    args = compiler_args(8)
    args.recovery_coverage_cardinality = 2  # multi-rank fault event, not covered by the default
    engine = compile_recovery_portfolio(args=args, runtime=runtime, source_layout=source)
    decision = engine.decide(source, [0, 3])
    assert decision.action is RecoveryAction.RECONFIGURE
    target = decision.target_layout
    assert target.num_active_ranks == 6
    assert all(replica.num_layers == source.num_layers for replica in target.replicas)


def test_data_lost_fault_is_coverage_gap():
    # Fault [0, 2] kills the tp_rank-0 owner of layer 0 in BOTH replicas: that shard has no surviving
    # copy, so the fault is physically unrecoverable and must surface as a COVERAGE_GAP (not a phantom
    # target that crashes migration at runtime).
    source = layout_two_replicas_pp2_tp2()
    runtime = SimpleNamespace(topology=source.build_topology(untied_embeddings=False))
    args = compiler_args(8)
    args.recovery_coverage_cardinality = 2  # multi-rank fault event, not covered by the default
    engine = compile_recovery_portfolio(args=args, runtime=runtime, source_layout=source)
    with pytest.raises(AbortRecovery, match="PORTFOLIO_COVERAGE_GAP"):
        engine.decide(source, [0, 2])


def test_covered_faults_never_hit_unseen_context():
    # Headline coverage guarantee: every cardinality<=2 fault from the initial
    # layout either recovers or COVERAGE_GAP-aborts, but never UNSEEN_CONTEXT
    # (the reachable-state BFS covered every (rho', s)). The N=6 fixture keeps the
    # exhaustive fault loop cheap; the assertion is fixture-independent.
    source = layout_three_replicas()
    runtime = SimpleNamespace(topology=source.build_topology(untied_embeddings=False))
    args = compiler_args(6)
    args.recovery_coverage_cardinality = 2  # headline guarantee spans 2-rank fault events
    engine = compile_recovery_portfolio(args=args, runtime=runtime, source_layout=source)
    ranks = list(source.active_ranks)
    for size in (1, 2):
        for failed in itertools.combinations(ranks, size):
            try:
                engine.decide(source, list(failed))
            except AbortRecovery as abort:
                assert abort.reason != UNSEEN_RECOVERY_CONTEXT, f"UNSEEN for {failed}"


def test_random_fail_stop_sequence_never_unseen():
    source = layout_three_replicas()
    runtime = SimpleNamespace(topology=source.build_topology(untied_embeddings=False))
    args = compiler_args(6)
    args.recovery_coverage_cardinality = 2  # sampled faults span 2-rank events
    engine = compile_recovery_portfolio(args=args, runtime=runtime, source_layout=source)
    rng = random.Random(20260812)
    ranks = list(source.active_ranks)
    for _ in range(60):
        failed = rng.sample(ranks, rng.randint(1, 2))
        try:
            engine.decide(source, failed)
        except AbortRecovery as abort:
            assert abort.reason != UNSEEN_RECOVERY_CONTEXT, f"UNSEEN for {failed}"


