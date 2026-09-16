# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import logging
from types import SimpleNamespace

import pytest

from megatron.core.nonuniform_parallel_layout import (
    NonuniformParallelLayout,
    migration_is_feasible,
    rebuild_target_replica_ids,
)
from megatron.core.nonuniform_parallel_recovery_policy import (
    NonuniformParallelPrototypeFaultEvent,
    RecoveryAction,
    RecoveryDecision,
)
from megatron.core.recovery_decision.compiler import compile_recovery_portfolio
from megatron.core.recovery_decision.context import canonicalize
from megatron.core.recovery_decision.engine import (
    AbortRecovery,
    OnlineRecoveryEngine,
    decide_recovery,
    set_active_recovery_engine,
)
from megatron.core.recovery_decision.fault_cycle import FaultModel
from recovery_decision_test_shims import DeltaQStore, FullLayoutSample
from megatron.core.recovery_decision.perf_models import ModelByteBudget, placement_descriptor
from megatron.core.recovery_decision.placement import prepare_placement_context, realize_candidate
from megatron.core.recovery_decision.portfolio import score_candidates, static_eval
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.skeleton_library import enumerate_skeletons
from megatron.core.recovery_decision.static_identity import physical_features
from recovery_decision_test_utils import (
    compiler_args,
    layout_three_replicas,
    layout_two_replicas_tp2_small,
    single_node_topology,
)


def _engine(measurement=DeltaQStore()):
    layout = layout_three_replicas()
    topology = single_node_topology(6)
    profile = PrimitiveProfile.synthetic_default((1, 2))
    fault_model = FaultModel(1.0, 3600.0)
    budget = ModelByteBudget(1024, num_layers=2)
    context = canonicalize(layout, [0], topology)
    # Build the single-identity decision (layout, {0}) over the full pool.
    surviving = tuple(rank for rank in layout.active_ranks if rank != 0)
    placement_context = prepare_placement_context(layout, surviving, topology)
    statics = []
    for skeleton in enumerate_skeletons(layout, [0]):
        realized_placement = realize_candidate(placement_context, skeleton)
        static = static_eval(realized_placement, profile=profile, budget=budget)
        statics.append((realized_placement.realized, static))
    decision = score_candidates(statics, measurement=measurement, fault_model=fault_model)[0]
    return OnlineRecoveryEngine(
        topology=topology,
        decisions={(layout, frozenset({0})): decision},
        covered_keys={context.recovery_key},
    )


def test_engine_decide_returns_recovery_decision_shape():
    decision = _engine().decide(layout_three_replicas(), [0])
    assert isinstance(decision, RecoveryDecision)
    assert decision.action in (RecoveryAction.RECONFIGURE, RecoveryAction.RETIRE_REPLICA)


def test_engine_decide_picks_argmax_skeleton():
    layout = layout_three_replicas()
    engine = _engine()
    evaluation = engine.evaluate(layout, [0])
    decision = engine.decide(layout, [0])
    assert decision.target_layout == evaluation.skeleton.layout


def test_engine_decide_reason_string_is_byte_stable():
    # The functional e2e grep reads `Q_post=` from this exact format; no
    # unit test pinned it before. Byte-for-byte pin.
    layout = layout_three_replicas()
    engine = _engine()
    winner = engine.evaluate(layout, [0])
    decision = engine.decide(layout, [0])
    assert decision.reason == (
        f"fault-cycle argmax J={winner.utility:.8g}, "
        f"Q_post={winner.q_post:.8g}, R={winner.recovery_seconds:.8g}s"
    )


def test_engine_decide_aborts_on_unseen_context():
    with pytest.raises(AbortRecovery, match="UNSEEN_RECOVERY_CONTEXT"):
        _engine().decide(layout_three_replicas(), [0, 1])


def test_engine_decide_logs_unseen_context(caplog):
    with caplog.at_level(logging.ERROR), pytest.raises(AbortRecovery):
        _engine().decide(layout_three_replicas(), [0, 1])
    assert "UNSEEN_RECOVERY_CONTEXT" in caplog.text


def test_engine_singleton_unset_raises():
    set_active_recovery_engine(None)
    with pytest.raises(RuntimeError, match="engine is unset"):
        decide_recovery(layout_three_replicas(), [0])


def test_decide_recovery_rejects_empty_duplicate_unknown_failures():
    engine = _engine()
    layout = layout_three_replicas()
    with pytest.raises(ValueError, match="must not be empty"):
        engine.decide(layout, [])
    with pytest.raises(ValueError, match="duplicates"):
        engine.decide(layout, [0, 0])
    with pytest.raises(ValueError, match="absent"):
        engine.decide(layout, [99])


def test_q_retire_default_behavior():
    layout = layout_three_replicas()
    topology = single_node_topology(6)
    retire = next(s for s in enumerate_skeletons(layout, [0]) if s.is_retire)
    sample = FullLayoutSample(
        template_id=retire.template_id,
        placement=placement_descriptor(
            retire.template_id, physical_features(retire.layout, topology)
        ),
        measured_throughput=1000.0,
        low_fidelity_throughput=0.0,
    )
    engine = _engine(DeltaQStore((sample,)))
    winner = engine.evaluate(layout, [0])
    decision = engine.decide(layout, [0])
    assert (decision.action is RecoveryAction.RETIRE_REPLICA) == winner.skeleton.is_retire


def test_engine_decision_preserves_execution_contract_fields():
    source = layout_three_replicas()
    decision = _engine().decide(source, [0])
    assert decision.source_layout is source
    assert not (decision.failed_ranks & set(decision.target_layout.active_ranks))


def _compiled_engine(*, depth=2, cardinality=2, k=3):
    layout = layout_two_replicas_tp2_small()
    runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))
    args = compiler_args(4)
    args.recovery_coverage_cardinality = cardinality
    args.recovery_coverage_depth = depth
    args.recovery_representative_count = k
    engine = compile_recovery_portfolio(args=args, runtime=runtime, source_layout=layout)
    return layout, engine


def test_decision_store_serves_the_certified_record_argmax():
    # Rule R: a hit serves the record's certified argmax — the same argmax a
    # fresh full-pool score over the record's entries produces (the
    # certification soundness, asserted end-to-end through the store).
    from megatron.core.recovery_decision.compiler import compile_recovery_portfolio as compile_fn
    from megatron.core.recovery_decision.fault_cycle import FaultModel as FM
    from megatron.core.recovery_decision.portfolio import score_candidates as score

    layout = layout_two_replicas_tp2_small()
    runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))
    args = compiler_args(4)
    args.recovery_coverage_cardinality = 2
    args.recovery_coverage_depth = 2
    engine, artifacts = compile_fn(
        args=args, runtime=runtime, source_layout=layout, return_artifacts=True
    )
    fault_model = FM(1.0, 3600.0)
    assert engine.decisions
    by_identity = {(r.source, r.delta): r for r in artifacts.realizations}
    for (source, failed), cached in engine.decisions.items():
        record = by_identity[(source, failed)]
        full = score(
            ((entry.realized, entry.static) for entry in record.entries),
            measurement=artifacts.measurement,
            fault_model=fault_model,
        )
        assert cached == full[0]  # the certified argmax == the exhaustive argmax
        assert engine.evaluate(source, failed) is cached


def test_same_key_unseen_identity_aborts():
    # {0,1} and {0,3} share one recovery key on two_small but are different
    # concrete realizations: the offline compile enumerates every runtime-
    # reachable (source, delta) identity, so a store-bearing engine that
    # cannot serve one has hit a compile-coverage bug and must abort —
    # DECISION_TABLE_MISS, never a silent recompute off the compiled chain.
    layout, engine = _compiled_engine(depth=1, cardinality=2)
    omega_one = (layout, frozenset({0, 1}))
    omega_two = (layout, frozenset({0, 3}))
    assert (
        canonicalize(layout, [0, 1], engine.topology).recovery_key
        == canonicalize(layout, [0, 3], engine.topology).recovery_key
    )
    assert omega_one in engine.decisions
    assert omega_two in engine.decisions
    partial = {omega_one: engine.decisions[omega_one]}
    with pytest.raises(AbortRecovery, match="DECISION_TABLE_MISS"):
        OnlineRecoveryEngine(
            topology=engine.topology, decisions=partial, covered_keys=engine.covered_keys
        ).evaluate(layout, [0, 3])


def test_schedule_replay_never_places(monkeypatch):
    # Every scheduled fault is an exactly-compiled realization: the depth-2
    # replay resolves entirely from the decision store, placing nothing.
    # Under the chain compile this is also the end-to-end closure pin: hop 1
    # hits the store, the entry is the record's certified argmax — exactly
    # the child expand_chain enqueued — so hop 2's source is a compiled
    # layout and hits the store in turn.
    import megatron.core.recovery_decision.placement as placement_module

    layout, engine = _compiled_engine(depth=2, cardinality=1)
    counts = {"place": 0}
    real_place = placement_module.place

    def counting_place(*args, **kwargs):
        counts["place"] += 1
        return real_place(*args, **kwargs)

    monkeypatch.setattr(placement_module, "place", counting_place)
    faults = (
        NonuniformParallelPrototypeFaultEvent(1, (0,)),
        NonuniformParallelPrototypeFaultEvent(2, (2,)),
    )
    final = engine.validate_recovery_schedule(layout, faults)
    assert final.num_active_ranks < layout.num_active_ranks
    assert counts["place"] == 0


def test_runtime_hops_stay_on_the_compiled_chain():
    # Chain closure, pinned over the store: every served hop lands on the
    # layout the compile expanded (the entry's realization IS the child
    # expand_chain enqueued), so a subsequent fault on the landing layout
    # resolves from the store instead of aborting UNSEEN. The one legal
    # exception: a landing layout whose every cardinality-bounded fault is
    # data-lost has no records by construction — its runtime abort is
    # COVERAGE_GAP (physically unrecoverable), never UNSEEN. On this fixture
    # the depth-2 landings are exactly that case (single-replica layouts
    # where any further fault kills a sole shard owner). Walked two levels
    # deep on the depth-3 compile — hop 3 is past the depth bound and out of
    # scope by contract.
    layout, engine = _compiled_engine(depth=3, cardinality=1, k=3)
    store_sources = {source for (source, _delta) in engine.decisions}
    first_hops = {
        delta: engine.decide(layout, delta).target_layout
        for (source, delta) in engine.decisions
        if source == layout
    }
    assert first_hops
    for delta, target in first_hops.items():
        assert target in store_sources or target == layout
        if target == layout:
            continue  # identity reconfigure: the root's own entries cover it
        for source, next_delta in engine.decisions:
            if source != target:
                continue
            second = engine.decide(target, next_delta).target_layout
            if second in store_sources:
                continue
            assert not any(
                migration_is_feasible(second, (rank,)) for rank in second.active_ranks
            ), "landing layout left the store while a recoverable fault exists on it"


def test_engine_may_decide_empty_rebuild_reconfigure():
    # Pool spec (phase 2, dp >= 2): killing every rank of one pp2 x tp1
    # replica leaves ONE surviving replica — the identity RECONFIGURE target
    # would be a single-replica layout, outside the candidate pool, so RETIRE
    # wins outright (the c1 semantics: a certified target must survive the
    # next single-replica-destroying fault). Pre-pool this pinned the
    # identity reconfigure with an empty rebuild set; that branch remains
    # reachable at >= 2 surviving replicas.
    layout = NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": 0,
                    "num_microbatches": 2,
                    "stages": [
                        {"layers": [0, 2], "tp_size": 1, "ranks": [0]},
                        {"layers": [2, 4], "tp_size": 1, "ranks": [1]},
                    ],
                },
                {
                    "replica_id": 1,
                    "num_microbatches": 2,
                    "stages": [
                        {"layers": [0, 2], "tp_size": 1, "ranks": [2]},
                        {"layers": [2, 4], "tp_size": 1, "ranks": [3]},
                    ],
                },
            ],
        }
    )
    args = compiler_args(4)
    args.num_layers = 4
    args.recovery_coverage_cardinality = 2
    args.recovery_coverage_depth = 1
    runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))
    engine = compile_recovery_portfolio(args=args, runtime=runtime, source_layout=layout)

    decision = engine.decide(layout, [2, 3])

    assert decision.action is RecoveryAction.RETIRE_REPLICA
    assert decision.retired_replica_ids == (1,)
