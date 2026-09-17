# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Certification-time instrumentation sanity pins (B1, task-registry surface).

The certifier's proof obligations live in a per-record task registry
(``tasks.py``): suspension certificates the walk registered, the analytic
tail task per space, derived pending-score tasks, and — from the directed
query leg — measurement queries. ``Certifier.stats`` exposes the registry's
live counters and ``CompileArtifacts`` carries them out of the compile (src
rank only), so the measurement scripts can answer the drain questions —
how much suspension the walk needed (``suspended``), whether the compile
ended with every obligation discharged (``open_tasks``), what the
certification walk cost (``replay_steps``). These tests pin the invariants
the numbers rely on.
"""

import dataclasses
from types import SimpleNamespace

from recovery_decision_test_shims import DeltaQStore
from recovery_decision_test_utils import (
    compiler_args,
    layout_two_replicas_tp2_small,
    single_node_topology,
)

from megatron.core.recovery_decision.compiler import compile_recovery_portfolio
from megatron.core.recovery_decision.coverage import process_source_layer
from megatron.core.recovery_decision.fault_cycle import FaultModel
from megatron.core.recovery_decision.perf_models import ModelByteBudget
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.search import Certifier

_PROFILE = PrimitiveProfile.synthetic_default((1, 2))
_BUDGET = ModelByteBudget(1024, num_layers=2)
_FAULT_MODEL = FaultModel(1.0, 3600.0)


def _certified_fixture(cardinality=2):
    layout = layout_two_replicas_tp2_small()
    build = process_source_layer(
        source_layout=layout,
        topology=single_node_topology(layout.num_active_ranks),
        profile=_PROFILE,
        budget=_BUDGET,
        cardinality=cardinality,
        depth=1,
        model_dims=None,
        num_representatives=3,
    )
    certifier = Certifier(
        build,
        topology=single_node_topology(layout.num_active_ranks),
        profile=_PROFILE,
        budget=_BUDGET,
        measurement=DeltaQStore(),
        fault_model=_FAULT_MODEL,
        model_dims=None,
        num_ranks=layout.num_active_ranks,
    )
    return build, certifier


def test_certifier_counters_and_registry_are_consistent_per_record():
    # The exact compile derives certification from the open-task registry:
    # this pins that the counters stay coherent (a pop is always a
    # materialization step, replay steps dominate pops, every registered
    # certificate is in some record's suspended list) and that every record
    # ends certified with a positive utility and a DISCHARGED registry.
    build, certifier = _certified_fixture()
    for record in build.records:
        certified = certifier.certify(record)
        assert record.best is certified
        assert certified.utility > 0.0
        # Re-certifying is idempotent: the derived certification holds.
        assert certifier.certify(record) is certified
        assert certifier.is_certified(record)
        assert certifier.open_tasks(record) == []
    assert certifier.stats["pops"] >= 0
    assert certifier.stats["replay_steps"] >= certifier.stats["pops"]
    assert certifier.stats["suspended"] == sum(
        len(record.suspended) for record in build.records
    )
    # A fully certified compile discharges every obligation.
    assert certifier.stats["open_tasks"] == 0


def test_registry_reopens_when_the_incumbent_drops():
    # The reopen contract the round logic relies on: after the incumbent is
    # demoted, every suspension certificate whose bound no longer certifies
    # must re-open (equality included — SC2), releasing its certificate and
    # rewinding the walk cursor to the deepest reopened position.
    build, certifier = _certified_fixture()
    for record in build.records:
        certifier.certify(record)
    record = next(r for r in build.records if r.suspended)
    assert record.best is not None
    demoted = dataclasses.replace(record.best, utility=record.best.utility * 0.5)
    original = record.best
    record.best = demoted
    before = record.walk_pos
    certifier._reopen_obligations(record)
    assert not [cert for cert in record.suspended if cert.bound >= demoted.utility], (
        "every bound at/above the demoted incumbent must be released"
    )
    assert record.walk_pos <= before
    # With the incumbent restored, the walk re-judges and re-certifies.
    record.best = original
    certifier.certify(record)
    assert certifier.is_walk_terminal(record)


def test_artifacts_carry_the_counters_and_the_realizations():
    layout = layout_two_replicas_tp2_small()
    args = compiler_args(layout.num_active_ranks)
    args.recovery_coverage_cardinality = 2
    args.recovery_coverage_depth = 1
    runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))
    engine, artifacts = compile_recovery_portfolio(
        args=args, runtime=runtime, source_layout=layout, return_artifacts=True
    )
    assert engine is not None
    # One decision per realization, and the counters survive the trip out.
    assert len(artifacts.realizations) == len(engine.decisions)
    assert artifacts.certifier_stats["pops"] >= 0
    assert artifacts.certifier_stats["replay_steps"] >= artifacts.certifier_stats["pops"]
    assert artifacts.certifier_stats["open_tasks"] == 0
    for realization in artifacts.realizations:
        assert realization.argmax.utility > 0.0
