# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Certification-time instrumentation (B1) sanity pins.

``Certifier.certifications`` records one ``CertificationSnapshot`` per
certify call and ``CompileArtifacts`` carries them (src rank only), so the
measurement scripts can answer the drain questions — is the erl inflation
the dominant bound slack (``erl_ratio``), how much slack remained at the SC2
stop (``bound_ratio``), what did the certification walk cost
(``replay_steps``). These tests pin the invariants the numbers rely on.
"""

from types import SimpleNamespace

from megatron.core.recovery_decision.compiler import compile_recovery_portfolio
from megatron.core.recovery_decision.coverage import process_source_layer
from megatron.core.recovery_decision.fault_cycle import FaultModel
from recovery_decision_test_shims import DeltaQStore
from megatron.core.recovery_decision.perf_models import ModelByteBudget
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.search import Certifier
from recovery_decision_test_utils import (
    compiler_args,
    layout_two_replicas_tp2_small,
    single_node_topology,
)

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


def test_certifier_counters_are_consistent_per_record():
    # The exact compile keeps the walk counters and drops the certificate
    # face: this pins that the counters stay coherent (a pop is always a
    # materialization step, replay steps dominate pops) and that every
    # record ends certified with a positive utility.
    build, certifier = _certified_fixture()
    for record in build.records:
        certified = certifier.certify(record)
        assert record.best is certified
        assert certified.utility > 0.0
        # Re-certifying is idempotent: the certified argmax is latched.
        assert certifier.certify(record) is certified
    assert certifier.stats["pops"] >= 0
    assert certifier.stats["replay_steps"] >= certifier.stats["pops"]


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
    for realization in artifacts.realizations:
        assert realization.argmax.utility > 0.0
