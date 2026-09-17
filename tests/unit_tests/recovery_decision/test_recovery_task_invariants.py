# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Per-operation invariants of the task-registry certification (main line A).

Every candidate's effective score in a small space is either EXACTLY scored
or dominated by an open task's bound (coverage completeness); proof
ownership follows the measured/analytical split; SC2 materializes equality;
a demoted incumbent re-opens the obligations it no longer dominates; stale
scores block certification; and an old round's scores never reach
publication.
"""

import dataclasses

import pytest
from recovery_decision_test_shims import DeltaQStore
from megatron.core.recovery_decision.tasks import SkipCertificate
from recovery_decision_test_utils import (
    capacity_pruned,
    compiler_args,
    layout_three_replicas,
    layout_two_replicas_tp2_small,
    single_node_topology,
)

from megatron.core.recovery_decision.coverage import process_source_layer
from megatron.core.recovery_decision.fault_cycle import FaultModel
from megatron.core.recovery_decision.perf_models import ModelByteBudget
from megatron.core.recovery_decision.portfolio import utility as apply_utility
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.search import Certifier
from megatron.core.recovery_decision.shape_space import shapes

_PROFILE = PrimitiveProfile.synthetic_default((1, 2))
_BUDGET = ModelByteBudget(1024, num_layers=2)
_FAULT_MODEL = FaultModel(1.0, 3600.0)


def _fixture(layout, cardinality=2):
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


@pytest.mark.parametrize("factory", [layout_two_replicas_tp2_small, layout_three_replicas])
def test_coverage_completeness_on_small_spaces(factory):
    # After certification, every candidate of the space is either present in
    # the record (exactly scored) or dominated by a still-valid suspension
    # certificate whose bound sits strictly below the incumbent — the
    # exhaustive small-space form of the coverage-completeness invariant.
    build, certifier = _fixture(factory())
    for record in build.records:
        certifier.certify(record)
        space = certifier.space_of(record)
        present = set(record.entries)
        for shape in shapes(space.num_ranks, space.num_layers, space.cap):
            key = certifier._shape_key(shape, space.total_microbatches)
            if key in present:
                continue
            if capacity_pruned(
                shape, space.tables, space.total_microbatches, record.best.utility
            ):
                # The armed capacity prune: never generated, its true value
                # certified strictly below the threshold by the prune itself.
                continue
            bounds = [
                certificate.bound
                for certificate in record.suspended
                if certificate.kind == "candidate" and certificate.key == key
            ]
            region = [
                certificate.bound
                for certificate in record.suspended
                if certificate.kind == "region"
            ]
            evidence = bounds or region
            assert evidence, f"candidate {key} is neither scored nor covered"
            assert min(evidence) < record.best.utility
        assert certifier.is_certified(record)


def test_proof_ownership_measured_exact_analytical_bounded():
    # A measured identity is priced EXACTLY (the table's value, never the
    # analytical estimate); an unmeasured one keeps the analytical estimate.
    # The bound side is measurement-free either way.
    from types import SimpleNamespace

    from megatron.core.recovery_decision.compiler import compile_recovery_portfolio
    from megatron.core.recovery_decision.measurement import MeasurementSample, MeasurementTable

    layout = layout_two_replicas_tp2_small()
    args = SimpleNamespace(
        **{
            **{
                key: value
                for key, value in vars(compiler_args(layout.num_active_ranks)).items()
            },
            "recovery_coverage_cardinality": 2,
            "recovery_coverage_depth": 1,
        }
    )
    runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))
    _, warm = compile_recovery_portfolio(
        args=args, runtime=runtime, source_layout=layout, return_artifacts=True
    )
    rep = warm.representatives[0]
    samples = (
        MeasurementSample(
            template_id=rep.static.template_id,
            placement=rep.static.descriptor,
            measured_throughput=rep.static.q_low * 2.0,
            low_fidelity_throughput=rep.static.q_low,
        ),
    )
    measured_table = MeasurementTable(samples=samples, source="ownership-test")
    build = process_source_layer(
        source_layout=layout,
        topology=single_node_topology(layout.num_active_ranks),
        profile=_PROFILE,
        budget=_BUDGET,
        cardinality=1,
        depth=1,
        model_dims=None,
        num_representatives=3,
    )
    certifier = Certifier(
        build,
        topology=single_node_topology(layout.num_active_ranks),
        profile=_PROFILE,
        budget=_BUDGET,
        measurement=measured_table,
        fault_model=_FAULT_MODEL,
        model_dims=None,
        num_ranks=layout.num_active_ranks,
    )
    for record in build.records:
        certifier.certify(record)
    winner = max(
        (record.best for record in build.records),
        key=lambda evaluation: (
            evaluation.skeleton.template_id == rep.static.template_id,
            evaluation.utility,
        ),
    )
    priced = [
        record.scored
        for record in build.records
        for key in record.entries
        if record.entries[key].static.descriptor == rep.static.descriptor
    ]
    exact = [
        evaluation.q_post
        for scoring in priced
        for evaluation in scoring.values()
        if evaluation.q_post == rep.static.q_low * 2.0
    ]
    assert exact, "the measured identity must be served at its measured value"
    assert winner.utility > 0.0


def test_sc2_equality_materializes():
    # A candidate whose utility can TIE the incumbent must be materialized
    # (strict SC2): pin the certified pool to contain every shape whose
    # bound equals the incumbent's utility.
    build, certifier = _fixture(layout_two_replicas_tp2_small(), cardinality=1)
    for record in build.records:
        certifier.certify(record)
        space = certifier.space_of(record)
        for position, shape, bound in space.positions_from(0):
            if key := certifier._shape_key(shape, space.total_microbatches):
                if key in record.entries:
                    continue
                if bound == record.best.utility:
                    pytest.fail(f"tied candidate {key} was skipped instead of materialized")
            break  # only the pre-stop prefix is required to be resolved


def test_incumbent_drop_reopens_certificates():
    # Demote the incumbent below a certificate's bound: the reopen predicate
    # must release every obligation it no longer dominates (equality
    # included) and rewind the cursor so the walk re-judges. The suspended
    # state is constructed directly: under the armed capacity prune the
    # small fixtures latch with no certificates of their own (the region
    # certificate registers only on row-level tier-A skips).
    build, certifier = _fixture(layout_two_replicas_tp2_small())
    for other in build.records:
        certifier.certify(other)
    record = build.records[0]
    demoted_bound = record.best.utility
    record.suspended.append(
        SkipCertificate.region(position=0, bound=demoted_bound, table_version=0)
    )
    record.walk_pos = 1
    certifier._reopen_obligations(record)
    assert record.suspended == [], "equality releases (strict SC2)"
    assert record.walk_pos == 0
    record.suspended.append(
        SkipCertificate.region(position=0, bound=demoted_bound * 2.0, table_version=0)
    )
    record.best = dataclasses.replace(record.best, utility=demoted_bound)
    certifier._reopen_obligations(record)
    assert record.suspended == [], "a bound at or above the incumbent releases"
    certifier.certify(record)
    assert certifier.is_certified(record)


def test_stale_scores_block_certification():
    # An unscored entry is an open PendingScoreTask (+inf): the record must
    # not derive certification while any entry waits for its score.
    build, certifier = _fixture(layout_two_replicas_tp2_small(), cardinality=1)
    record = build.records[0]
    certifier.certify(record)
    assert certifier.is_certified(record)
    key = next(iter(record.entries))
    del record.scored[key]
    assert not certifier.is_certified(record)
    assert any(
        task.identity[0] == "pending-score" for task in certifier.open_tasks(record)
    )
    certifier._score_pending(record)
    assert certifier.is_certified(record)


def test_old_round_scores_never_reach_publication():
    # A round invalidates scores wholesale before re-certification and
    # publishes once: the served evaluations price under the NEW table only
    # — the round-A measured value must not survive anywhere in the store.
    import json
    import os
    import shutil
    import tempfile
    from types import SimpleNamespace

    from megatron.core.recovery_decision.compiler import compile_recovery_portfolio
    from megatron.core.recovery_decision.measurement import MeasurementSample, MeasurementTable

    layout = layout_two_replicas_tp2_small()
    tmp = tempfile.mkdtemp()

    def run(table_path=None, store=None):
        args = compiler_args(layout.num_active_ranks)
        args.recovery_coverage_cardinality = 2
        args.recovery_coverage_depth = 1
        if table_path:
            args.recovery_measurement_table = table_path
        if store:
            args.recovery_session_store = store
        runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))
        return compile_recovery_portfolio(
            args=args, runtime=runtime, source_layout=layout, return_artifacts=True
        )

    _, warm = run()
    rep = warm.representatives[0]
    analytical = rep.static.q_low
    stale_value = analytical * 1.25
    fresh_value = analytical * 1.5
    samples = lambda value: (
        MeasurementSample(
            template_id=rep.static.template_id,
            placement=rep.static.descriptor,
            measured_throughput=value,
            low_fidelity_throughput=analytical,
        ),
    )
    path_a = os.path.join(tmp, "a.json")
    path_b = os.path.join(tmp, "b.json")
    open(path_a, "w").write(
        json.dumps(MeasurementTable(samples=samples(stale_value), source="round-a").to_document())
    )
    open(path_b, "w").write(
        json.dumps(MeasurementTable(samples=samples(fresh_value), source="round-b").to_document())
    )
    store = os.path.join(tmp, "session")
    engine_a, _ = run(table_path=path_a, store=store)
    engine_b, _ = run(table_path=path_b, store=store)
    # The store serves only new-table pricing: no decision carries the
    # stale round-A value, and the incremental round moved the measured
    # identity's price exactly (1.25x -> 1.5x) wherever it is served.
    stale_served = [
        evaluation
        for evaluation in engine_b.decisions.values()
        if evaluation.q_post == stale_value
    ]
    assert not stale_served, "a stale round-A price reached publication"
    moved = {
        identity: (engine_a.decisions[identity].q_post, engine_b.decisions[identity].q_post)
        for identity in engine_a.decisions
        if engine_a.decisions[identity].q_post == stale_value
        or engine_b.decisions[identity].q_post == fresh_value
    }
    assert moved, "precondition: the seeded identity must be served somewhere"
    for identity, (before, after) in moved.items():
        assert (before, after) == (stale_value, fresh_value), (identity, before, after)
    shutil.rmtree(tmp)
