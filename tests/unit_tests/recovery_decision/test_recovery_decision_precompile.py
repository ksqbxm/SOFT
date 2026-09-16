# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Pins for the precompile store's exactness, format and version keys.

The store is an exactness contract, not a cache heuristic: a hit requires a
bit-equal version key, and the served decisions must be BIT-IDENTICAL to the
direct compile's — same skeletons, same scores, same covered keys, same online
evaluate behavior. The seams are declared, never silent: a version drift or a
missing source is a cold-path recompile with a written-back store, a corrupt
store is discarded declaratively, and a store written by the OLD
budget/ε certificate format is rejected by name rather than reinterpreted.
"""

import json
from types import SimpleNamespace

from megatron.core.recovery_decision.compiler import compile_recovery_portfolio
from megatron.core.recovery_decision.precompile import FORMAT_VERSION
from recovery_decision_test_utils import (
    compiler_args,
    layout_two_replicas_tp2_small,
)


def _compile(layout, store_path=None):
    args = SimpleNamespace(**vars(compiler_args(layout.num_active_ranks)))
    args.recovery_coverage_cardinality = 1
    args.recovery_coverage_depth = 2
    if store_path is not None:
        args.recovery_precompile_store = str(store_path)
    runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))
    return compile_recovery_portfolio(
        args=args, runtime=runtime, source_layout=layout, return_artifacts=True
    )


def test_store_hit_serves_rows_bit_identical_to_the_direct_compile(tmp_path):
    layout_a = layout_two_replicas_tp2_small()
    layout_b = layout_two_replicas_tp2_small()
    store = tmp_path / "store.json"
    engine_cold, artifacts_cold = _compile(layout_a, store)
    assert artifacts_cold.certifier_stats, "the first compile must run (miss)"
    # The second compile with the same inputs is a HIT: the deterministic
    # segment is skipped (no certifier work) and the served decisions are the
    # direct compile's, bit for bit.
    engine_warm, artifacts_warm = _compile(layout_b, store)
    assert artifacts_warm.certifier_stats == {}
    assert set(engine_warm.decisions) == set(engine_cold.decisions)
    for identity, evaluation in engine_cold.decisions.items():
        served = engine_warm.decisions[identity]
        # The served skeleton's REALIZED layout must round-trip: the rank
        # binding is decision content, and comparing names or scores alone
        # would let a placeholder rebuild pass.
        assert served.skeleton.layout.to_dict() == evaluation.skeleton.layout.to_dict()
        assert served.skeleton.name == evaluation.skeleton.name
        assert served.skeleton.is_retire == evaluation.skeleton.is_retire
        if evaluation.skeleton.is_retire:
            assert served.skeleton.retired_replica_ids == evaluation.skeleton.retired_replica_ids
        assert repr(served.utility) == repr(evaluation.utility)
        assert repr(served.q_post) == repr(evaluation.q_post)
        assert repr(served.recovery_seconds) == repr(evaluation.recovery_seconds)
    assert engine_warm.covered_keys == engine_cold.covered_keys
    # Online behavior agrees with the direct compile on every context.
    for fault in ((0,), (1,), (2,), (3,)):
        assert engine_warm.evaluate(layout_b, list(fault)).skeleton.name == (
            engine_cold.evaluate(layout_a, list(fault)).skeleton.name
        )


def test_served_targets_never_reinclude_a_faulted_rank(tmp_path):
    # The store's rows carry the realized target layout. Rebuilding a
    # placeholder skeleton (ranks 0..N-1) would re-include the ranks the
    # fault removed — the served decision must name exactly the survivors.
    layout = layout_two_replicas_tp2_small()
    store = tmp_path / "store.json"
    engine_cold, _artifacts = _compile(layout, store)
    engine_warm, _warm = _compile(layout_two_replicas_tp2_small(), store)
    for identity, evaluation in engine_cold.decisions.items():
        failed = identity[1]
        assert not failed & set(evaluation.skeleton.layout.active_ranks)
        served = engine_warm.decisions[identity]
        assert sorted(served.skeleton.layout.active_ranks) == sorted(
            evaluation.skeleton.layout.active_ranks
        )
        assert not failed & set(served.skeleton.layout.active_ranks)


def test_version_drift_misses_and_rewrites(tmp_path):
    layout = layout_two_replicas_tp2_small()
    store_path = tmp_path / "store.json"
    _compile_with_table(layout, store_path, tmp_path, throughput_scale=1.25)
    document = json.loads(store_path.read_text(encoding="utf-8"))
    # A drift in an input that moves the compile product: the measurement
    # table's CONTENT (a sample throughput), not just its provenance.
    document["version"]["measurement"]["samples"][0]["measured_throughput"] = 99999.0
    store_path.write_text(json.dumps(document), encoding="utf-8")
    _engine, artifacts = _compile_with_table(layout, store_path, tmp_path, throughput_scale=1.25)
    assert artifacts.certifier_stats, "a version drift must recompile"
    # The rewrite left the version key describing the table this run
    # actually loaded — the mutated value is gone, not half-read.
    document = json.loads(store_path.read_text(encoding="utf-8"))
    assert document["version"]["measurement"] == json.loads(
        (tmp_path / "table.json").read_text(encoding="utf-8")
    )


def test_measurement_content_is_part_of_the_version_key(tmp_path):
    # The store's rows are priced by the residual table, so the table's
    # content — not its schema line — is part of the cache identity: a run
    # whose measurement moved must miss, recompile, and rewrite; only a run
    # under the SAME content hits, and then serves the direct compile's
    # decisions bit for bit.
    layout = layout_two_replicas_tp2_small()
    store_path = tmp_path / "store.json"
    _engine_cold, cold_artifacts = _compile_with_table(
        layout, store_path, tmp_path, throughput_scale=1.25
    )
    assert cold_artifacts.certifier_stats, "the first compile must run"
    _engine_warm, warm_artifacts = _compile_with_table(
        layout, store_path, tmp_path, throughput_scale=1.25
    )
    assert warm_artifacts.certifier_stats == {}, "the same content must hit"
    _drifted, drifted_artifacts = _compile_with_table(
        layout, store_path, tmp_path, throughput_scale=2.5
    )
    assert drifted_artifacts.certifier_stats, "a changed measurement must miss"
    direct, _direct_artifacts = _compile_with_table(
        layout, tmp_path / "unused-store.json", tmp_path, throughput_scale=2.5
    )
    assert set(_drifted.decisions) == set(direct.decisions)
    for identity, evaluation in direct.decisions.items():
        served = _drifted.decisions[identity]
        assert repr(served.skeleton.layout) == repr(evaluation.skeleton.layout)
        assert repr(served.utility) == repr(evaluation.utility)


def _compile_with_table(layout, store_path, tmp_path, throughput_scale):
    from megatron.core.recovery_decision.measurement import (
        MeasurementSample,
        MeasurementTable,
    )

    args = SimpleNamespace(**vars(compiler_args(layout.num_active_ranks)))
    args.recovery_coverage_cardinality = 1
    args.recovery_coverage_depth = 2
    args.recovery_precompile_store = str(store_path)
    bare_args = SimpleNamespace(**vars(args))
    bare_args.recovery_precompile_store = None
    runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))
    _, probe = compile_recovery_portfolio(
        args=bare_args, runtime=runtime, source_layout=layout, return_artifacts=True
    )
    representative = probe.representatives[0]
    table = MeasurementTable(
        samples=(
            MeasurementSample(
                template_id=representative.skeleton.template_id,
                placement=representative.static.descriptor,
                measured_throughput=representative.static.q_low * throughput_scale,
                low_fidelity_throughput=representative.static.q_low,
            ),
        ),
        source="precompile-test",
    )
    table_path = tmp_path / "table.json"
    table_path.write_text(json.dumps(table.to_document()), encoding="utf-8")
    args.recovery_measurement_table = str(table_path)
    return compile_recovery_portfolio(
        args=args, runtime=runtime, source_layout=layout, return_artifacts=True
    )


def test_corrupt_store_is_discarded_declaratively(tmp_path):
    layout = layout_two_replicas_tp2_small()
    store_path = tmp_path / "store.json"
    store_path.write_text("{not json", encoding="utf-8")
    _engine, artifacts = _compile(layout, store_path)
    assert artifacts.certifier_stats, "a corrupt store must recompile"
    # And the rebuild left a valid store behind.
    document = json.loads(store_path.read_text(encoding="utf-8"))
    assert document["format"] == FORMAT_VERSION


def test_old_certificate_format_is_rejected_by_name(tmp_path):
    # A format-4 store carries rows whose fields (stop_bound/gap_ub/epsilon/
    # frozen) this build no longer defines. Reading it field by field would
    # be a silent reinterpretation, so the format bump must reject it and
    # the compile must recompile and rewrite.
    layout = layout_two_replicas_tp2_small()
    store_path = tmp_path / "store.json"
    _compile(layout, store_path)
    document = json.loads(store_path.read_text(encoding="utf-8"))
    document["format"] = 4
    document["version"]["format"] = 4
    document["version"]["stop_rule"] = [0.0]
    store_path.write_text(json.dumps(document), encoding="utf-8")
    _engine, artifacts = _compile(layout, store_path)
    assert artifacts.certifier_stats, "an old-format store must recompile"
    document = json.loads(store_path.read_text(encoding="utf-8"))
    assert document["format"] == FORMAT_VERSION
    assert "stop_rule" not in document["version"]


def test_store_never_serves_a_measured_identity_without_its_table(tmp_path):
    # The measurement table is part of the version key: dropping it is a
    # different compile, so the store must miss rather than serve scores
    # priced by a table the current run did not load.
    layout = layout_two_replicas_tp2_small()
    store_path = tmp_path / "store.json"
    _compile(layout, store_path)

    args = SimpleNamespace(**vars(compiler_args(layout.num_active_ranks)))
    args.recovery_coverage_cardinality = 1
    args.recovery_coverage_depth = 2
    args.recovery_precompile_store = str(store_path)
    args.recovery_measurement_table = str(_write_table(tmp_path, layout))
    runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))
    _engine, artifacts = compile_recovery_portfolio(
        args=args, runtime=runtime, source_layout=layout, return_artifacts=True
    )
    assert artifacts.certifier_stats, "a different measurement table must miss"


def _write_table(tmp_path, layout):
    """A minimal valid measurement table (one OK sample) for the version-key pin."""

    from megatron.core.recovery_decision.measurement import (
        MeasurementSample,
        MeasurementTable,
    )

    args = SimpleNamespace(**vars(compiler_args(layout.num_active_ranks)))
    args.recovery_coverage_cardinality = 1
    args.recovery_coverage_depth = 2
    runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))
    _, warm = compile_recovery_portfolio(
        args=args, runtime=runtime, source_layout=layout, return_artifacts=True
    )
    representative = warm.representatives[0]
    table = MeasurementTable(
        samples=(
            MeasurementSample(
                template_id=representative.skeleton.template_id,
                placement=representative.static.descriptor,
                measured_throughput=representative.static.q_low * 1.25,
                low_fidelity_throughput=representative.static.q_low,
            ),
        ),
        source="precompile-test",
    )
    path = tmp_path / "table.json"
    path.write_text(json.dumps(table.to_document()), encoding="utf-8")
    return path
