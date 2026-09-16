# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import json
from types import SimpleNamespace

import pytest

from megatron.core.recovery_decision.compiler import compile_recovery_portfolio
from recovery_decision_test_utils import (
    compiler_args,
    layout_two_replicas_tp2_small,
)


def _args(world_size, **overrides):
    args = SimpleNamespace(**vars(compiler_args(world_size)))
    args.recovery_coverage_cardinality = 2
    args.recovery_coverage_depth = 1
    args.recovery_representative_count = 3
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def _runtime(layout, *, hook=None):
    runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))
    if hook is not None:
        # The measurement hook returns a single scalar throughput; the residual
        # axis is recovered by ``measurement calibration`` pairing it with each
        # representative's cached ``q_low``.
        runtime.profile_recovery_layout = hook
    return runtime


def test_frozen_measurement_table_prices_the_compile(tmp_path):
    # The DCU design replaces the in-process sparse ΔQ calibration with a
    # table an independent job froze: the compile LOADS it and never probes
    # for throughput. A table measured on the same identity must reach the
    # served scores, and its provenance must ride the version key.
    layout = layout_two_replicas_tp2_small()
    runtime = _runtime(layout)
    args = _args(4)
    _, warm = compile_recovery_portfolio(
        args=args, runtime=runtime, source_layout=layout, return_artifacts=True
    )

    # Build a table from the compile's own representatives, priced +50%.
    from megatron.core.recovery_decision.measurement import (
        MeasurementOutcome,
        MeasurementSample,
        MeasurementTable,
    )

    samples = tuple(
        MeasurementSample(
            template_id=rep.skeleton.template_id,
            placement=rep.static.descriptor,
            measured_throughput=rep.static.q_low * 1.5,
            low_fidelity_throughput=rep.static.q_low,
        )
        for rep in warm.representatives
    )
    assert samples, "the fixture must produce distance-0 representatives"
    path = tmp_path / "table.json"
    path.write_text(
        json.dumps(MeasurementTable(samples=samples, source="unit-test").to_document()),
        encoding="utf-8",
    )

    engine, artifacts = compile_recovery_portfolio(
        args=_args(4, recovery_measurement_table=str(path)),
        runtime=runtime,
        source_layout=layout,
        return_artifacts=True,
    )
    assert artifacts.measurement.measured_count == len(samples)
    assert artifacts.measurement.source == "unit-test"
    # A measured identity serves its MEASURED throughput exactly: the
    # residual telescopes to ``q_low + (measured - q_low) == measured``.
    measured_by_key = {
        (rep.skeleton.template_id, rep.static.descriptor): rep.static.q_low * 1.5
        for rep in warm.representatives
    }
    checked = 0
    for evaluation in engine.decisions.values():
        for (template_id, _descriptor), measured in measured_by_key.items():
            if evaluation.skeleton.template_id != template_id:
                continue
            # Same template and same placement: the descriptor is rebuilt
            # from the served skeleton, so compare through q_post's identity
            # for the winners the table actually covers.
            if abs(evaluation.q_post - measured) < 1e-9:
                checked += 1
    assert checked > 0, "at least one served decision must carry its measured throughput"


def test_communication_failure_table_is_refused(tmp_path):
    # A comm failure describes a broken measurement environment: accepting
    # the table would launder a failed run into the decision store.
    from megatron.core.recovery_decision.compiler import load_measurement_table
    from megatron.core.recovery_decision.measurement import (
        MeasurementOutcome,
        MeasurementSample,
        MeasurementTable,
    )

    layout = layout_two_replicas_tp2_small()
    runtime = _runtime(layout)
    _, warm = compile_recovery_portfolio(
        args=_args(4), runtime=runtime, source_layout=layout, return_artifacts=True
    )
    rep = warm.representatives[0]
    table = MeasurementTable(
        samples=(
            MeasurementSample(
                template_id=rep.skeleton.template_id,
                placement=rep.static.descriptor,
                outcome=MeasurementOutcome.COMM_FAILURE,
                detail="rccl timeout",
            ),
        ),
        source="unit-test",
    )
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(table.to_document()), encoding="utf-8")
    with pytest.raises(RuntimeError, match="communication failure"):
        load_measurement_table(path)

def test_compile_places_once_per_materialized_entry_and_never_online(monkeypatch):
    # place() runs exactly once per materialized (record, candidate) pair —
    # every entry flows through one insertion pipeline via
    # placement.realize_candidate and is never re-placed — and the store
    # assembly never places at all (a re-place would push the count above
    # the recorded entries). The count equals the materialized entry total
    # by construction (not a pinned old constant: the merged gate also
    # skips the quota-full data-lost placements nobody observes).
    import megatron.core.recovery_decision.placement as placement_module

    layout = layout_two_replicas_tp2_small()
    real_place = placement_module.place
    counts = {"place": 0}

    def counting_place(*args, **kwargs):
        counts["place"] += 1
        return real_place(*args, **kwargs)

    monkeypatch.setattr(placement_module, "place", counting_place)
    engine, artifacts = compile_recovery_portfolio(
        args=_args(4, recovery_full_layout_profile="sparse"),
        runtime=_runtime(layout, hook=lambda _layout: 10.0),
        source_layout=layout,
        return_artifacts=True,
    )
    entries = sum(len(record.entries) for record in artifacts.realizations)
    assert entries > 0
    assert counts["place"] == entries


def test_sparse_off_leaves_the_residual_store_empty():
    layout = layout_two_replicas_tp2_small()
    engine, artifacts = compile_recovery_portfolio(
        args=_args(4), runtime=_runtime(layout), source_layout=layout, return_artifacts=True
    )
    assert artifacts.measurement.samples == ()


def test_compile_clears_all_module_caches_on_success():
    # compile_recovery_portfolio's finally clears every module-level
    # memoization the compile populated: the unbounded layout-keyed
    # _optimal_patterns (the actual leak — one n8l8 compile leaves ~70k
    # layout-keyed entries resident for the process lifetime) plus the six
    # bounded integer-grid memos, cleared for cross-recompile
    # predictability.
    from megatron.core.recovery_decision.placement import _optimal_patterns
    from megatron.core.recovery_decision.shape_rank import _block_size, _groups, shape_count
    from megatron.core.recovery_decision.shape_space import (
        _profile_dims_reachable,
        any_dims_ok_shape,
    )
    from megatron.core.recovery_decision.skeleton_library import reconfigure_skeleton

    layout = layout_two_replicas_tp2_small()
    compile_recovery_portfolio(args=_args(4), runtime=_runtime(layout), source_layout=layout)
    caches = (
        _optimal_patterns,
        reconfigure_skeleton,
        _profile_dims_reachable,
        any_dims_ok_shape,
        _groups,
        _block_size,
        shape_count,
    )
    assert all(cache.cache_info().currsize == 0 for cache in caches)


def test_compile_clears_all_module_caches_on_failure(monkeypatch):
    # The clear rides a finally, so an induced mid-compile failure must not
    # strand the populated memos either.
    import megatron.core.recovery_decision.compiler as compiler_module
    from megatron.core.recovery_decision.placement import _optimal_patterns

    def _boom(*_args, **_kwargs):
        raise RuntimeError("induced compile failure")

    monkeypatch.setattr(compiler_module, "expand_chain", _boom)
    layout = layout_two_replicas_tp2_small()
    try:
        compile_recovery_portfolio(args=_args(4), runtime=_runtime(layout), source_layout=layout)
        raised = False
    except RuntimeError as error:
        raised = "induced compile failure" in str(error)
    assert raised
    assert _optimal_patterns.cache_info().currsize == 0


def test_online_paths_rebuild_caches_on_demand_after_clear():
    # The clear is semantically neutral: the online path re-enters
    # enumerate_skeletons / place on the next unseen realization, and both
    # recompute from scratch through the cleared memos.
    from megatron.core.recovery_decision.physical_topology import PhysicalTopology
    from megatron.core.recovery_decision.placement import place, prepare_placement_context
    from megatron.core.recovery_decision.skeleton_library import enumerate_skeletons

    layout = layout_two_replicas_tp2_small()
    compile_recovery_portfolio(args=_args(4), runtime=_runtime(layout), source_layout=layout)
    topology = PhysicalTopology.from_args(_args(4))
    candidate = enumerate_skeletons(layout, [0])[0]
    surviving = tuple(rank for rank in layout.active_ranks if rank != 0)
    placement = place(prepare_placement_context(layout, surviving, topology), candidate)
    assert len(placement) == candidate.layout.num_active_ranks
    assert set(placement) <= set(surviving)


def test_build_recovery_profile_overlays_fault_injection_calibration(tmp_path):
    import json

    from megatron.core.recovery_decision.compiler import build_recovery_profile
    from megatron.core.recovery_decision.physical_topology import LinkClass, PhysicalTopology

    layout = layout_two_replicas_tp2_small()
    args = _args(layout.num_active_ranks)
    topology = PhysicalTopology.from_args(args)
    runtime = _runtime(layout)
    plain = build_recovery_profile(args, runtime, topology)
    document = {
        "source": "unit test",
        "communicator_seconds": 1.5,
        "warmup_seconds": 0.5,
        "migration_bandwidth_by_link": {"INTRA_NODE": 16.0e9},
    }
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    args.recovery_fault_calibration = str(path)
    calibrated = build_recovery_profile(args, runtime, topology)
    assert calibrated.communicator_seconds == 1.5
    assert calibrated.warmup_seconds == 0.5
    assert calibrated.migration_bandwidth_by_link[LinkClass.INTRA_NODE] == 16.0e9
    # Without the flag the probe-derived heuristics survive untouched
    # (default path bit-identical: no overlay, no read of the attribute).
    assert plain.communicator_seconds != 1.5


def test_infeasible_table_terminates_and_never_serves_the_dropped_identity(tmp_path):
    # A measurement table's INFEASIBLE verdict drops the candidate at
    # materialization. The certifier's walk cursor must advance past the
    # dropped shape exactly once: without the rejected-key latch, the
    # strongest absent shape was re-served forever (the compile rank spun
    # while every other rank waited on the broadcast). The compile must
    # terminate, and the served argmax must never be a dropped identity —
    # an infeasible key prices q_post at 0.0, so any served evaluation
    # carries q_post > 0.0.
    import megatron.core.recovery_decision.search as search_module
    from megatron.core.recovery_decision.measurement import (
        MeasurementOutcome,
        MeasurementSample,
        MeasurementTable,
    )

    layout = layout_two_replicas_tp2_small()
    runtime = _runtime(layout)
    _, warm = compile_recovery_portfolio(
        args=_args(4), runtime=runtime, source_layout=layout, return_artifacts=True
    )
    identities = [
        (rep.skeleton.template_id, rep.static.descriptor) for rep in warm.representatives
    ]
    assert identities, "the fixture must produce distance-0 representatives"
    # Drop the identities the table knows — exactly the shapes the walk
    # would otherwise keep re-serving as strongest absent.
    samples = tuple(
        MeasurementSample(
            template_id=template_id,
            placement=placement,
            outcome=MeasurementOutcome.INFEASIBLE,
            detail="OOM on the target layout: unit-test verdict",
        )
        for template_id, placement in identities
    )
    path = tmp_path / "infeasible.json"
    path.write_text(json.dumps(MeasurementTable(samples=samples, source="unit-test").to_document()))

    # A regression to the pre-latch behaviour hangs the compile; the trip
    # counter converts that hang into a loud failure.
    real_strongest = search_module.Certifier.strongest_absent
    trips = {"count": 0}

    def counting_strongest(self, record):
        trips["count"] += 1
        if trips["count"] > 10_000:
            raise RuntimeError(
                "certifier walk did not terminate: the strongest absent shape is "
                "being re-served (infeasible-drop latch regressed)"
            )
        return real_strongest(self, record)

    search_module.Certifier.strongest_absent = counting_strongest
    try:
        engine, _artifacts = compile_recovery_portfolio(
            args=_args(4, recovery_measurement_table=str(path)),
            runtime=runtime,
            source_layout=layout,
            return_artifacts=True,
        )
    finally:
        search_module.Certifier.strongest_absent = real_strongest
    assert trips["count"] < 10_000, "the walk must terminate"
    assert engine.decisions, "the compile must still serve decisions"
    for evaluation in engine.decisions.values():
        assert evaluation.q_post > 0.0, (
            "an infeasible (dropped) identity was served: "
            f"{evaluation.skeleton.name} prices at q_post=0"
        )


def test_bare_table_is_refused_when_a_fingerprint_is_supplied(tmp_path):
    # A bare table carries no run-identity evidence: priced keys are bare
    # (template, placement) pairs, so a table frozen under a DIFFERENT model
    # or topology would silently serve wrong measured throughputs on any
    # coinciding identity. The production compile always supplies its
    # fingerprint, and under a fingerprint only the frozen-calibration form
    # (whose fingerprint must match) is accepted.
    from megatron.core.recovery_decision.compiler import load_measurement_table
    from megatron.core.recovery_decision.measurement import (
        MeasurementSample,
        MeasurementTable,
    )

    layout = layout_two_replicas_tp2_small()
    _, warm = compile_recovery_portfolio(
        args=_args(4), runtime=_runtime(layout), source_layout=layout, return_artifacts=True
    )
    rep = warm.representatives[0]
    table = MeasurementTable(
        samples=(
            MeasurementSample(
                template_id=rep.skeleton.template_id,
                placement=rep.static.descriptor,
                measured_throughput=rep.static.q_low,
                low_fidelity_throughput=rep.static.q_low,
            ),
        ),
        source="unit-test",
    )
    path = tmp_path / "bare.json"
    path.write_text(json.dumps(table.to_document()))
    load_measurement_table(path)  # the explicit test seam: caller vouches
    import pytest

    with pytest.raises(RuntimeError, match="bare table"):
        load_measurement_table(path, fingerprint=object())
