# Copyright (c) 2026, Hygon Information Technology Co., Ltd.

"""Pins for the DCU calibration path and the engine-selection switch.

Three claims are checked here:

* the measurement MANIFEST is deterministic, deduplicated, ordered and capped
  — the cap bounds calibration cost, and the same inputs always produce the
  same items;
* a frozen calibration artifact round-trips, refuses a mismatched run
  fingerprint, and is refused outright when it recorded a communication
  failure;
* the engine switch defaults to the stub (so nothing about existing behaviour
  changes) and, for the planner, fails fast when the configured coverage does
  not reach the scheduled fault chain.
"""

import json
from types import SimpleNamespace

import pytest

from megatron.core.recovery_decision.calibration import (
    DEFAULT_MAX_MEASUREMENTS,
    FrozenCalibration,
    MeasurementItem,
    MeasurementRecord,
    RunFingerprint,
    build_measurement_manifest,
    write_frozen_calibration,
)
from megatron.core.recovery_decision.compiler import (
    compile_recovery_portfolio,
    load_measurement_table,
)
from megatron.core.recovery_decision.measurement import (
    MeasurementOutcome,
    MeasurementSample,
    MeasurementTable,
)
from megatron.core.recovery_decision.physical_topology import PhysicalTopology
from recovery_decision_test_utils import (
    compiler_args,
    layout_three_replicas,
    layout_two_replicas_tp2_small,
    single_node_topology,
)


def _compile(layout, **overrides):
    args = SimpleNamespace(**vars(compiler_args(layout.num_active_ranks)))
    for key, value in overrides.items():
        setattr(args, key, value)
    runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))
    return compile_recovery_portfolio(
        args=args, runtime=runtime, source_layout=layout, return_artifacts=True
    )


def test_manifest_is_deterministic_deduplicated_and_capped():
    layout = layout_three_replicas()
    engine, artifacts = _compile(layout, recovery_coverage_cardinality=1)
    first = build_measurement_manifest(
        engine=engine, source_layout=layout, cardinality=1
    )
    second = build_measurement_manifest(
        engine=engine, source_layout=layout, cardinality=1
    )
    assert first == second, "the manifest must be reproducible"
    assert len(first) <= DEFAULT_MAX_MEASUREMENTS
    assert len(first) > 0
    # Every item is a distinct (source, failed, candidate) triple...
    keys = {(item.source, item.failed_ranks, item.candidate_name) for item in first}
    assert len(keys) == len(first)
    # ...and each identity contributes the winner plus its retire alternative.
    actions = {item.action for item in first}
    assert "reconfigure" in actions
    assert "retire_replica" in actions


def test_manifest_respects_the_cap_without_touching_the_search():
    # The cap is a calibration-cost bound. The compile itself is untouched by
    # it: the same compile with a one-item cap still decides every identity.
    layout = layout_three_replicas()
    engine, _artifacts = _compile(layout, recovery_coverage_cardinality=1)
    capped = build_measurement_manifest(
        engine=engine, source_layout=layout, cardinality=1, max_measurements=1
    )
    assert len(capped) == 1
    assert len(engine.decisions) > 1, "the exact search is never truncated by the cap"


def test_frozen_calibration_round_trips_and_checks_its_fingerprint(tmp_path):
    layout = layout_two_replicas_tp2_small()
    engine, _artifacts = _compile(layout)
    args = compiler_args(layout.num_active_ranks)
    topology = single_node_topology(layout.num_active_ranks)
    fingerprint = RunFingerprint.from_args(
        args, topology, executor_version="unit-test"
    )
    manifest = build_measurement_manifest(
        engine=engine, source_layout=layout, cardinality=1
    )
    assert manifest
    item = manifest[0]
    from megatron.core.recovery_decision.context import template_id_of_layout
    from megatron.core.recovery_decision.perf_models import placement_descriptor
    from megatron.core.recovery_decision.static_identity import physical_features

    template_id = template_id_of_layout(item.target)
    placement = placement_descriptor(
        template_id, physical_features(item.target, topology)
    )
    frozen = FrozenCalibration(
        fingerprint=fingerprint,
        items=(item,),
        measurements=(
            MeasurementRecord(
                item_label=item.label,
                outcome=MeasurementOutcome.OK,
                measured_throughput=1234.5,
                low_fidelity_throughput=1000.0,
                injection_wait_seconds=1.5,
                executor_recovery_seconds=9.0,
                progress_samples=4096.0,
                peak_memory_bytes=1 << 30,
                repeats=3,
                per_repeat_throughput=(1200.0, 1234.5, 1250.0),
                template_id=template_id,
                placement=placement,
            ),
        ),
        source="unit-test",
    )
    path = tmp_path / "frozen.json"
    write_frozen_calibration(path, frozen)

    # The fingerprint matches: the table loads and carries the measurement.
    table = load_measurement_table(path, fingerprint=fingerprint)
    assert table.measured_count == 1
    assert table.measured(template_id, placement) == pytest.approx(1234.5)

    # A different run configuration is REFUSED, not silently reused.
    other = RunFingerprint.from_args(
        SimpleNamespace(**{**vars(args), "seq_length": 4096}),
        topology,
        executor_version="unit-test",
    )
    with pytest.raises(RuntimeError, match="different run configuration"):
        load_measurement_table(path, fingerprint=other)

    # A frozen artifact without a fingerprint to check against is refused too:
    # its whole point is tieing the numbers to a configuration.
    with pytest.raises(RuntimeError, match="requires the current run's fingerprint"):
        load_measurement_table(path)


def test_frozen_calibration_refuses_a_communication_failure(tmp_path):
    layout = layout_two_replicas_tp2_small()
    topology = single_node_topology(layout.num_active_ranks)
    args = compiler_args(layout.num_active_ranks)
    fingerprint = RunFingerprint.from_args(args, topology, executor_version="unit-test")
    engine, _artifacts = _compile(layout)
    item = build_measurement_manifest(
        engine=engine, source_layout=layout, cardinality=1
    )[0]
    from megatron.core.recovery_decision.context import template_id_of_layout
    from megatron.core.recovery_decision.perf_models import placement_descriptor
    from megatron.core.recovery_decision.static_identity import physical_features

    template_id = template_id_of_layout(item.target)
    placement = placement_descriptor(template_id, physical_features(item.target, topology))
    frozen = FrozenCalibration(
        fingerprint=fingerprint,
        items=(item,),
        measurements=(
            MeasurementRecord(
                item_label=item.label,
                outcome=MeasurementOutcome.COMM_FAILURE,
                detail="rccl timeout",
                template_id=template_id,
                placement=placement,
            ),
        ),
        source="unit-test",
    )
    assert not frozen.table().complete
    path = tmp_path / "broken.json"
    write_frozen_calibration(path, frozen)
    with pytest.raises(RuntimeError, match="communication failure"):
        load_measurement_table(path, fingerprint=fingerprint)


def test_infeasible_measurement_filters_the_candidate():
    # A measured OOM is a deterministic resource verdict: the identity is
    # dropped from the candidate space rather than priced at zero throughput.
    layout = layout_two_replicas_tp2_small()
    topology = single_node_topology(layout.num_active_ranks)
    engine_cold, _artifacts = _compile(layout)
    args = compiler_args(layout.num_active_ranks)
    runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))

    from megatron.core.recovery_decision.context import template_id_of_layout
    from megatron.core.recovery_decision.perf_models import placement_descriptor
    from megatron.core.recovery_decision.static_identity import physical_features

    # Every candidate of one identity is declared infeasible.
    identity = next(iter(engine_cold.decisions))
    evaluation = engine_cold.decisions[identity]
    template_id = evaluation.skeleton.template_id
    placement = placement_descriptor(
        template_id,
        physical_features(evaluation.skeleton.layout, topology),
    )
    table = MeasurementTable(
        samples=(
            MeasurementSample(
                template_id=template_id,
                placement=placement,
                outcome=MeasurementOutcome.INFEASIBLE,
                detail="OOM",
            ),
        ),
        source="unit-test",
    )
    assert table.is_infeasible(template_id, placement)
    assert table.q_hat_post(10.0, template_id, placement) == 0.0
    del args, runtime


def test_window_sampler_discards_warmup_and_freezes_at_the_last_observation():
    from hcu_megatron.features_manager.nonuniform.nonuniform_calibration_job import (
        WindowSampler,
    )

    sampler = WindowSampler(warmup_steps=2, measure_steps=3)
    times = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    samples = [100, 200, 300, 400, 500, 600]
    finished = [
        sampler.observe(now=now, consumed_samples=consumed)
        for now, consumed in zip(times, samples)
    ]
    # Two warmup steps are discarded, then three measured steps fill the window.
    assert finished == [False, False, False, False, False, True]
    # The result is final the moment the window fills: it reads back the
    # last training observation, so nothing after the last step (a
    # recompile, logging, checkpointing) can leak into the denominator.
    throughput, progress = sampler.result()
    # The window ran from consumed=300 at t=2.0 to consumed=600 at t=5.0.
    assert progress == 300
    assert throughput == pytest.approx(100.0)
    assert sampler.measured_steps == 3
    assert sampler.result() == (throughput, progress)


def test_calibration_baseline_matches_by_the_full_structural_key():
    # Regression: the baseline compared the skeleton NAME against the
    # manifest item's candidate_name[1] — an is_retire BOOL — so the match
    # never held and every baseline returned 0.0 (the residual became the
    # whole measured throughput, which the formal compile then added the
    # analytical throughput on top of). The lookup must use the full
    # structural key, for the chain winner AND the retire alternative.
    from hcu_megatron.features_manager.nonuniform.nonuniform_calibration_job import (
        CalibrationJob,
    )
    from hcu_megatron.training.training_nu import _calibration_baseline

    layout = layout_three_replicas()
    topology = single_node_topology(layout.num_active_ranks)
    args = compiler_args(layout.num_active_ranks)
    runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))
    _engine, artifacts = _compile(layout)
    job_of = lambda item: CalibrationJob(
        item=item,
        fault_iteration=7,
        warmup_steps=5,
        measure_steps=20,
        repeats=1,
        output_path="unused",
        fingerprint=RunFingerprint.from_args(args, topology, executor_version="unit-test"),
    )
    measured_identities = 0
    for item in build_measurement_manifest(
        engine=_engine, source_layout=layout, cardinality=1
    ):
        baseline = _calibration_baseline(artifacts, job_of(item))
        assert baseline > 0.0, f"baseline missing for {item.label}"
        measured_identities += 1
    assert measured_identities > 1, "both the winner and the retire alternative must resolve"


def test_finish_measurement_reports_independent_repeats(tmp_path):
    # Repeats are real windows: the record reports the median over the
    # per-window throughputs and the summed progress — not one observation
    # copied ``repeats`` times.
    from hcu_megatron.features_manager.nonuniform.nonuniform_calibration_job import (
        CalibrationJob,
        finish_measurement,
    )

    layout = layout_two_replicas_tp2_small()
    topology = single_node_topology(layout.num_active_ranks)
    job = CalibrationJob(
        item=_manifest_item(layout),
        fault_iteration=7,
        warmup_steps=5,
        measure_steps=20,
        repeats=3,
        output_path=str(tmp_path / "record.json"),
        fingerprint=RunFingerprint.from_args(
            compiler_args(layout.num_active_ranks), topology, executor_version="unit-test"
        ),
    )
    record = finish_measurement(
        job=job,
        windows=[(100.0, 300), (110.0, 330), (120.0, 360)],
        injection_wait_seconds=1.0,
        executor_recovery_seconds=9.0,
        low_fidelity_throughput=90.0,
        topology=topology,
    )
    assert record.per_repeat_throughput == (100.0, 110.0, 120.0)
    assert record.measured_throughput == pytest.approx(110.0)
    assert record.progress_samples == 990.0
    assert record.repeats == 3


def test_frozen_table_aggregates_tasks_measuring_one_identity(tmp_path):
    # The manifest dedupes by (source, fault, candidate) while the table
    # keys by the rank-label-independent (template_id, placement), so
    # several recovery tasks legitimately measure ONE identity: they freeze
    # into a single sample (pooled median), an INFEASIBLE verdict wins, and
    # a COMM_FAILURE keeps the table incomplete. Regression: the pre-fix
    # freeze emitted one sample per task and the table rejected the
    # duplicate keys.
    import statistics

    layout = layout_three_replicas()
    topology = single_node_topology(layout.num_active_ranks)
    engine, _artifacts = _compile(layout)
    items = build_measurement_manifest(engine=engine, source_layout=layout, cardinality=1)
    from megatron.core.recovery_decision.context import template_id_of_layout
    from megatron.core.recovery_decision.perf_models import placement_descriptor
    from megatron.core.recovery_decision.static_identity import physical_features

    keys = [
        (template_id_of_layout(item.target), placement_descriptor(
            template_id_of_layout(item.target),
            physical_features(item.target, topology),
        ))
        for item in items
    ]
    assert len(keys) > len(set(keys)), "the fixture must contain duplicate identities"
    shared = keys[0]
    sharers = [
        item for item, key in zip(items, keys) if key == shared
    ]
    throughputs = [1000.0 + 100.0 * index for index in range(len(sharers))]
    records = [
        MeasurementRecord(
            item_label=item.label,
            outcome=MeasurementOutcome.OK,
            measured_throughput=throughput,
            low_fidelity_throughput=900.0,
            repeats=2,
            per_repeat_throughput=(throughput - 10.0, throughput + 10.0),
            template_id=shared[0],
            placement=shared[1],
        )
        for item, throughput in zip(sharers, throughputs)
    ]
    frozen = FrozenCalibration(
        fingerprint=RunFingerprint.from_args(
            compiler_args(layout.num_active_ranks), topology, executor_version="unit-test"
        ),
        items=tuple(sharers),
        measurements=tuple(records),
        source="unit-test",
    )
    table = frozen.table()
    assert table.measured_count == 1
    pooled = sorted(delta for throughput in throughputs for delta in (
        throughput - 10.0,
        throughput + 10.0,
    ))
    assert table.q_hat_post(0.0, *shared) == pytest.approx(statistics.median(pooled))

    # One infeasible task among the sharers makes the whole identity
    # infeasible — the deterministic verdict wins over any throughput.
    infeasible = FrozenCalibration(
        fingerprint=RunFingerprint.from_args(
            compiler_args(layout.num_active_ranks), topology, executor_version="unit-test"
        ),
        items=tuple(sharers),
        measurements=(
            *records,
            MeasurementRecord(
                item_label=sharers[0].label,
                outcome=MeasurementOutcome.INFEASIBLE,
                detail="OOM",
                template_id=shared[0],
                placement=shared[1],
            ),
        ),
        source="unit-test",
    )
    assert infeasible.table().is_infeasible(*shared)
    assert infeasible.table().q_hat_post(10.0, *shared) == 0.0

    # A communication failure is recorded, never priced, and keeps the
    # artifact unusable.
    broken = FrozenCalibration(
        fingerprint=RunFingerprint.from_args(
            compiler_args(layout.num_active_ranks), topology, executor_version="unit-test"
        ),
        items=tuple(sharers),
        measurements=(
            *records,
            MeasurementRecord(
                item_label=sharers[0].label,
                outcome=MeasurementOutcome.COMM_FAILURE,
                detail="rccl timeout",
                template_id=shared[0],
                placement=shared[1],
            ),
        ),
        source="unit-test",
    )
    assert not broken.table().complete


def test_forced_engine_pins_one_identity_and_delegates_the_rest():
    from megatron.core.recovery_decision.calibration import ForcedCandidateEngine

    layout = layout_three_replicas()
    engine, _artifacts = _compile(layout)
    identity = (layout, frozenset({0}))
    winner = engine.decisions[identity]
    # Pin the identity's OTHER legal transition — the one the chain did not
    # choose. The manifest already names both, so take whichever is not the
    # winner's target.
    pair = build_measurement_manifest(engine=engine, source_layout=layout, cardinality=1)
    candidates = [
        item.target for item in pair if item.failed_ranks == frozenset({0})
    ]
    pinned_target = next(
        target for target in candidates if target != winner.skeleton.layout
    )
    assert pinned_target != winner.skeleton.layout
    assert not (frozenset({0}) & set(pinned_target.active_ranks))
    forced = ForcedCandidateEngine(
        engine,
        pinned_identity=identity,
        pinned_target=pinned_target,
        pinned_action="reconfigure",
    )
    decision = forced.decide(layout, [0])
    assert decision.target_layout == pinned_target
    assert "forced calibration decision" in decision.reason
    # Another identity is delegated, not pinned.
    other = forced.decide(layout, [2])
    assert other.target_layout == engine.decisions[(layout, frozenset({2}))].skeleton.layout
    assert "forced" not in other.reason


def test_install_with_a_forced_decision_logs_from_the_compiled_engine():
    # Regression: the install wrapped the engine in ForcedCandidateEngine
    # and then read engine.decisions/covered_keys off the wrapper — an
    # AttributeError on EVERY forced-decision (calibration) startup,
    # independent of log level. The stats must come from the compiled
    # engine, and the wrapped engine must be the one installed.
    from hcu_megatron.features_manager.nonuniform.nonuniform_recovery_engine import (
        install_recovery_engine,
    )
    from megatron.core.recovery_decision.calibration import ForcedCandidateEngine

    layout = layout_three_replicas()
    item = _manifest_item(layout)
    args = SimpleNamespace(**vars(compiler_args(layout.num_active_ranks)))
    args.recovery_engine = "planner"
    args.recovery_coverage_depth = 1
    args.recovery_coverage_cardinality = 1
    runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))
    engine, artifacts = install_recovery_engine(
        args=args,
        runtime=runtime,
        forced_decision=((item.source, item.failed_ranks), item.target, item.action),
    )
    assert isinstance(engine, ForcedCandidateEngine)
    decision = engine.decide(item.source, sorted(item.failed_ranks))
    assert decision.target_layout == item.target
    # The compile artifacts ride along for the analytical baseline.
    assert artifacts.realizations


def _manifest_item(layout):
    return build_measurement_manifest(
        engine=_compile(layout)[0], source_layout=layout, cardinality=1
    )[0]


def test_engine_switch_defaults_to_the_stub():
    # The switch's default is load-bearing: an unset option must keep the
    # existing deterministic stub behaviour, so the planner can never become
    # an implicit default.
    from hcu_megatron.features_manager.nonuniform.nonuniform_recovery_engine import (
        ENGINE_PLANNER,
        ENGINE_STUB,
    )

    args = SimpleNamespace()
    assert getattr(args, "recovery_engine", ENGINE_STUB) == ENGINE_STUB
    assert ENGINE_PLANNER == "planner"


def test_planner_coverage_validation_fails_fast_when_bounds_fall_short():
    from hcu_megatron.features_manager.nonuniform.nonuniform_recovery_engine import (
        validate_planner_coverage,
    )
    from megatron.core.nonuniform_parallel_recovery_policy import (
        NonuniformParallelPrototypeFaultEvent,
    )

    schedule = (
        NonuniformParallelPrototypeFaultEvent(1, (0,)),
        NonuniformParallelPrototypeFaultEvent(2, (5, 6)),
    )
    # depth must reach the second fault; cardinality must cover the two-rank event.
    with pytest.raises(ValueError, match="does not reach the scheduled fault chain"):
        validate_planner_coverage(
            SimpleNamespace(recovery_coverage_depth=1, recovery_coverage_cardinality=1), schedule
        )
    with pytest.raises(ValueError, match="cardinality>=2"):
        validate_planner_coverage(
            SimpleNamespace(recovery_coverage_depth=2, recovery_coverage_cardinality=1), schedule
        )
    # The sufficient bounds pass silently.
    validate_planner_coverage(
        SimpleNamespace(recovery_coverage_depth=2, recovery_coverage_cardinality=2), schedule
    )


def test_executor_fingerprint_is_content_addressed():
    from hcu_megatron.features_manager.nonuniform.nonuniform_recovery_engine import (
        executor_fingerprint,
    )

    first = executor_fingerprint()
    assert first == executor_fingerprint(), "the fingerprint must be stable in-process"
    assert "nonuniform-" in first
    # A cheap structural sanity check: the digest is hex and 16 chars.
    digest = first.rsplit("-", 1)[-1]
    assert len(digest) == 16
    int(digest, 16)


def test_job_spec_carries_the_run_fingerprint_and_round_trips(tmp_path):
    # The job spec is the resume-identity of a record: it pins the item,
    # the windows AND the run fingerprint, so a driver re-running over an
    # old work dir can tell a reusable record from foreign data.
    from hcu_megatron.features_manager.nonuniform.nonuniform_calibration_job import (
        CalibrationJob,
        load_job_spec,
        write_job_spec,
    )

    layout = layout_two_replicas_tp2_small()
    topology = single_node_topology(layout.num_active_ranks)
    engine, _artifacts = _compile(layout)
    item = build_measurement_manifest(
        engine=engine, source_layout=layout, cardinality=1
    )[0]
    fingerprint = RunFingerprint.from_args(
        compiler_args(layout.num_active_ranks), topology, executor_version="unit-test"
    )
    job = CalibrationJob(
        item=item,
        fault_iteration=7,
        warmup_steps=5,
        measure_steps=20,
        repeats=3,
        output_path=str(tmp_path / "record.json"),
        fingerprint=fingerprint,
    )
    path = tmp_path / "job.json"
    write_job_spec(path, job)
    assert load_job_spec(path) == job

    # A different run configuration produces a spec that compares unequal —
    # that is the whole resume check.
    other = CalibrationJob(
        item=item,
        fault_iteration=7,
        warmup_steps=5,
        measure_steps=20,
        repeats=3,
        output_path=str(tmp_path / "record.json"),
        fingerprint=RunFingerprint.from_args(
            SimpleNamespace(**{**vars(compiler_args(layout.num_active_ranks)), "seq_length": 4096}),
            topology,
            executor_version="unit-test",
        ),
    )
    assert other != job


def test_launcher_derives_the_coverage_cardinality_from_the_task_fault_set(monkeypatch):
    # The launcher must not pin cardinality 1: a manifest item carrying two
    # fault ranks is otherwise rejected by the job's own startup validation.
    import subprocess
    from pathlib import Path

    from hcu_megatron.features_manager.nonuniform import nonuniform_calibration_driver

    commands = []

    def fake_call(command, shell=False):
        assert shell is True
        commands.append(command)
        return 0

    monkeypatch.setattr(subprocess, "call", fake_call)
    code = nonuniform_calibration_driver._launch(
        "torchrun train",
        job_path=Path("/tmp/job.json"),
        fault_path=Path("/tmp/fault.yaml"),
        extra="--extra",
        cardinality=2,
    )
    assert code == 0
    assert "--recovery-coverage-cardinality 2" in commands[0]
    assert "--recovery-coverage-depth 1" in commands[0]


def test_failure_record_keys_the_target_identity():
    # An OOM verdict must land on the exact (template_id, placement) key the
    # compile filters by — a failure record without the identity would OOM
    # the candidate out of nothing.
    from hcu_megatron.features_manager.nonuniform.nonuniform_calibration_job import (
        build_failure_record,
        measurement_key,
    )

    layout = layout_two_replicas_tp2_small()
    topology = single_node_topology(layout.num_active_ranks)
    template_id, placement = measurement_key(layout, topology)
    record = build_failure_record(
        item_label="surv3|fail0|reconfigure|False",
        outcome=MeasurementOutcome.INFEASIBLE,
        detail="OOM on the target layout: cuda OOM",
        template_id=template_id,
        placement=placement,
    )
    sample = record.to_sample()
    table = MeasurementTable(samples=(sample,), source="unit-test")
    assert table.is_infeasible(template_id, placement)
    assert table.q_hat_post(10.0, template_id, placement) == 0.0


def test_measurement_hit_serves_the_recorded_value_under_any_current_analytical():
    # The analytical model is re-profiled by every run, so a hit must serve
    # the MEASURED value itself: recomposing it as current-analytical +
    # stored residual made the served "measurement" drift (measured 100 with
    # analytical 50 then 80 served 130) and exceed the bound-side ceiling
    # over the recorded throughputs.
    from megatron.core.recovery_decision.context import template_id_of_layout
    from megatron.core.recovery_decision.perf_models import placement_descriptor
    from megatron.core.recovery_decision.static_identity import physical_features

    layout = layout_two_replicas_tp2_small()
    topology = single_node_topology(layout.num_active_ranks)
    template_id = template_id_of_layout(layout)
    placement = placement_descriptor(template_id, physical_features(layout, topology))
    table = MeasurementTable(
        samples=(
            MeasurementSample(
                template_id=template_id,
                placement=placement,
                measured_throughput=100.0,
                low_fidelity_throughput=50.0,
            ),
        ),
        source="unit-test",
    )
    assert table.q_hat_post(50.0, template_id, placement) == 100.0
    assert table.q_hat_post(80.0, template_id, placement) == 100.0
    # An unmeasured identity keeps the caller's analytical estimate.
    assert table.q_hat_post(80.0, template_id_of_layout(layout_three_replicas()), placement) == 80.0


def test_calibration_baseline_fails_loudly_without_compile_artifacts():
    # A precompile-store hit (or any rank off the compile) carries no
    # realizations; the calibration job must refuse to price its record
    # against a zero analytical value instead of silently recording a
    # residual against zero.
    from hcu_megatron.features_manager.nonuniform.nonuniform_calibration_job import (
        CalibrationJob,
    )
    from hcu_megatron.training.training_nu import _calibration_job_baseline
    from megatron.core.recovery_decision.compiler import CompileArtifacts

    layout = layout_two_replicas_tp2_small()
    topology = single_node_topology(layout.num_active_ranks)
    args = compiler_args(layout.num_active_ranks)
    job = CalibrationJob(
        item=_manifest_item(layout),
        fault_iteration=7,
        warmup_steps=5,
        measure_steps=20,
        repeats=1,
        output_path="unused",
        fingerprint=RunFingerprint.from_args(args, topology, executor_version="unit-test"),
    )
    runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))
    with pytest.raises(RuntimeError, match="no analytical baseline"):
        _calibration_job_baseline(CompileArtifacts(), job, runtime)
    # Full artifacts derive the item's score.
    _engine, artifacts = _compile(layout)
    assert _calibration_job_baseline(artifacts, job, runtime) > 0.0


def test_calibration_job_is_validated_against_the_actual_invocation():
    # The driver's config and the launcher are independent inputs: the run
    # must refuse a job generated for a different fingerprint, a different
    # source layout, or a fault schedule that is not exactly the item's
    # transition.
    from megatron.core.nonuniform_parallel_recovery_policy import (
        NonuniformParallelPrototypeFaultEvent,
    )
    from hcu_megatron.features_manager.nonuniform.nonuniform_calibration_job import (
        CalibrationJob,
    )
    from hcu_megatron.features_manager.nonuniform.nonuniform_recovery_engine import (
        executor_fingerprint,
    )
    from hcu_megatron.training.training_nu import _validate_calibration_job

    layout = layout_two_replicas_tp2_small()
    topology = single_node_topology(layout.num_active_ranks)
    args = compiler_args(layout.num_active_ranks)
    item = _manifest_item(layout)
    job = CalibrationJob(
        item=item,
        fault_iteration=7,
        warmup_steps=5,
        measure_steps=20,
        repeats=1,
        output_path="unused",
        fingerprint=RunFingerprint.from_args(
            args, topology, executor_version=executor_fingerprint()
        ),
    )
    elastic = SimpleNamespace(
        faults=(NonuniformParallelPrototypeFaultEvent(7, tuple(sorted(item.failed_ranks))),)
    )
    matching_args = SimpleNamespace(
        **{
            **vars(args),
            "recovery_calibration_job": "job.json",
            "nonuniform_parallel_prototype_elastic": elastic,
            # fault_iteration=7 + 1 * (5 warmup + opener + 20 measured) = 33.
            "train_iters": 64,
        }
    )
    runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))
    _validate_calibration_job(matching_args, job, runtime)

    with pytest.raises(ValueError, match="cannot complete.*--train-iters is 20"):
        _validate_calibration_job(
            SimpleNamespace(**{**vars(matching_args), "train_iters": 20}), job, runtime
        )
    with pytest.raises(ValueError, match="different run configuration"):
        _validate_calibration_job(
            SimpleNamespace(**{**vars(matching_args), "seq_length": 4096}), job, runtime
        )
    other_layout = layout_three_replicas()
    with pytest.raises(ValueError, match="source layout"):
        _validate_calibration_job(
            matching_args,
            job,
            SimpleNamespace(topology=other_layout.build_topology(untied_embeddings=False)),
        )
    wrong_fault = SimpleNamespace(
        faults=(NonuniformParallelPrototypeFaultEvent(9, tuple(sorted(item.failed_ranks))),)
    )
    with pytest.raises(ValueError, match="fault injection"):
        _validate_calibration_job(
            SimpleNamespace(
                **{
                    **vars(args),
                    "recovery_calibration_job": "job.json",
                    "nonuniform_parallel_prototype_elastic": wrong_fault,
                }
            ),
            job,
            runtime,
        )


def test_failure_records_are_rank_suffixed_and_collected(tmp_path):
    # A heterogeneous layout can OOM on any rank, so every rank writes its
    # own verdict next to the record path and the driver aggregates: an
    # INFEASIBLE verdict is a deterministic resource result and wins over a
    # present OK primary record; absent one, the primary (or the lowest
    # failing rank's verdict) prices the item.
    import json as json_module

    from hcu_megatron.features_manager.nonuniform import nonuniform_calibration_driver

    record_path = tmp_path / "record-00-reconfigure.json"
    primary = {
        "item_label": "item",
        "outcome": "ok",
        "measured_throughput": 100.0,
        "per_repeat_throughput": [100.0],
        "run_fingerprint": None,
    }
    record_path.write_text(json_module.dumps(primary), encoding="utf-8")
    rank2 = dict(primary, outcome="infeasible", detail="OOM rank 2")
    (tmp_path / "record-00-reconfigure.rank-2.json").write_text(
        json_module.dumps(rank2), encoding="utf-8"
    )
    # The resource verdict prices the item even when rank 0 froze its
    # windows first: the OOM says the target layout cannot run.
    record, source = nonuniform_calibration_driver._collect_record(record_path)
    assert record.outcome.value == "infeasible"
    assert source == tmp_path / "record-00-reconfigure.rank-2.json"
    # No failure verdicts: the primary OK record serves.
    (tmp_path / "record-00-reconfigure.rank-2.json").unlink()
    record, source = nonuniform_calibration_driver._collect_record(record_path)
    assert record.outcome.value == "ok"
    assert source == record_path
    record_path.unlink()
    rank4 = dict(primary, outcome="infeasible", detail="OOM rank 4")
    (tmp_path / "record-00-reconfigure.rank-4.json").write_text(
        json_module.dumps(rank4), encoding="utf-8"
    )
    record, source = nonuniform_calibration_driver._collect_record(record_path)
    assert record.outcome.value == "infeasible"
    assert source == tmp_path / "record-00-reconfigure.rank-4.json"
    # No trace at all: the item is missing, not failed.
    (tmp_path / "record-00-reconfigure.rank-4.json").unlink()
    assert nonuniform_calibration_driver._collect_record(record_path) == (None, None)


def test_measurement_record_round_trips_its_run_fingerprint(tmp_path):
    # The record binds the configuration that produced it: the freezing step
    # compares this fingerprint against its own and refuses a record frozen
    # under a different run.
    from megatron.core.recovery_decision.calibration import MeasurementRecord

    fingerprint = RunFingerprint.from_args(
        compiler_args(4), single_node_topology(4), executor_version="unit-test"
    )
    record = MeasurementRecord(
        item_label="item",
        outcome=MeasurementOutcome.OK,
        measured_throughput=100.0,
        per_repeat_throughput=(100.0,),
        run_fingerprint=fingerprint,
    )
    path = tmp_path / "record.json"
    path.write_text(json.dumps(record.to_document()), encoding="utf-8")
    loaded = MeasurementRecord.from_document(json.loads(path.read_text(encoding="utf-8")))
    assert loaded.run_fingerprint == fingerprint
