# Copyright (c) 2026, Hygon Information Technology Co., Ltd.

"""Calibration driver: generate the manifest, run the jobs, freeze the results.

Usage (the launcher command is the operator's real training invocation):

    python -m hcu_megatron.features_manager.nonuniform.nonuniform_calibration_driver \
        --config <run-config.json> \
        --launcher '<torchrun ... pretrain_gpt_nu.py ...>' \
        --out <frozen-calibration.json>

``--config`` is a JSON document with the layout path, world size, coverage
settings, fault iteration, window sizes and the physical topology — i.e. the
inputs the preliminary compile needs. Every field the run fingerprint reads
must match the launcher's real invocation: ``fp16``/``bf16`` and
``sequence_parallel`` (the launcher's ``--fp16``/``--bf16``/
``--sequence-parallel``), ``model_dims`` (the real model dimensions,
``padded_vocab_size`` included), ``micro_batch_size``, ``seq_length``,
``global_batch_size`` and ``software_stack``. Compile-shaping settings
(``primitive_profile``, ``physical_topology``, ``fault_calibration``,
``weibull_k``/``weibull_eta``, ``representative_count``) are passed through
to every job launch. The driver then:

1. runs the ANALYTICAL preliminary compile (no measurement table) and derives
   the deterministic manifest from it;
2. writes one job spec and one single-fault YAML per item, launches the
   launcher once per item, and collects the record each job writes;
3. freezes every record into one calibration artifact, whose fingerprint ties
   it to this run configuration.

Step 2 launches real training jobs, so it is deliberately a separate,
resumable step: an item whose record matches the job spec written for it is
skipped, and the driver can be re-run after a failure without re-measuring
the whole manifest. A record left by a DIFFERENT configuration (its job spec
disagrees with the current one) is re-measured, never frozen.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

_LOGGER = logging.getLogger(__name__)


def _compile_analytically(config: dict):
    """Run the preliminary compile in-process, with no measurement table."""

    from megatron.core.nonuniform_parallel_layout import load_nonuniform_parallel_layout
    from megatron.core.recovery_decision.compiler import compile_recovery_portfolio

    layout = load_nonuniform_parallel_layout(config["layout_path"])
    args = _args_from_config(config)
    runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))
    engine, artifacts = compile_recovery_portfolio(
        args=args,
        runtime=runtime,
        source_layout=layout,
        return_artifacts=True,
    )
    return layout, args, engine, artifacts


def _args_from_config(config: dict) -> SimpleNamespace:
    """The driver-side mirror of the run configuration the jobs will launch with.

    ``RunFingerprint.from_args`` reads ``fp16`` and ``sequence_parallel``
    (plus the model dimensions, ``seq_length``/``micro_batch_size`` and
    ``recovery_software_stack``), so a config that cannot express them would
    mint job fingerprints no real ``--fp16``/``--sequence-parallel``
    invocation can ever match — every job would die at startup validation.
    """

    return SimpleNamespace(
        world_size=int(config["world_size"]),
        rank=0,
        local_rank=0,
        fp16=bool(config.get("fp16", False)),
        bf16=bool(config.get("bf16", False)),
        sequence_parallel=bool(config.get("sequence_parallel", False)),
        untie_embeddings_and_output_weights=bool(
            config.get("untie_embeddings_and_output_weights", False)
        ),
        recovery_physical_topology=config.get("physical_topology"),
        recovery_primitive_profile=config.get("primitive_profile", "none"),
        recovery_weibull_k=float(config.get("weibull_k", 1.0)),
        recovery_weibull_eta=float(config.get("weibull_eta", 3600.0)),
        recovery_representative_count=int(config.get("representative_count", 3)),
        recovery_coverage_cardinality=int(config.get("coverage_cardinality", 1)),
        recovery_coverage_depth=int(config.get("coverage_depth", 1)),
        recovery_measurement_table=None,
        recovery_fault_calibration=config.get("fault_calibration"),
        recovery_software_stack=config.get("software_stack", "unspecified"),
        recovery_precompile_store=None,
        recovery_session_store=config.get("session_store"),
        micro_batch_size=int(config.get("micro_batch_size", 1)),
        seq_length=int(config.get("seq_length", 1)),
        global_batch_size=int(config.get("global_batch_size", 0) or 0),
        **{
            key: value
            for key, value in config.get("model_dims", {}).items()
        },
    )


def _write_fault_table(path: Path, *, iteration: int, kill_ranks) -> Path:
    """One single-fault schedule: the item's fault, nothing else."""

    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            {
                "inject_faults": True,
                "faults": [
                    {
                        "iteration": iteration,
                        "kill_ranks": list(kill_ranks),
                        "inject_fault": True,
                        "fault_type": "crash",
                    }
                ],
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return path


def _launch(
    launcher: str,
    *,
    job_path: Path,
    fault_path: Path,
    extra: str,
    cardinality: int,
    passthrough: str = "",
) -> int:
    command = (
        f"{launcher} --recovery-engine=planner "
        f"--nonuniform-parallel-prototype-elastic-config {fault_path} "
        f"--recovery-calibration-job {job_path} "
        f"--recovery-coverage-depth 1 --recovery-coverage-cardinality {cardinality} "
        f"{passthrough} {extra}"
    )
    _LOGGER.info("launching calibration job: %s", command)
    return subprocess.call(command, shell=True)


def _collect_record(record_path: Path):
    """Return ``(record, path)`` for one item, or ``(None, None)``.

    The primary record is rank 0's. A heterogeneous layout can OOM on ANY
    rank, so each rank writes its own INFEASIBLE verdict in a rank-suffixed
    file next to the record path; the driver aggregates without depending
    on a collective across a faulted group. An INFEASIBLE verdict is a
    deterministic resource result and PRICES THE ITEM: it wins over a
    present OK primary record, so a rank that OOMed after rank 0 froze its
    windows can never be priced as healthy. Absent that, the primary (or
    the lowest failing rank's verdict) serves. A file that fails to parse
    (a truncated write from a killed launch) counts as absent: the freeze
    then reports the item missing instead of crashing, and a re-run without
    --freeze-only re-measures it.
    """

    from hcu_megatron.features_manager.nonuniform.nonuniform_calibration_job import read_record

    from megatron.core.recovery_decision.measurement import MeasurementOutcome

    candidates = [record_path] + sorted(
        record_path.parent.glob(f"{record_path.stem}.rank-*.json"),
        key=lambda path: int(path.stem.rsplit("-", 1)[1]),
    )
    parsed = []
    for candidate in candidates:
        if not candidate.exists():
            continue
        try:
            parsed.append((read_record(candidate), candidate))
        except (ValueError, KeyError, OSError) as error:
            _LOGGER.warning("record %s is unreadable (%s); treating as absent", candidate, error)
    for record, candidate in parsed:
        if record.outcome is MeasurementOutcome.INFEASIBLE:
            return record, candidate
    return parsed[0] if parsed else (None, None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="run-config JSON")
    parser.add_argument(
        "--launcher",
        required=True,
        help="training invocation to extend with the per-item calibration arguments",
    )
    parser.add_argument("--out", required=True, help="frozen calibration artifact to write")
    parser.add_argument("--work-dir", default=None, help="scratch directory for job specs")
    parser.add_argument("--extra-args", default="", help="extra arguments appended per launch")
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="print the manifest and exit (no jobs launched)",
    )
    parser.add_argument(
        "--freeze-only",
        action="store_true",
        help="collect existing records into the artifact, launching nothing",
    )
    options = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    config = json.loads(Path(options.config).read_text(encoding="utf-8"))
    work_dir = Path(options.work_dir or Path(options.out).parent / "calibration-jobs")
    work_dir.mkdir(parents=True, exist_ok=True)

    from hcu_megatron.features_manager.nonuniform.nonuniform_calibration_job import (
        CalibrationJob,
        load_job_spec,
        write_job_spec,
    )
    from hcu_megatron.features_manager.nonuniform.nonuniform_recovery_engine import (
        executor_fingerprint,
    )

    from megatron.core.recovery_decision.calibration import (
        DEFAULT_MAX_MEASUREMENTS,
        DEFAULT_MEASURE_STEPS,
        DEFAULT_REPEATS,
        DEFAULT_WARMUP_STEPS,
        FrozenCalibration,
        RunFingerprint,
        build_measurement_manifest,
        write_frozen_calibration,
    )
    from megatron.core.recovery_decision.physical_topology import PhysicalTopology

    layout, args, engine, _artifacts = _compile_analytically(config)
    fault_iteration = int(config["fault_iteration"])
    manifest = build_measurement_manifest(
        engine=engine,
        source_layout=layout,
        cardinality=int(config.get("coverage_cardinality", 1)),
        max_measurements=int(config.get("max_measurements", DEFAULT_MAX_MEASUREMENTS)),
    )
    if not manifest:
        _LOGGER.error("no measurable identity was decided by the preliminary compile")
        return 1
    _LOGGER.info("manifest: %d item(s)", len(manifest))
    for item in manifest:
        _LOGGER.info("  %s  fault=%s  action=%s", item.label, sorted(item.failed_ranks), item.action)

    topology = PhysicalTopology.from_args(args)
    fingerprint = RunFingerprint.from_args(
        args, topology, executor_version=executor_fingerprint()
    )
    # Compile-shaping settings the jobs must launch with: the manifest was
    # derived under them, and the jobs' startup compile must match or the
    # analytical baseline lookup diverges (or the fingerprint check fires).
    # Paths are interpolated into a shell string exactly like the job paths.
    passthrough_parts = []
    if config.get("primitive_profile"):
        passthrough_parts.append(f"--recovery-primitive-profile {config['primitive_profile']}")
    if config.get("physical_topology"):
        passthrough_parts.append(f"--recovery-physical-topology {config['physical_topology']}")
    if config.get("software_stack"):
        passthrough_parts.append(f"--recovery-software-stack {config['software_stack']}")
    if config.get("fault_calibration"):
        passthrough_parts.append(f"--recovery-fault-calibration {config['fault_calibration']}")
    passthrough_parts.append(f"--recovery-weibull-k {float(config.get('weibull_k', 1.0))}")
    passthrough_parts.append(f"--recovery-weibull-eta {float(config.get('weibull_eta', 3600.0))}")
    passthrough_parts.append(
        f"--recovery-representative-count {int(config.get('representative_count', 3))}"
    )
    if config.get("session_store"):
        # F4: the driver only PASSES the session store through — the
        # preliminary compile (here, in-process) and the production compile
        # (external, same path) share the session, and the production
        # compile's base-version/table matching drives the incremental
        # round automatically.
        passthrough_parts.append(f"--recovery-session-store {config['session_store']}")
    passthrough = " ".join(passthrough_parts)
    if options.manifest_only:
        # Pure print mode: the manifest is logged above and nothing is
        # written — rewriting job specs here would destroy the resume
        # identity a later run validates its records against.
        return 0

    jobs = []
    for index, item in enumerate(manifest):
        record_path = work_dir / f"record-{index:02d}-{item.action}.json"
        job_path = work_dir / f"job-{index:02d}-{item.action}.json"
        job = CalibrationJob(
            item=item,
            fault_iteration=fault_iteration,
            warmup_steps=int(config.get("warmup_steps", DEFAULT_WARMUP_STEPS)),
            measure_steps=int(config.get("measure_steps", DEFAULT_MEASURE_STEPS)),
            repeats=int(config.get("repeats", DEFAULT_REPEATS)),
            output_path=str(record_path),
            fingerprint=fingerprint,
        )
        # The spec on disk is the resume identity of a present record: read
        # the PREVIOUS spec before rewriting it with this run's, or the
        # comparison would be trivially true.
        try:
            previous_spec = load_job_spec(job_path) if job_path.exists() else None
        except (ValueError, KeyError, TypeError):
            previous_spec = None  # an unloadable spec cannot vouch for anything
        jobs.append((job, job_path, record_path))
        if options.freeze_only:
            # Freeze-only collects and validates; it never rewrites the
            # identity evidence it validates against. The spec the record
            # was produced under must equal THIS run's job (window sizes
            # ride in the spec, not the fingerprint): a record measured
            # under different windows must not freeze under this config.
            if previous_spec is not None and previous_spec != job:
                _LOGGER.error(
                    "  %s: freeze-only refuses the on-disk job spec (measured under a "
                    "different item/window/fingerprint); re-run without --freeze-only "
                    "to re-measure",
                    item.label,
                )
                return 1
            continue
        write_job_spec(job_path, job)
        fault_path = _write_fault_table(
            work_dir / f"fault-{index:02d}.yaml",
            iteration=fault_iteration,
            kill_ranks=sorted(item.failed_ranks),
        )
        if record_path.exists():
            # A present record is reusable only when it was produced by THIS
            # job spec: the spec pins the item identity, the window sizes
            # and the run fingerprint, so a work dir reused across model or
            # topology changes re-measures instead of freezing foreign data
            # under the current configuration.
            if previous_spec == job:
                _LOGGER.info("  %s: record matches its job spec, skipping", item.label)
                continue
            # A re-measure must not recycle the stale result: drop the
            # record and any per-rank failure files up front, so a failed
            # launch leaves nothing for the freeze to pick up.
            _LOGGER.warning("  %s: stale record/spec, re-measuring", item.label)
            for stale in work_dir.glob(f"{record_path.stem}*.json"):
                stale.unlink()
        started = time.time()
        code = _launch(
            options.launcher,
            job_path=job_path,
            fault_path=fault_path,
            extra=options.extra_args,
            cardinality=max(1, len(item.failed_ranks)),
            passthrough=passthrough,
        )
        _LOGGER.info(
            "  %s: launcher exited %d after %.1fs", item.label, code, time.time() - started
        )

    records = []
    missing = []
    for job, _job_path, record_path in jobs:
        record, record_source = _collect_record(record_path)
        if record is None:
            missing.append(job.item.label)
            continue
        if record.run_fingerprint != fingerprint:
            _LOGGER.error(
                "record %s was measured under a different run configuration:\n"
                "  record: %s\n  this run: %s",
                record_source,
                record.run_fingerprint.to_document() if record.run_fingerprint else None,
                fingerprint.to_document(),
            )
            return 1
        if record.item_label != job.item.label:
            _LOGGER.error(
                "record %s labels itself %r but this job is %r",
                record_source,
                record.item_label,
                job.item.label,
            )
            return 1
        records.append(record)
    if missing:
        _LOGGER.error("no record for %d item(s): %s", len(missing), missing)
        return 1

    frozen = FrozenCalibration(
        fingerprint=fingerprint,
        items=tuple(job.item for job, _job_path, _record_path in jobs),
        measurements=tuple(records),
        source=str(config.get("source", "dcu-calibration")),
    )
    write_frozen_calibration(options.out, frozen)
    _LOGGER.info(
        "frozen %d measurement(s) -> %s (measured=%d, incomplete=%s)",
        len(records),
        options.out,
        frozen.table().measured_count,
        not frozen.table().complete,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
