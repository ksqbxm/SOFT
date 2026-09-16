# Copyright (c) 2026, Hygon Information Technology Co., Ltd.

"""The calibration measurement job: one isolated real recovery transition.

Each manifest item is measured in its OWN job, because a measurement must not
inherit the previous item's rebuilt world, migrated state or warmed allocator.
A job establishes the source layout, trains normally, triggers exactly one
fault, executes exactly one pinned recovery transition through the test-only
forced-decision entry, then measures ``repeats`` independent windows of
steady-state training on the TARGET layout before exiting.

What the job records, and why each field is separate (plan §3):

* ``injection_wait_seconds`` — how long the fault injection itself took. This
  is NOT a recovery cost; folding it into one number would credit the executor
  for time it did not spend.
* ``executor_recovery_seconds`` — what the executor actually spent recovering
  (destroy-and-rebuild, group rebuild, state transfer, the recovery step,
  background cleanup). On DCU that is a destroy-rebuild path with split group
  creation, so a shrunken-communicator platform's constants do not transfer.
* ``progress_samples`` — the EFFECTIVE training progress produced during the
  window, in samples. It is what makes the equivalent-interruption credit
  correct: progress already made is never deducted twice.
* ``measured_throughput`` — median over repeats of effective training SAMPLES
  per second on the target layout.
* ``peak_memory_bytes`` and ``outcome`` — an OOM or illegal layout is a
  deterministic resource verdict that filters the candidate; a communication
  failure invalidates the artifact.

The window is decided by the job spec (plan defaults: 5 warmup steps, 20
measured steps, 3 repeats).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout
from megatron.core.recovery_decision.calibration import (
    MeasurementItem,
    MeasurementRecord,
    RunFingerprint,
)
from megatron.core.recovery_decision.measurement import MeasurementOutcome

_LOGGER = logging.getLogger(__name__)

JOB_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class CalibrationJob:
    """One manifest item's isolated measurement job.

    ``fault_iteration`` is when the fault fires; each repeat runs its own
    measurement window on the target layout — ``warmup_steps`` discarded,
    then ``measure_steps`` measured iterations — and the job's record
    reports the median across the windows.

    ``fingerprint`` is the run configuration the job was generated for: a
    resumed driver reuses an existing record only when the job spec on disk
    equals the current one, so a record measured under a different model,
    topology or window can never be frozen into a new artifact.
    """

    item: MeasurementItem
    fault_iteration: int
    warmup_steps: int
    measure_steps: int
    repeats: int
    output_path: str
    fingerprint: RunFingerprint
    schema_version: int = JOB_SCHEMA_VERSION

    @property
    def identity(self) -> tuple[NonuniformParallelLayout, frozenset[int]]:
        return (self.item.source, self.item.failed_ranks)

    def forced_decision(self):
        """The triple the forced-decision entry pins."""

        return (self.identity, self.item.target, self.item.action)

    def to_document(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "item": self.item.to_document(),
            "fault_iteration": self.fault_iteration,
            "warmup_steps": self.warmup_steps,
            "measure_steps": self.measure_steps,
            "repeats": self.repeats,
            "output_path": self.output_path,
            "fingerprint": self.fingerprint.to_document(),
        }

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> "CalibrationJob":
        from megatron.core.recovery_decision.calibration import _item_of_document

        schema = document.get("schema_version")
        if schema != JOB_SCHEMA_VERSION:
            raise ValueError(
                f"calibration job schema {schema!r} is not the current schema "
                f"{JOB_SCHEMA_VERSION}; regenerate the manifest"
            )
        job = cls(
            item=_item_of_document(document["item"]),
            fault_iteration=int(document["fault_iteration"]),
            warmup_steps=int(document["warmup_steps"]),
            measure_steps=int(document["measure_steps"]),
            repeats=int(document["repeats"]),
            output_path=str(document["output_path"]),
            fingerprint=RunFingerprint.from_document(document["fingerprint"]),
        )
        # A degenerate window is not a measurement: measure_steps=0 freezes an
        # OK record with throughput 0.0, which the compile then prices as an
        # exact measured value — killing the candidate with no signal.
        if job.warmup_steps < 0:
            raise ValueError(f"calibration job warmup_steps must be >= 0, got {job.warmup_steps}")
        if job.measure_steps < 1:
            raise ValueError(
                f"calibration job measure_steps must be >= 1, got {job.measure_steps}"
            )
        if job.repeats < 1:
            raise ValueError(f"calibration job repeats must be >= 1, got {job.repeats}")
        if job.fault_iteration < 0:
            raise ValueError(
                f"calibration job fault_iteration must be >= 0, got {job.fault_iteration}"
            )
        return job


@dataclass(frozen=True)
class ItemMeasurementSpec:
    """The run configuration one item's job must be launched with.

    Emitted by the calibration driver so the launcher does not have to
    reconstruct the fault table, the coverage bounds or the pinned fault
    iteration: those are the driver's outputs.
    """

    label: str
    fault_iteration: int
    kill_ranks: tuple[int, ...]
    warmup_steps: int
    measure_steps: int
    repeats: int


def load_job_spec(path: str | Path) -> CalibrationJob:
    return CalibrationJob.from_document(json.loads(Path(path).read_text(encoding="utf-8")))


def _atomic_write_text(target: Path, text: str) -> None:
    """Write through a temp file + rename, so a crash never leaves a truncated
    JSON that a later resume or freeze would have to treat as evidence."""

    import os
    import tempfile

    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=str(target.parent), prefix=target.name, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(temp, target)
    except BaseException:
        try:
            os.unlink(temp)
        except OSError:
            pass
        raise


def write_job_spec(path: str | Path, job: CalibrationJob) -> None:
    _atomic_write_text(
        Path(path),
        json.dumps(job.to_document(), indent=1, sort_keys=True) + "\n",
    )


class WindowSampler:
    """Accumulate one measurement window's throughput and progress.

    Deliberately fed by the training loop's own counters rather than
    re-deriving samples: ``consumed_train_samples`` is what the run really
    trained on, and reading anything else would report a number the training
    did not produce. The window freezes at its LAST observed training
    iteration — ``result`` reads back the stored observation, never the
    current clock — so anything between the last training step and the
    record (recompiles, logging, checkpointing) cannot leak into the
    denominator.
    """

    def __init__(self, *, warmup_steps: int, measure_steps: int) -> None:
        self.warmup_steps = warmup_steps
        self.measure_steps = measure_steps
        self.warmup_remaining = warmup_steps
        self.measured_steps = 0
        self._window_start_time: float | None = None
        self._window_start_samples: int | None = None
        self._last_time: float | None = None
        self._last_samples: int | None = None

    def observe(self, *, now: float, consumed_samples: int) -> bool:
        """Feed one completed iteration; True when the window is full."""

        if self.warmup_remaining > 0:
            self.warmup_remaining -= 1
            return False
        if self._window_start_time is None:
            self._window_start_time = now
            self._window_start_samples = consumed_samples
            self._last_time = now
            self._last_samples = consumed_samples
            return self.measure_steps <= 0
        self._last_time = now
        self._last_samples = consumed_samples
        self.measured_steps += 1
        return self.measured_steps >= self.measure_steps

    def result(self) -> tuple[float, int]:
        """Return ``(throughput_samples_per_second, progress_samples)``.

        The window's progress is the samples the run actually consumed across
        it; the throughput divides exactly that by the window's wall clock,
        so the two faces are consistent by construction. The window end is
        the last ``observe`` call, so the number is final the moment the
        window fills.
        """

        if self._window_start_time is None or self._last_samples is None:
            return 0.0, 0
        elapsed = max(0.0, self._last_time - self._window_start_time)
        progress = max(0, self._last_samples - self._window_start_samples)
        throughput = progress / elapsed if elapsed > 0.0 and progress > 0 else 0.0
        return throughput, progress


def build_record(
    *,
    item_label: str,
    template_id: Any,
    placement: Any,
    throughputs: list[float],
    low_fidelity_throughput: float,
    injection_wait_seconds: float,
    executor_recovery_seconds: float,
    progress_samples: float,
    peak_memory_bytes: int,
    repeats: int,
    run_fingerprint: RunFingerprint,
    detail: str = "",
) -> MeasurementRecord:
    """Freeze one item's repeat set into a record (median reported).

    Exceptions are the caller's to classify: only a real measurement reaches
    here, so a failed run must be recorded through the explicit outcome path
    instead of being smuggled in as a low-throughput sample. The record binds
    the run fingerprint it was produced under — the freezing step refuses any
    record whose fingerprint differs from its own configuration.
    """

    import statistics

    finite = sorted(value for value in throughputs if value > 0.0)
    measured = statistics.median(finite) if finite else 0.0
    return MeasurementRecord(
        item_label=item_label,
        outcome=MeasurementOutcome.OK,
        measured_throughput=measured,
        low_fidelity_throughput=low_fidelity_throughput,
        injection_wait_seconds=injection_wait_seconds,
        executor_recovery_seconds=executor_recovery_seconds,
        progress_samples=progress_samples,
        peak_memory_bytes=peak_memory_bytes,
        repeats=repeats,
        per_repeat_throughput=tuple(throughputs),
        detail=detail,
        template_id=template_id,
        placement=placement,
        run_fingerprint=run_fingerprint,
    )


def build_failure_record(
    *,
    item_label: str,
    outcome: MeasurementOutcome,
    detail: str,
    template_id: Any = None,
    placement: Any = None,
    run_fingerprint: RunFingerprint | None = None,
) -> MeasurementRecord:
    """Freeze a non-OK outcome. The outcome decides how the compile reacts."""

    if outcome is MeasurementOutcome.OK:
        raise ValueError("a failure record must carry a non-OK outcome")
    return MeasurementRecord(
        item_label=item_label,
        outcome=outcome,
        detail=detail,
        template_id=template_id,
        placement=placement,
        run_fingerprint=run_fingerprint,
    )


def write_record(path: str | Path, record: MeasurementRecord) -> None:
    _atomic_write_text(
        Path(path),
        json.dumps(record.to_document(), indent=1, sort_keys=True) + "\n",
    )


def read_record(path: str | Path) -> MeasurementRecord:
    return MeasurementRecord.from_document(json.loads(Path(path).read_text(encoding="utf-8")))


def finish_measurement(
    *,
    job: "CalibrationJob",
    windows: list[tuple[float, int]],
    injection_wait_seconds: float,
    executor_recovery_seconds: float,
    low_fidelity_throughput: float,
    topology: Any,
    peak_memory_bytes: int = 0,
) -> MeasurementRecord:
    """Close the job's windows and freeze its record.

    ``windows`` holds one ``(throughput, progress)`` pair per repeat, each
    from its own independent :class:`WindowSampler` window, so the reported
    median is a median of real repeated measurements. The analytical
    baseline is supplied by the caller — the item's score in the startup
    compile, which for a calibration job is the table-free analytical
    compile — because only the compile knows it; the record then carries the
    measured value and the model value side by side, which is what makes the
    residual — and the bound's raise-only ceiling over every measured
    value — well defined.
    """

    template_id, placement = measurement_key(job.item.target, topology)
    return build_record(
        item_label=job.item.label,
        template_id=template_id,
        placement=placement,
        throughputs=[throughput for throughput, _progress in windows],
        low_fidelity_throughput=low_fidelity_throughput,
        injection_wait_seconds=injection_wait_seconds,
        executor_recovery_seconds=executor_recovery_seconds,
        progress_samples=float(sum(progress for _throughput, progress in windows)),
        peak_memory_bytes=peak_memory_bytes,
        repeats=job.repeats,
        run_fingerprint=job.fingerprint,
        detail=(
            f"fault_iteration={job.fault_iteration} warmup={job.warmup_steps} "
            f"measure={job.measure_steps}"
        ),
    )


def measurement_key(layout: NonuniformParallelLayout, topology):
    """The measurement identity ``(template_id, placement)`` of one realized layout.

    ``placement_descriptor`` reads only the sorted TP/PP link classes and the
    node occupancy, all of which are properties of the realized layout and the
    topology — not of the source ownership index — so projecting the target
    layout directly yields the same key the compile will look up. Failure
    records key their identity the same way, so an OOM verdict filters the
    exact candidate that OOMed.
    """

    from megatron.core.recovery_decision.context import template_id_of_layout
    from megatron.core.recovery_decision.perf_models import placement_descriptor
    from megatron.core.recovery_decision.static_identity import physical_features

    template_id = template_id_of_layout(layout)
    return template_id, placement_descriptor(
        template_id, physical_features(layout, topology)
    )


__all__ = [
    "JOB_SCHEMA_VERSION",
    "CalibrationJob",
    "ItemMeasurementSpec",
    "WindowSampler",
    "build_failure_record",
    "build_record",
    "finish_measurement",
    "load_job_spec",
    "measurement_key",
    "read_record",
    "write_job_spec",
    "write_record",
]
