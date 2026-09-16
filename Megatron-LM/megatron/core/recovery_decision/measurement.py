# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The frozen measured-throughput table and its residual lookup.

The post-recovery throughput a decision is scored on is the ANALYTICAL model
(``perf_models.q_low_fidelity``), corrected by a measured residual: an exact
``(template_id, placement_descriptor)`` measurement serves the OBSERVED
value, everything else falls back to the analytical estimate. The observed
value is served EXACTLY — never recomposed from the current run's analytical
estimate plus a stored difference — because the analytical model is
re-profiled by every run: a recomposition would let the served "measurement"
drift with each re-profile and exceed the bound-side ceiling over the
recorded throughputs. This module is the frozen side of that contract — the
table an independent calibration job produces and formal training reads,
never a live probe.

Units are uniform: every throughput is EFFECTIVE TRAINING SAMPLES PER SECOND.
The analytical model returns iterations per second, so the caller scales it by
the layout's samples-per-iteration before it is keyed here; retirement changes
how many samples an iteration carries, so the measured value and the
analytical estimate it is reported next to must count the same thing.

Two outcome classes are recorded separately, because they license different
responses (plan §3):

* ``INFEASIBLE`` — OOM or an illegal layout: a DETERMINISTIC resource verdict.
  Such an identity is filtered out of the candidate space on the same version,
  so the compile never serves a candidate that cannot run.
* ``COMM_FAILURE`` — a communication or executor failure. It is NOT a
  low-throughput sample and it is NOT a deterministic verdict: recording it as
  either would silently bias the search. Its presence invalidates the table as
  an acceptance artifact (``MeasurementTable.complete`` is False), and the
  compile refuses it.

An unmeasured candidate keeps the analytical estimate; that is a declaration,
not a measurement, and it never blocks the compile.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType
from typing import Any, Iterable, Mapping

from megatron.core.recovery_decision.context import TemplateID
from megatron.core.recovery_decision.perf_models import PlacementDescriptor
from megatron.core.recovery_decision.physical_topology import LinkClass

SCHEMA_VERSION = 1


class MeasurementOutcome(str, Enum):
    """How one measured recovery transition ended."""

    OK = "ok"
    INFEASIBLE = "infeasible"
    COMM_FAILURE = "comm_failure"


@dataclass(frozen=True)
class MeasurementSample:
    """One measured recovery transition's throughput face.

    ``measured_throughput`` is the median effective training samples per
    second of the TARGET layout; ``low_fidelity_throughput`` is the analytical
    estimate for the same identity, so ``residual`` is the model correction.
    ``outcome`` defaults to OK — a sample that exists at all was measured —
    and a non-OK sample must not carry a throughput. It trails the throughput
    fields so the common OK sample reads as
    ``(template_id, placement, measured, analytical)``.
    """

    template_id: TemplateID
    placement: PlacementDescriptor
    measured_throughput: float = 0.0
    low_fidelity_throughput: float = 0.0
    repeats: int = 1
    detail: str = ""
    outcome: MeasurementOutcome = MeasurementOutcome.OK

    def __post_init__(self) -> None:
        if not isinstance(self.outcome, MeasurementOutcome):
            object.__setattr__(self, "outcome", MeasurementOutcome(self.outcome))
        for name in ("measured_throughput", "low_fidelity_throughput"):
            value = float(getattr(self, name))
            if value != value or value in (float("inf"), float("-inf")):
                raise ValueError(f"measurement {name} must be finite, got {value!r}")
            if value < 0.0:
                raise ValueError(f"measurement {name} must be non-negative, got {value!r}")
        if self.repeats < 1:
            raise ValueError("measurement repeats must be at least 1")
        if self.outcome is not MeasurementOutcome.OK and self.measured_throughput > 0.0:
            raise ValueError(
                f"a {self.outcome.value} measurement must not carry a throughput "
                f"(got {self.measured_throughput!r}); failures are never low-throughput samples"
            )

    @property
    def residual(self) -> float:
        """The measured minus analytical throughput (0.0 for a non-OK sample)."""

        if self.outcome is not MeasurementOutcome.OK:
            return 0.0
        return self.measured_throughput - self.low_fidelity_throughput


@dataclass(frozen=True)
class MeasurementTable:
    """The frozen measurement table: exact-match measured values plus infeasible keys.

    ``samples`` is the canonical storage (one entry per measured identity);
    ``measured_index`` and ``infeasible`` are derived in ``__post_init__``.
    ``source`` names the calibration artifact for provenance and is part of
    the compile's version key, so a table measured elsewhere never silently
    prices a different run.
    """

    samples: tuple[MeasurementSample, ...] = ()
    source: str = ""
    schema_version: int = SCHEMA_VERSION
    measured_index: Mapping[tuple[TemplateID, PlacementDescriptor], float] = field(
        default=None, init=False, repr=False, compare=False
    )
    infeasible: frozenset[tuple[TemplateID, PlacementDescriptor]] = field(
        default=frozenset(), init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"measurement table schema {self.schema_version!r} is not the current "
                f"schema {SCHEMA_VERSION}; re-run the calibration job"
            )
        index: dict[tuple[TemplateID, PlacementDescriptor], float] = {}
        infeasible: set[tuple[TemplateID, PlacementDescriptor]] = set()
        for sample in self.samples:
            key = (sample.template_id, sample.placement)
            if sample.outcome is MeasurementOutcome.INFEASIBLE:
                infeasible.add(key)
            elif sample.outcome is MeasurementOutcome.COMM_FAILURE:
                # Recorded, never priced: a communication failure is an
                # environment verdict, not a property of the candidate.
                continue
            else:
                if key in index:
                    raise ValueError(
                        f"measurement table carries two samples for one identity: {key!r}"
                    )
                index[key] = sample.measured_throughput
        object.__setattr__(self, "measured_index", MappingProxyType(index))
        object.__setattr__(self, "infeasible", frozenset(infeasible))

    @property
    def complete(self) -> bool:
        """False when a communication failure makes this table unusable as evidence.

        A comm failure says the measurement environment was broken, not that
        the candidate is bad; pricing it would bias the search and accepting
        it would launder a broken run into an acceptance artifact.
        """

        return not any(
            sample.outcome is MeasurementOutcome.COMM_FAILURE for sample in self.samples
        )

    @property
    def measured_count(self) -> int:
        return len(self.measured_index)

    def measured(
        self, template_id: TemplateID, placement: PlacementDescriptor
    ) -> float | None:
        """The measured throughput for an exact identity; ``None`` when unmeasured."""

        return self.measured_index.get((template_id, placement))

    def is_infeasible(self, template_id: TemplateID, placement: PlacementDescriptor) -> bool:
        """Whether a deterministic resource verdict excludes this identity."""

        return (template_id, placement) in self.infeasible

    def q_hat_post(
        self, q_low: float, template_id: TemplateID, placement: PlacementDescriptor
    ) -> float:
        """The post-recovery throughput: the measured value on a hit, else the analytical estimate.

        The hit serves the MEASURED value exactly. Recomposing it from the
        caller's analytical estimate and a stored difference would make the
        served "measurement" move with every run's re-profiled primitives —
        and exceed the bound-side ceiling over the recorded throughputs.
        """

        if self.is_infeasible(template_id, placement):
            return 0.0
        measured = self.measured(template_id, placement)
        return q_low if measured is None else measured

    # -- the frozen artifact ---------------------------------------------------

    def to_document(self) -> dict[str, Any]:
        """Serialize to the calibration job's JSON payload."""

        return {
            "schema_version": self.schema_version,
            "source": self.source,
            "samples": [
                {
                    "template_id": _template_id_json(sample.template_id),
                    "placement": _placement_json(sample.placement),
                    "outcome": sample.outcome.value,
                    "measured_throughput": sample.measured_throughput,
                    "low_fidelity_throughput": sample.low_fidelity_throughput,
                    "repeats": sample.repeats,
                    "detail": sample.detail,
                }
                for sample in self.samples
            ],
        }

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> "MeasurementTable":
        """Rebuild from a calibration artifact, rejecting any other schema."""

        schema = document.get("schema_version")
        if schema != SCHEMA_VERSION:
            raise ValueError(
                f"measurement table document schema {schema!r} is not the current "
                f"schema {SCHEMA_VERSION}; re-run the calibration job"
            )
        raw_samples = document.get("samples")
        if not isinstance(raw_samples, list):
            raise ValueError("measurement table document must carry a samples list")
        samples = []
        for index, raw in enumerate(raw_samples):
            try:
                samples.append(
                    MeasurementSample(
                        template_id=_template_id_of_json(raw["template_id"]),
                        placement=_placement_of_json(raw["placement"]),
                        outcome=MeasurementOutcome(raw["outcome"]),
                        measured_throughput=float(raw.get("measured_throughput", 0.0)),
                        low_fidelity_throughput=float(raw.get("low_fidelity_throughput", 0.0)),
                        repeats=int(raw.get("repeats", 1)),
                        detail=str(raw.get("detail", "")),
                    )
                )
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"measurement table samples[{index}] is invalid: {error}") from error
        return cls(samples=tuple(samples), source=str(document.get("source", "")))

    def with_samples(self, samples: Iterable[MeasurementSample]) -> "MeasurementTable":
        """A copy carrying a different sample tuple (same provenance)."""

        return replace(self, samples=tuple(samples))


def _template_id_json(template_id: TemplateID) -> list:
    return [
        [num_microbatches, [list(stage) for stage in stages]]
        for num_microbatches, stages in template_id.replicas
    ]


def _template_id_of_json(raw: Any) -> TemplateID:
    return TemplateID(
        replicas=tuple(
            (int(num_microbatches), tuple(tuple(int(v) for v in stage) for stage in stages))
            for num_microbatches, stages in raw
        )
    )


def _placement_json(placement: PlacementDescriptor) -> dict:
    return {
        "template_id": _template_id_json(placement.template_id),
        "tp_links": [int(link) for link in placement.tp_links],
        "pp_links": [int(link) for link in placement.pp_links],
        "node_occupancy": [int(value) for value in placement.node_occupancy],
    }


def _placement_of_json(raw: Any) -> PlacementDescriptor:
    return PlacementDescriptor(
        template_id=_template_id_of_json(raw["template_id"]),
        tp_links=tuple(LinkClass(int(link)) for link in raw["tp_links"]),
        pp_links=tuple(LinkClass(int(link)) for link in raw["pp_links"]),
        node_occupancy=tuple(int(value) for value in raw["node_occupancy"]),
    )


__all__ = [
    "SCHEMA_VERSION",
    "MeasurementOutcome",
    "MeasurementSample",
    "MeasurementTable",
]
