# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Real-candidate calibration: manifest, isolated measurement, freeze.

The plan's calibration contract (DCU port, first round):

1. A measurement MANIFEST is derived deterministically from the source layout
   and one analytical-model-driven preliminary compile: the initial layout,
   the distance-0 representative candidates, the feasible retire schemes, and
   the winners of the preliminary decision chain. Items are deduplicated and
   emitted in a stable order, capped at ``DEFAULT_MAX_MEASUREMENTS`` recovery
   transitions. The cap bounds CALIBRATION COST ONLY — the final exact search
   is never truncated to it.
2. Each item is measured in an ISOLATED JOB: the job establishes the source
   layout, runs real training steps, then executes exactly that recovery
   transition through the test-only forced-decision entry
   (:class:`ForcedCandidateEngine`). Warmup and measurement windows and the
   repeat count are the plan's defaults (5 warmup steps, 20 measured steps, 3
   repeats, median reported).
3. The results are FROZEN, and the full chain is recompiled with the frozen
   table. A new winner creates a new context that must itself be expanded —
   that is the compile's own BFS, not this module's business. Candidates
   outside the measured set keep the analytical estimate, marked as such
   rather than silently passed off as measured.

What is recorded, per the plan's data conventions:

* Throughput is EFFECTIVE TRAINING SAMPLES PER SECOND, indexed by the exact
  target layout identity and the run configuration.
* Recovery cost is indexed by the exact ``(source layout, fault set, action,
  target layout)`` identity.
* The run-configuration FINGERPRINT (model, sequence length, microbatch,
  precision, sequence-parallel configuration, physical topology, software
  stack, executor version) is part of the frozen artifact. A fingerprint
  mismatch means the table was measured on a different configuration and must
  not be reused; :func:`load_frozen_table` refuses it.
* Injection wait time and executor recovery time are recorded separately, and
  the equivalent interruption credits the effective sample progress produced
  during the pause — so progress made during recovery is never deducted twice.
* OOM and illegal-layout outcomes are deterministic resource verdicts and
  filter the candidate; a communication failure invalidates the artifact
  (``MeasurementTable.complete`` is False and the compile refuses it).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Mapping

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout
from megatron.core.recovery_decision.engine import OnlineRecoveryEngine
from megatron.core.recovery_decision.measurement import (
    MeasurementOutcome,
    MeasurementSample,
    MeasurementTable,
)
from megatron.core.recovery_decision.physical_topology import PhysicalTopology
from megatron.core.recovery_decision.portfolio import CandidateEvaluation, structural_key
from megatron.core.nonuniform_parallel_recovery_policy import (
    RecoveryAction,
    RecoveryDecision,
)

_LOGGER = logging.getLogger(__name__)

DEFAULT_MAX_MEASUREMENTS = 8
DEFAULT_WARMUP_STEPS = 5
DEFAULT_MEASURE_STEPS = 20
DEFAULT_REPEATS = 3
# v2: the model string gained the GQA group count and the untied-embedding
# flag, the precision field distinguishes fp32, and the running
# global_batch_size rides along (it decides the samples an iteration
# carries, hence what a measured samples-per-second means).
FINGERPRINT_SCHEMA = 2


@dataclass(frozen=True)
class MeasurementItem:
    """One recovery transition to measure, identified exactly.

    ``source``/``failed_ranks``/``target`` are the executor-facing identity;
    ``candidate_name`` is the structural key of the candidate the forced
    entry must serve, so the job reproduces exactly this transition and not
    the chain's winner (the chain's winner is the preliminary model's opinion,
    which is what the measurement exists to check).
    """

    source: NonuniformParallelLayout
    failed_ranks: frozenset[int]
    target: NonuniformParallelLayout
    candidate_name: tuple
    action: str
    reason: str

    @property
    def label(self) -> str:
        """A stable, filesystem-safe identity: surviving set, fault, action.

        Every item of one manifest shares the source layout, so the failed
        set plus the action (reconfigure winner vs the retire alternative)
        identifies the item.
        """

        failed = ",".join(str(rank) for rank in sorted(self.failed_ranks))
        return (
            f"surv{len(self.source.active_ranks) - len(self.failed_ranks)}"
            f"|fail{failed}|{self.action}"
        )

    def to_document(self) -> dict[str, Any]:
        from megatron.core.recovery_decision.measurement import _template_id_json

        return {
            "source": self.source.to_dict(),
            "failed_ranks": sorted(self.failed_ranks),
            "target": self.target.to_dict(),
            "candidate_template_id": _template_id_json(self.candidate_name[0]),
            "candidate_is_retire": bool(self.candidate_name[1]),
            "action": self.action,
            "reason": self.reason,
            "label": self.label,
        }


@dataclass(frozen=True)
class RunFingerprint:
    """Everything that must match for a frozen table to be reusable."""

    model: str
    seq_length: int
    micro_batch_size: int
    precision: str
    sequence_parallel: bool
    physical_topology: tuple
    software_stack: str
    executor_version: str
    schema: int = FINGERPRINT_SCHEMA
    global_batch_size: int = 0

    @classmethod
    def from_args(cls, args: Any, topology: PhysicalTopology, *, executor_version: str) -> "RunFingerprint":
        if getattr(args, "fp16", False):
            precision = "fp16"
        elif getattr(args, "bf16", False):
            precision = "bf16"
        else:
            precision = "fp32"
        return cls(
            model=(
                f"h{int(getattr(args, 'hidden_size', 0) or 0)}"
                f"-ffn{int(getattr(args, 'ffn_hidden_size', 0) or 0)}"
                f"-L{int(getattr(args, 'num_layers', 0) or 0)}"
                f"-v{int(getattr(args, 'padded_vocab_size', 0) or getattr(args, 'vocab_size', 0) or 0)}"
                f"-nh{int(getattr(args, 'num_attention_heads', 0) or 0)}"
                # GQA changes the attention arithmetic at equal h/ffn/L/vocab,
                # and untied embeddings change the memory/perf shape: two
                # architectures must not share a fingerprint.
                f"-ng{int(getattr(args, 'num_query_groups', 0) or 0)}"
                f"-u{int(bool(getattr(args, 'untie_embeddings_and_output_weights', False)))}"
            ),
            seq_length=int(getattr(args, "seq_length", 0) or 0),
            micro_batch_size=int(getattr(args, "micro_batch_size", 0) or 0),
            global_batch_size=int(getattr(args, "global_batch_size", 0) or 0),
            precision=precision,
            sequence_parallel=bool(getattr(args, "sequence_parallel", False)),
            physical_topology=(
                topology.num_nodes,
                topology.gpus_per_node,
                tuple(sorted(topology.rank_to_node.items())),
                tuple(sorted(topology.node_to_rack.items())),
            ),
            software_stack=str(getattr(args, "recovery_software_stack", "unspecified")),
            executor_version=executor_version,
        )

    def to_document(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "model": self.model,
            "seq_length": self.seq_length,
            "micro_batch_size": self.micro_batch_size,
            "global_batch_size": self.global_batch_size,
            "precision": self.precision,
            "sequence_parallel": self.sequence_parallel,
            "physical_topology": list(self.physical_topology),
            "software_stack": self.software_stack,
            "executor_version": self.executor_version,
        }

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> "RunFingerprint":
        schema = document.get("schema")
        if schema != FINGERPRINT_SCHEMA:
            raise ValueError(
                f"run fingerprint schema {schema!r} is not the current schema "
                f"{FINGERPRINT_SCHEMA}; re-run the calibration job"
            )
        topology = document.get("physical_topology") or []
        return cls(
            model=str(document["model"]),
            seq_length=int(document["seq_length"]),
            micro_batch_size=int(document["micro_batch_size"]),
            global_batch_size=int(document.get("global_batch_size", 0) or 0),
            precision=str(document["precision"]),
            sequence_parallel=bool(document["sequence_parallel"]),
            physical_topology=(
                int(topology[0]),
                int(topology[1]),
                tuple((int(rank), int(node)) for rank, node in topology[2]),
                tuple((int(node), int(rack)) for node, rack in topology[3]),
            ),
            software_stack=str(document["software_stack"]),
            executor_version=str(document["executor_version"]),
        )


def _aggregate_samples(
    measurements: tuple[MeasurementRecord, ...],
) -> list[MeasurementSample]:
    """Collapse the records into one sample per measured identity.

    The manifest deduplicates by ``(source, fault, candidate)`` while the
    table keys by ``(template_id, placement)``; several recovery tasks
    therefore legitimately measure ONE table identity. Their OK records
    pool every repeat and report the pooled median, with the analytical
    baseline and the repeat count aggregated alongside. An INFEASIBLE
    verdict is deterministic and wins over OK records; a group carrying a
    COMM_FAILURE record contributes exactly those records — recorded,
    never priced, and the table they build is refused.
    """

    import statistics

    grouped: dict[tuple, list[MeasurementRecord]] = {}
    order: list[tuple] = []
    for record in measurements:
        key = (record.template_id, record.placement)
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(record)

    samples = []
    for key in order:
        records = grouped[key]
        if any(
            record.outcome is MeasurementOutcome.COMM_FAILURE for record in records
        ):
            # A communication failure invalidates this group's measurement
            # session: emit its records untouched (the table they build is
            # incomplete and refused by every compile) and contribute
            # nothing else — no OK pooling, no infeasible verdict.
            samples.extend(
                record.to_sample()
                for record in records
                if record.outcome is MeasurementOutcome.COMM_FAILURE
            )
            continue
        infeasible = [
            record for record in records if record.outcome is MeasurementOutcome.INFEASIBLE
        ]
        if infeasible:
            samples.append(infeasible[0].to_sample())
            continue
        ok = [record for record in records if record.outcome is MeasurementOutcome.OK]
        if not ok:
            continue
        repeats = [value for record in ok for value in record.per_repeat_throughput]
        finite = sorted(value for value in repeats if value > 0.0)
        first = ok[0]
        samples.append(
            MeasurementSample(
                template_id=first.template_id,
                placement=first.placement,
                measured_throughput=statistics.median(finite) if finite else 0.0,
                low_fidelity_throughput=statistics.median(
                    record.low_fidelity_throughput for record in ok
                ),
                repeats=sum(record.repeats for record in ok),
                detail="; ".join(
                    detail
                    for detail in dict.fromkeys(record.detail for record in ok)
                    if detail
                ),
                outcome=MeasurementOutcome.OK,
            )
        )
    return samples


@dataclass(frozen=True)
class FrozenCalibration:
    """The calibration artifact: fingerprint + per-item measurements."""

    fingerprint: RunFingerprint
    items: tuple[MeasurementItem, ...]
    measurements: tuple["MeasurementRecord", ...]
    source: str = ""
    schema_version: int = 1

    def to_document(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source": self.source,
            "fingerprint": self.fingerprint.to_document(),
            "items": [item.to_document() for item in self.items],
            "measurements": [record.to_document() for record in self.measurements],
        }

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> "FrozenCalibration":
        schema = document.get("schema_version")
        if schema != 1:
            raise ValueError(
                f"frozen calibration schema {schema!r} is not the current schema 1; "
                "re-run the calibration job"
            )
        items = tuple(_item_of_document(raw) for raw in document.get("items", []))
        measurements = tuple(
            MeasurementRecord.from_document(raw) for raw in document.get("measurements", [])
        )
        return cls(
            fingerprint=RunFingerprint.from_document(document["fingerprint"]),
            items=items,
            measurements=measurements,
            source=str(document.get("source", "")),
        )

    def table(self) -> MeasurementTable:
        """The measurement table the compile consumes.

        The table keys samples by the rank-label-independent
        ``(template_id, placement)`` identity, so recovery tasks that measure
        the same identity (e.g. symmetric faults on a symmetric layout)
        freeze into ONE sample: the median over every repeat of every
        contributing OK record, with the repeat count summed. One INFEASIBLE
        verdict is enough to make the identity infeasible; COMM_FAILURE
        records are emitted untouched so the table stays incomplete and the
        compile refuses it.
        """

        return MeasurementTable(
            samples=tuple(_aggregate_samples(self.measurements)),
            source=self.source,
        )


@dataclass(frozen=True)
class MeasurementRecord:
    """One measured transition: the plan's per-item measurement face.

    The two clock faces are kept apart: ``injection_wait_seconds`` is how long
    the injection itself took (waiting for the fault to land), and
    ``executor_recovery_seconds`` is what the executor spent recovering. Only
    the latter is a recovery cost, and the sampler's own effective-progress
    credit handles the training already completed during it, so no double
    deduction is possible. ``progress_samples`` is that effective progress.

    ``outcome`` is an explicit verdict, never an implied low throughput: an
    OOM or illegal layout is a deterministic resource result and a
    communication failure invalidates the artifact.

    ``run_fingerprint`` binds the record to the run configuration that
    produced it: the driver's config and the training launcher are
    independent inputs, so the freezing step refuses any record whose
    fingerprint differs from the configuration it is being frozen under —
    a stale record can never pass itself off as a new configuration's
    measurement.
    """

    item_label: str
    outcome: MeasurementOutcome
    measured_throughput: float = 0.0
    low_fidelity_throughput: float = 0.0
    injection_wait_seconds: float = 0.0
    executor_recovery_seconds: float = 0.0
    progress_samples: float = 0.0
    peak_memory_bytes: int = 0
    repeats: int = DEFAULT_REPEATS
    per_repeat_throughput: tuple[float, ...] = ()
    detail: str = ""
    template_id: Any = None
    placement: Any = None
    run_fingerprint: RunFingerprint | None = None

    def to_sample(self) -> MeasurementSample:
        return MeasurementSample(
            template_id=self.template_id,
            placement=self.placement,
            measured_throughput=self.measured_throughput,
            low_fidelity_throughput=self.low_fidelity_throughput,
            repeats=self.repeats,
            detail=self.detail,
            outcome=self.outcome,
        )

    def to_document(self) -> dict[str, Any]:
        from megatron.core.recovery_decision.measurement import (
            _placement_json,
            _template_id_json,
        )

        return {
            "item_label": self.item_label,
            "outcome": self.outcome.value,
            "measured_throughput": self.measured_throughput,
            "low_fidelity_throughput": self.low_fidelity_throughput,
            "injection_wait_seconds": self.injection_wait_seconds,
            "executor_recovery_seconds": self.executor_recovery_seconds,
            "progress_samples": self.progress_samples,
            "peak_memory_bytes": self.peak_memory_bytes,
            "repeats": self.repeats,
            "per_repeat_throughput": list(self.per_repeat_throughput),
            "detail": self.detail,
            "template_id": _template_id_json(self.template_id) if self.template_id else None,
            "placement": _placement_json(self.placement) if self.placement else None,
            "run_fingerprint": (
                self.run_fingerprint.to_document() if self.run_fingerprint else None
            ),
        }

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> "MeasurementRecord":
        from megatron.core.recovery_decision.measurement import (
            _placement_of_json,
            _template_id_of_json,
        )

        raw_fingerprint = document.get("run_fingerprint")
        return cls(
            item_label=str(document["item_label"]),
            outcome=MeasurementOutcome(document["outcome"]),
            measured_throughput=float(document.get("measured_throughput", 0.0)),
            low_fidelity_throughput=float(document.get("low_fidelity_throughput", 0.0)),
            injection_wait_seconds=float(document.get("injection_wait_seconds", 0.0)),
            executor_recovery_seconds=float(document.get("executor_recovery_seconds", 0.0)),
            progress_samples=float(document.get("progress_samples", 0.0)),
            peak_memory_bytes=int(document.get("peak_memory_bytes", 0)),
            repeats=int(document.get("repeats", DEFAULT_REPEATS)),
            per_repeat_throughput=tuple(
                float(value) for value in document.get("per_repeat_throughput", [])
            ),
            detail=str(document.get("detail", "")),
            template_id=(
                _template_id_of_json(document["template_id"])
                if document.get("template_id")
                else None
            ),
            placement=(
                _placement_of_json(document["placement"])
                if document.get("placement")
                else None
            ),
            run_fingerprint=(
                RunFingerprint.from_document(raw_fingerprint) if raw_fingerprint else None
            ),
        )


def build_measurement_manifest(
    *,
    engine: OnlineRecoveryEngine,
    source_layout: NonuniformParallelLayout,
    cardinality: int,
    max_measurements: int = DEFAULT_MAX_MEASUREMENTS,
) -> tuple[MeasurementItem, ...]:
    """Derive the deterministic measurement manifest.

    Every identity the preliminary compile actually decided, within the source
    layer's fault cardinality, contributes at most two items: the chain's
    WINNER (the transition the preliminary model would really take — which is
    a distance-0 representative whenever the representative prefix supplied
    it) and, when it differs, the feasible RETIRE alternative, because the
    action choice is precisely what the measurement exists to adjudicate.
    Items are deduplicated by ``(source, failed, candidate)``, ordered by
    their stable label, and only then capped — so the manifest is
    reproducible, and the cap bounds calibration COST while leaving the final
    exact search untouched.
    """

    from megatron.core.recovery_decision.coverage import enumerate_faults
    from megatron.core.recovery_decision.skeleton_library import retire_skeleton

    seen: set[tuple] = set()
    items: list[MeasurementItem] = []
    for delta in enumerate_faults(source_layout.active_ranks, cardinality=cardinality):
        failed = frozenset(delta)
        winner = engine.decisions.get((source_layout, failed))
        if winner is None:
            # Not a reachable/covered identity (data-lost, or outside the
            # compiled bounds): nothing to measure here.
            continue
        chosen: list[tuple[Any, str]] = [(winner.skeleton, "preliminary chain winner")]
        if not winner.skeleton.is_retire:
            retire = retire_skeleton(source_layout, failed)
            if retire is not None:
                chosen.append((retire, "retire alternative"))
        for skeleton, reason in chosen:
            key = (source_layout, failed, structural_key(skeleton))
            if key in seen:
                continue
            seen.add(key)
            items.append(
                MeasurementItem(
                    source=source_layout,
                    failed_ranks=failed,
                    target=skeleton.layout,
                    candidate_name=structural_key(skeleton),
                    action=(
                        RecoveryAction.RETIRE_REPLICA.value
                        if skeleton.is_retire
                        else RecoveryAction.RECONFIGURE.value
                    ),
                    reason=reason,
                )
            )
    items.sort(key=lambda item: (item.label,))
    return tuple(items[:max_measurements])


def load_frozen_table(
    path: str | Path, *, fingerprint: RunFingerprint
) -> MeasurementTable:
    """Load a frozen calibration artifact, refusing a fingerprint mismatch.

    A table measured under a different model, batch, precision, topology,
    software stack or executor version describes a different machine and must
    never price this run's compile — a mismatch is an error, not a miss.
    """

    document = json.loads(Path(path).read_text(encoding="utf-8"))
    frozen = FrozenCalibration.from_document(document)
    if frozen.fingerprint != fingerprint:
        raise RuntimeError(
            f"frozen calibration {path!r} was measured under a different run configuration:\n"
            f"  artifact: {frozen.fingerprint.to_document()}\n"
            f"  this run: {fingerprint.to_document()}\n"
            "Re-run the calibration job for this configuration."
        )
    table = frozen.table()
    if not table.complete:
        raise RuntimeError(
            f"frozen calibration {path!r} recorded a communication failure; it cannot price a "
            "compile. Re-run the calibration job in a healthy environment."
        )
    return table


def write_frozen_calibration(
    path: str | Path, frozen: FrozenCalibration
) -> None:
    """Write a calibration artifact atomically."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(
        json.dumps(frozen.to_document(), indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(target)


class ForcedCandidateEngine:
    """Test-only fixed decision entry: serve a pinned candidate for one identity.

    The calibration job must execute an EXACT transition, not whatever the
    chain's winner happens to be, or the measurement would measure the model's
    current opinion instead of the candidate it is meant to price. This engine
    wraps a compiled engine and substitutes the pinned decision for the
    pinned identity, delegating everything else (including
    ``validate_recovery_schedule``) unchanged.

    It is a measurement instrument, never a production path: the plan keeps
    the production selection and the stub test path on one executor contract
    and switches between them explicitly.
    """

    def __init__(
        self,
        engine: OnlineRecoveryEngine,
        *,
        pinned_identity: tuple[NonuniformParallelLayout, frozenset[int]],
        pinned_target: NonuniformParallelLayout,
        pinned_action: str,
    ) -> None:
        self.engine = engine
        self.pinned_identity = pinned_identity
        self.pinned_target = pinned_target
        self.pinned_action = RecoveryAction(pinned_action)
        self.pinned_retired: tuple[int, ...] = ()

    def evaluate(self, source_layout, failed_ranks: Collection[int]) -> CandidateEvaluation:
        return self.engine.evaluate(source_layout, failed_ranks)

    def decide(self, source_layout, failed_ranks: Collection[int]) -> RecoveryDecision:
        failed = frozenset(failed_ranks)
        if (source_layout, failed) != self.pinned_identity:
            return self.engine.decide(source_layout, failed_ranks)
        _LOGGER.warning(
            "forced calibration decision served: identity=%s action=%s",
            self.pinned_identity[1],
            self.pinned_action.value,
        )
        return RecoveryDecision(
            action=self.pinned_action,
            source_layout=source_layout,
            target_layout=self.pinned_target,
            failed_ranks=failed,
            retired_replica_ids=self.pinned_retired,
            reason="forced calibration decision (test-only fixed entry)",
        )

    def validate_recovery_schedule(self, source_layout, scheduled_faults):
        return self.engine.validate_recovery_schedule(source_layout, scheduled_faults)


def _item_of_document(document: Mapping[str, Any]) -> MeasurementItem:
    from megatron.core.recovery_decision.measurement import _template_id_of_json

    return MeasurementItem(
        source=NonuniformParallelLayout.from_dict(
            document["source"], source="frozen calibration manifest"
        ),
        failed_ranks=frozenset(int(rank) for rank in document["failed_ranks"]),
        target=NonuniformParallelLayout.from_dict(
            document["target"], source="frozen calibration manifest"
        ),
        candidate_name=(
            _template_id_of_json(document["candidate_template_id"]),
            bool(document["candidate_is_retire"]),
        ),
        action=str(document["action"]),
        reason=str(document.get("reason", "")),
    )


__all__ = [
    "DEFAULT_MAX_MEASUREMENTS",
    "DEFAULT_MEASURE_STEPS",
    "DEFAULT_REPEATS",
    "DEFAULT_WARMUP_STEPS",
    "ForcedCandidateEngine",
    "FrozenCalibration",
    "MeasurementItem",
    "MeasurementRecord",
    "RunFingerprint",
    "build_measurement_manifest",
    "load_frozen_table",
    "write_frozen_calibration",
]
