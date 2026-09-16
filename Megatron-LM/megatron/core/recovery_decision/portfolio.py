# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Scoring primitives for the recovery-decision compile.

``StaticEval`` captures the Delta-Q-free static features of one concrete
(realization, candidate) pair — ``template_id`` and ``descriptor`` are the
exact-match keys of the Delta-Q residual lookup, so the residual is applied
after static evaluation without re-placing or re-realizing. ``utility``
applies the frozen compile-time residual and the fault-cycle gain to those
cached features, and ``score_candidates`` fixes the canonical evaluation
order — descending utility with the skeleton name breaking ties — that the
certifier's running best, the decision store, and the chain expansion all
share, so the orders cannot drift apart.

The priced recovery face is the EQUIVALENT TRAINING INTERRUPTION
``R(x, p) = [R_wall(x, p) - G_rec(x, p) / Q_post(x, p)]+``: the wall-clock
pause minus the training progress produced during the pause, valued at the
post-recovery throughput. ``StaticEval.recovery_seconds`` carries the wall
estimate ``R_wall`` and ``StaticEval.progress_samples`` the pause progress
``G_rec``; ``utility`` converts and clamps, and the served
``CandidateEvaluation.recovery_seconds`` is the equivalent interruption
``R``. A global-pause candidate (``G_rec = 0``) prices its full wall time; an
online-recovery candidate whose healthy contributors keep training through
the pause gets the credit.

UNITS: throughput is EFFECTIVE TRAINING SAMPLES per second and progress is
SAMPLES. ``q_low_fidelity`` returns iterations per second, so this module
carries the one conversion (``samples_per_iteration``); comparing iteration
rates across candidates would reward retirement, which shrinks the batch, for
something that is not throughput.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from megatron.core.recovery_decision.context import TemplateID
from megatron.core.recovery_decision.fault_cycle import FaultModel, fault_cycle_gain
from megatron.core.recovery_decision.measurement import MeasurementTable
from megatron.core.recovery_decision.perf_models import (
    ModelByteBudget,
    PlacementDescriptor,
    RecoveryProfile,
    placement_descriptor,
    microbatch_slots_to_samples,
    q_low_fidelity,
    r_hat,
    samples_per_iteration,
    stage_link_overheads,
)
from megatron.core.recovery_decision.placement import RealizedPlacement
from megatron.core.recovery_decision.skeleton_library import Skeleton


def structural_key(skeleton: Skeleton) -> tuple[TemplateID, bool]:
    """Return the rank-label-independent identity of a candidate skeleton."""

    return (skeleton.template_id, skeleton.is_retire)


def recovery_progress_samples(
    features_chi: tuple[int, ...], layout, samples_per_iteration_value: int
) -> float:
    """Return the training progress (samples) produced during the recovery pause.

    The executor's rebuild unit is the REPLICA containing any changed stage:
    a replica whose every stage kept its ownership class (per-stage ``chi``
    all zero) is not rebuilt, so its ranks recover as HEALTHY_CONTRIBUTORs
    and run the rerun iteration with live gradients — one iteration of
    progress during the pause, i.e. the target layout's own samples per
    iteration. When every replica owns a changed stage, the recovery step is
    all zero-gradient participants (no forward/backward, no update) and the
    pause produces nothing; when nothing mismatches at all (``bytes == 0``)
    there is no recovery step either. ``chi`` is replica-major, one entry per
    target stage.
    """

    if not any(features_chi):
        return 0.0
    stage_index = 0
    for replica in layout.replicas:
        replica_stage_count = len(replica.stages)
        if all(value == 0 for value in features_chi[stage_index : stage_index + replica_stage_count]):
            return float(samples_per_iteration_value)
        stage_index += replica_stage_count
    return 0.0


@dataclass(frozen=True)
class StaticEval:
    """Measurement-free scoring features of one concrete (realization, candidate) pair.

    ``template_id`` and ``descriptor`` are the exact-match keys of the
    measurement-table lookup, so the residual can be applied after static
    evaluation without re-placing or re-realizing the candidate.
    ``recovery_seconds`` is the wall-clock pause estimate ``R_wall``;
    ``progress_samples`` the pause progress ``G_rec``.
    """

    q_low: float
    recovery_seconds: float
    template_id: TemplateID
    descriptor: PlacementDescriptor
    progress_samples: float = 0.0


def static_eval(
    realized_placement: RealizedPlacement, *, profile: RecoveryProfile, budget: ModelByteBudget
) -> StaticEval:
    """Return the placement-dependent features of one realized placement.

    ``q_low`` is converted to effective training samples per second here —
    the single unit bridge into the measurement table. ``progress_samples``
    is one full iteration of the TARGET layout, which is what the executor's
    healthy contributors really consume during the pause.
    """

    realized = realized_placement.realized
    features = realized_placement.features
    target = realized.layout
    psi, pi = stage_link_overheads(target, features, profile)
    microbatch_rate = q_low_fidelity(realized, psi, pi, features.tp_links, profile)
    per_iteration = samples_per_iteration(target, budget.micro_batch_size)
    descriptor = placement_descriptor(realized.template_id, features)
    recovery_time = r_hat(features.chi, target, budget, profile, link=features.max_link)
    return StaticEval(
        q_low=microbatch_slots_to_samples(microbatch_rate, budget.micro_batch_size),
        recovery_seconds=recovery_time,
        template_id=realized.template_id,
        descriptor=descriptor,
        progress_samples=recovery_progress_samples(features.chi, target, per_iteration),
    )


def utility(
    static: StaticEval, *, measurement: MeasurementTable, fault_model: FaultModel
) -> tuple[float, float, float]:
    """Apply the measured residual and fault-cycle gain to cached static features.

    Returns ``(J, Q_hat_post, R)`` where ``R`` is the equivalent training
    interruption ``[R_wall - G_rec / Q_post]+``: the pause progress is
    converted to post-recovery-throughput seconds and credited against the
    wall-clock pause (a zero-throughput candidate cannot credit anything).
    ``J`` is in SAMPLES — the expected number of effective training samples
    the recovered layout yields before the next fault.
    """

    q_post = measurement.q_hat_post(static.q_low, static.template_id, static.descriptor)
    credit_seconds = static.progress_samples / q_post if q_post > 0.0 else 0.0
    equivalent_interruption = max(0.0, static.recovery_seconds - credit_seconds)
    return (
        fault_cycle_gain(q_post, equivalent_interruption, fault_model),
        q_post,
        equivalent_interruption,
    )


@dataclass(frozen=True)
class CandidateEvaluation:
    """Online score details for logging and deterministic tie breaking."""

    skeleton: Skeleton
    utility: float
    q_post: float
    recovery_seconds: float


def score_candidates(
    statics: Iterable[tuple[Skeleton, StaticEval]],
    *,
    measurement: MeasurementTable,
    fault_model: FaultModel,
) -> tuple[CandidateEvaluation, ...]:
    """Score ``(skeleton, static)`` pairs into the canonical evaluation order.

    The single definition of the scoring path: the utility correction
    per static feature, then descending utility with the skeleton name
    breaking ties. The certifier's running best, the decision store, and
    any recompute all compute through it, so the orders cannot drift
    apart.
    """

    evaluations = [
        CandidateEvaluation(
            skeleton, *utility(static, measurement=measurement, fault_model=fault_model)
        )
        for skeleton, static in statics
    ]
    return tuple(sorted(evaluations, key=lambda item: (-item.utility, item.skeleton.name)))


__all__ = [
    "CandidateEvaluation",
    "StaticEval",
    "recovery_progress_samples",
    "score_candidates",
    "static_eval",
    "structural_key",
    "utility",
]
