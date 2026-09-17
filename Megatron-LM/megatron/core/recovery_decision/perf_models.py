# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Analytical throughput and recovery-time models.

``q_low_fidelity`` scores a realized layout with the per-stage link overheads
from ``stage_link_overheads`` — the collective inflation psi of each stage's
TP-group link class plus the measured p2p latency of its adjacent pipeline
hops — so communication cost enters throughput per stage, never as one global
scalar. Migration stays on the recovery-time side: ``estimate_migration_bytes``
and ``r_hat`` charge it once, in bytes.

UNITS: ``q_low_fidelity`` returns ITERATIONS per second (the model's natural
unit: one iteration walks the global microbatch set). The scoring path scales
it to EFFECTIVE TRAINING SAMPLES per second before keying the measurement
residual store, because retirement changes how many samples an iteration
carries — an iteration-rate comparison would favour retirement for reasons
that are not throughput. ``samples_per_iteration`` is the single conversion,
and it is the target layout's own microbatch total times the microbatch size.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout
from megatron.core.recovery_decision.context import TemplateID
from megatron.core.recovery_decision.physical_topology import LinkClass
from megatron.core.recovery_decision.skeleton_library import Skeleton
from megatron.core.recovery_decision.static_identity import PhysicalPlacementFeatures


class RecoveryProfile(Protocol):
    """Structural contract for a measured or synthetic primitive profile.

    ``PrimitiveProfile`` (``primitive_profiler.py``) is the only production
    implementation; every carrier in this package accepts anything with
    these members, so the contract is structural — no runtime checks, and
    members are read directly (the pre-Protocol ``getattr`` fallbacks for
    the legacy scalar ``compute_seconds`` / ``collective_seconds`` and the
    per-link bandwidth aliases were removed once this member set made the
    contract explicit). ``migration_bandwidth_by_link`` and ``synthetic``
    stay implementation details of ``PrimitiveProfile``: no production
    consumer reads either directly — bandwidth always flows through
    ``bw_for_link``, and the Tier-1 tables flow through
    ``resolve_stage_compute`` (cells) / ``BoundsTables.build`` (the GEMM
    floor).

    ``recovery_time_lb`` is the BOUND-side recovery-time floor, kept separate
    from the scoring-side ``communicator``/``restart``/``warmup`` estimates:
    the bound needs a value PROVEN not to exceed the real equivalent
    interruption, while scoring wants the best available estimate. It starts
    at 0.0 (sound, loose) and is raised only by a calibration that measured
    the destroy-rebuild, group-rebuild, state-transfer, recovery-step and
    cleanup costs on the target platform.
    """

    compute_seconds_by_tp: Mapping[int, float]
    collective_seconds_by_tp: Mapping[int, float]
    p2p_seconds_by_link: Mapping[LinkClass, float]
    gemm_floor_seconds_by_tp: Mapping[int, float]
    stage_cell_seconds: Mapping[tuple[int, LinkClass], float]
    communicator_seconds: float
    restart_seconds: float
    warmup_seconds: float
    recovery_time_lb: float

    def bw_for_link(self, link: LinkClass) -> float: ...


def microbatch_slots_to_samples(microbatch_slots_per_second: float, micro_batch_size: int) -> float:
    """Convert ``q_low_fidelity``'s rate to effective training samples per second.

    ``q_low_fidelity`` returns MICROBATCH SLOTS per second
    (``total_num_microbatches / bottleneck``, the target layout's own total),
    so multiplying by the samples a microbatch carries reaches the unit the
    measurement table is recorded in. The bridge exists because retirement
    shrinks ``total_num_microbatches``: two layouts with equal microbatch-slot
    rates do unequal amounts of training per second, and an iteration-rate
    comparison would favour retirement for a reason that is not throughput.
    """

    if micro_batch_size <= 0:
        raise ValueError("micro_batch_size must be positive")
    return microbatch_slots_per_second * micro_batch_size


def samples_per_iteration(layout: NonuniformParallelLayout, micro_batch_size: int) -> int:
    """Effective training samples one full iteration of ``layout`` consumes."""

    if micro_batch_size <= 0:
        raise ValueError("micro_batch_size must be positive")
    return layout.total_num_microbatches * micro_batch_size


@dataclass(frozen=True)
class PlacementDescriptor:
    """Physical communication features for one concrete layout placement."""

    template_id: TemplateID
    tp_links: tuple[LinkClass, ...]
    pp_links: tuple[LinkClass, ...]
    node_occupancy: tuple[int, ...]


def placement_descriptor(
    template_id: TemplateID, features: PhysicalPlacementFeatures
) -> PlacementDescriptor:
    """Project the sorted physical descriptor of ``features`` (Delta-Q exact-match key).

    ``tp_links``/``pp_links`` are sorted here: the descriptor is the sorted
    multiset projection, unlike the ordered ``placement_fingerprint`` memo key.
    """

    return PlacementDescriptor(
        template_id=template_id,
        tp_links=tuple(sorted(features.tp_links)),
        pp_links=tuple(sorted(features.pp_links)),
        node_occupancy=features.node_occupancy,
    )


@dataclass(frozen=True)
class ModelByteBudget:
    """Byte budget for parameters and recovery-owned training state."""

    model_bytes: int
    optimizer_bytes: int = 0
    gradient_bytes: int = 0
    num_layers: int = 1
    micro_batch_size: int = 1

    def __post_init__(self) -> None:
        if min(self.model_bytes, self.optimizer_bytes, self.gradient_bytes) < 0:
            raise ValueError("model byte-budget components must be non-negative")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if self.micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")

    @property
    def total_bytes(self) -> int:
        """Return bytes transferred when all represented state is rebuilt."""

        return self.model_bytes + self.optimizer_bytes + self.gradient_bytes

    @classmethod
    def from_args(cls, args: Any) -> "ModelByteBudget":
        """Estimate a dense-transformer training-state byte budget from arguments."""

        num_layers = max(1, int(getattr(args, "num_layers", 1)))
        hidden_size = max(1, int(getattr(args, "hidden_size", 1)))
        ffn_hidden_size = max(
            1, int(getattr(args, "ffn_hidden_size", 4 * hidden_size) or 4 * hidden_size)
        )
        vocab_size = max(
            1,
            int(
                getattr(args, "padded_vocab_size", None)
                or getattr(args, "vocab_size", None)
                or hidden_size
            ),
        )
        # Attention projections plus the two MLP projections are the dominant
        # dense parameters. Embedding/output storage is included once or twice.
        per_layer_parameters = 4 * hidden_size * hidden_size + 2 * hidden_size * ffn_hidden_size
        embedding_parameters = vocab_size * hidden_size
        if getattr(args, "untie_embeddings_and_output_weights", False):
            embedding_parameters *= 2
        parameter_bytes = (num_layers * per_layer_parameters + embedding_parameters) * 2
        # BF16 parameters + FP32 main parameters + two FP32 Adam moments.
        optimizer_bytes = parameter_bytes * 6
        gradient_bytes = parameter_bytes
        return cls(
            model_bytes=parameter_bytes,
            optimizer_bytes=optimizer_bytes,
            gradient_bytes=gradient_bytes,
            num_layers=num_layers,
            micro_batch_size=max(1, int(getattr(args, "micro_batch_size", 1) or 1)),
        )


def estimate_migration_bytes(
    chi: tuple[int, ...], target: NonuniformParallelLayout, budget: ModelByteBudget
) -> int:
    """Estimate state bytes whose rank ownership changes between layouts.

    ``chi`` is the per-stage mismatch count (``mismatch_chi``): stage ``i``'s
    entry is the number of that stage's ranks whose source ownership class
    differs from the stage's target class — exactly one entry per stage of
    ``target``, in replica-major stage order. The per-rank loop preserves the
    original floating-point addition order — ``moved += chi[stage] *
    bytes_per_target_shard`` would change the rounding and is forbidden.
    """

    stage_count = sum(len(replica.stages) for replica in target.replicas)
    if len(chi) != stage_count:
        raise ValueError(
            f"chi must hold one entry per target stage ({stage_count}), got {len(chi)}; "
            "derive it with mismatch_chi(source_owner, target) — a source-free "
            "physical_features call leaves chi empty"
        )
    moved = 0.0
    stage_index = 0
    for replica in target.replicas:
        for stage in replica.stages:
            layer_fraction = (stage.layer_end - stage.layer_start) / budget.num_layers
            bytes_per_target_shard = budget.total_bytes * layer_fraction / stage.tp_size
            for _ in range(chi[stage_index]):
                moved += bytes_per_target_shard
            stage_index += 1
    return max(0, int(math.ceil(moved)))


def bw_eff(link: LinkClass, profile: RecoveryProfile) -> float:
    """Select effective migration bandwidth for a physical link class."""

    bandwidth = float(profile.bw_for_link(link))
    if not math.isfinite(bandwidth) or bandwidth <= 0.0:
        raise ValueError(f"profile bandwidth for {link.name} must be finite and positive")
    return bandwidth


def timing_for_tp(timings: Any, tp_size: int, default: float, *, scale: bool) -> float:
    """Resolve a per-TP-size timing with nearest-size fallback."""

    if tp_size in timings:
        return float(timings[tp_size])
    if timings:
        nearest = min(timings, key=lambda size: (abs(size - tp_size), size))
        value = float(timings[nearest])
        return value * nearest / tp_size if scale else value
    return default


def resolve_stage_compute(
    profile: RecoveryProfile, tp_size: int, link: LinkClass, *, default: float
) -> tuple[float, bool]:
    """Resolve per-stage-layer compute seconds for one ``(tp, link)`` cell.

    The single scoring-side seam for the Tier-1 cell table. Returns
    ``(seconds, measured)``: a measured cell wins when present — it was timed
    WITH its TP-group communication pattern, so the caller must NOT add the
    ``psi * collective`` term on top (that would charge the group's
    all-reduce twice); ``measured`` carries that distinction. On a miss the
    per-TP compute table resolves through ``timing_for_tp`` (nearest-size
    fallback, 1/tp sharding model; an empty table yields ``default``) and the
    caller KEEPS the communication term. With no cells measured this
    reproduces the pre-Tier-1 arithmetic bit-for-bit.
    """

    cell = profile.stage_cell_seconds.get((int(tp_size), LinkClass(link)))
    if cell is not None:
        return float(cell), True
    return timing_for_tp(profile.compute_seconds_by_tp, tp_size, default, scale=True), False


def stage_link_overheads(
    layout: NonuniformParallelLayout, features: PhysicalPlacementFeatures, profile: RecoveryProfile
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return per-stage ``(psi, pi)`` link overheads in replica-major stage order.

    ``psi_i`` inflates stage ``i``'s collective by its TP group's worst link
    class (``features.tp_links[i]``): ``1.0 + p2p_seconds_by_link[link] /
    collective_seconds_by_tp[tp]``, guarded to ``1.0`` when the resolved
    collective is non-positive so a zero-cost collective cannot be inflated.
    ``pi_i`` sums the measured p2p latency of the pipeline hops adjacent to
    stage ``i`` (``features.pp_links``; boundary stages contribute one term,
    single-stage replicas none). The vectors align with ``q_low_fidelity``'s
    replica-major stage walk — that function is the consumer, this one is the
    producer, and the ordered links come precomputed from ``features``.
    """

    collective_by_tp = profile.collective_seconds_by_tp
    default_collective = 0.0
    p2p_by_link = {
        LinkClass(link): float(value) for link, value in profile.p2p_seconds_by_link.items()
    }

    tp_links = iter(features.tp_links)
    pp_links = iter(features.pp_links)
    psis: list[float] = []
    pis: list[float] = []
    for replica in layout.replicas:
        stages = replica.stages
        left_link: LinkClass | None = None
        for index, stage in enumerate(stages):
            collective = timing_for_tp(
                collective_by_tp, stage.tp_size, default_collective, scale=False
            )
            link = next(tp_links)
            if collective > 0.0:
                psi = 1.0 + p2p_by_link.get(link, 0.0) / collective
            else:
                psi = 1.0
            psis.append(psi)
            pi = 0.0
            if left_link is not None:
                pi += p2p_by_link.get(left_link, 0.0)
            right_link: LinkClass | None = None
            if index + 1 < len(stages):
                right_link = next(pp_links)
                pi += p2p_by_link.get(right_link, 0.0)
            pis.append(pi)
            left_link = right_link
    return tuple(psis), tuple(pis)


def q_low_fidelity(
    skeleton: Skeleton,
    psi: Sequence[float],
    pi: Sequence[float],
    tp_links: Sequence[LinkClass],
    profile: RecoveryProfile,
) -> float:
    """Estimate post-recovery throughput from primitive stage timings.

    ``psi`` and ``pi`` are the per-stage vectors produced by
    ``stage_link_overheads`` and ``tp_links`` the per-stage TP-group link
    classes (``features.tp_links``). Stage ``i``'s time is
    ``num_layers * (compute + psi_i * collective) + pi_i`` — per-layer
    compute and collectives scale with the stage's layer count, while the
    pipeline-hop latency ``pi_i`` is paid once per microbatch, not once per
    layer. When stage ``i``'s ``(tp, link)`` Tier-1 cell was measured, the
    cell replaces the whole ``compute + psi_i * collective`` term (it was
    timed with the group's communication included).
    """

    layout = skeleton.layout
    stage_count = sum(len(replica.stages) for replica in layout.replicas)
    psis = tuple(float(value) for value in psi)
    pis = tuple(float(value) for value in pi)
    links = tuple(LinkClass(link) for link in tp_links)
    if len(psis) != stage_count or len(pis) != stage_count or len(links) != stage_count:
        raise ValueError(
            f"psi, pi and tp_links must carry one entry per stage ({stage_count}), "
            f"got {len(psis)}, {len(pis)} and {len(links)}"
        )
    if any(not math.isfinite(value) or value <= 0.0 for value in psis):
        raise ValueError("placement penalty psi must be finite and positive")
    if any(not math.isfinite(value) or value < 0.0 for value in pis):
        raise ValueError("pipeline latency pi must be finite and non-negative")
    collective_by_tp = profile.collective_seconds_by_tp
    default_compute = 1.0
    default_collective = 0.0

    replica_times = []
    index = 0
    for replica in layout.replicas:
        stage_times = []
        for stage in replica.stages:
            seconds, measured = resolve_stage_compute(
                profile, stage.tp_size, links[index], default=default_compute
            )
            if measured:
                # The cell was timed WITH the group's TP communication
                # included; psi inflates the collective term, so keeping it
                # would charge the group's all-reduce twice.
                stage_times.append(stage.num_layers * seconds + pis[index])
            else:
                collective = timing_for_tp(
                    collective_by_tp, stage.tp_size, default_collective, scale=False
                )
                stage_times.append(
                    stage.num_layers * (seconds + psis[index] * collective) + pis[index]
                )
            index += 1
        replica_times.append(max(stage_times) * replica.num_microbatches)
    bottleneck = max(replica_times)
    if not math.isfinite(bottleneck) or bottleneck <= 0.0:
        raise ValueError("primitive profile must produce a positive finite iteration time")
    return layout.total_num_microbatches / bottleneck


def r_hat(
    chi: tuple[int, ...],
    target: NonuniformParallelLayout,
    budget: ModelByteBudget,
    profile: RecoveryProfile,
    *,
    link: LinkClass = LinkClass.INTRA_NODE,
) -> float:
    """Estimate recovery time: max(transfer + fixed parts, proven floor).

    The estimate is the MAX of two faces — the additive heuristic
    ``migration_bytes / bw_eff + F`` (``F`` = communicator + restart +
    warmup) and the calibrated platform floor ``recovery_time_lb`` (a
    MEASURED minimum of the fixed recovery parts). The bound side
    (``bounds.recovery_floor_lb``) mirrors this composition exactly —
    ``max(F + bytes_lb/beta_ub, r_const)`` — and each of its terms is
    dominated term-by-term by this estimate's, so the certify floor never
    exceeds the recovery time scored here. An ADDITIVE composition of the
    two faces (``r_const + transfer``) would exceed the max when the
    proven floor dominates and is inadmissible on the bound side; symmetric
    caution applies here: scoring must serve the max, never the sum.

    The floor is fixed-parts-plus-transfer in its additive face: the
    measured ``recovery_time_lb`` minimum covers the destroy-rebuild/group-
    rebuild/state-transfer/recovery-step/cleanup sequence, so its additive
    face rides on ``F`` (the same constants the score adds), never on top
    of ``r_const`` — a transfer-inclusive ``r_const`` would double-count
    the bytes term.
    """

    migration_bytes = estimate_migration_bytes(chi, target, budget)
    communicator = float(profile.communicator_seconds)
    restart = float(profile.restart_seconds)
    warmup = float(profile.warmup_seconds)
    estimate = migration_bytes / bw_eff(link, profile) + communicator + restart + warmup
    return max(estimate, float(profile.recovery_time_lb))


__all__ = [
    "ModelByteBudget",
    "PlacementDescriptor",
    "RecoveryProfile",
    "bw_eff",
    "estimate_migration_bytes",
    "placement_descriptor",
    "q_low_fidelity",
    "r_hat",
    "resolve_stage_compute",
    "stage_link_overheads",
    "timing_for_tp",
]
