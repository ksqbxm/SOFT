"""R model (design doc §4, credit-aware).

``R_wall = W_const + W_var + T_rec + T_tr - rho_overlap * min(T_rec, T_tr)``
with ``T_tr`` derived from the migration plan's exact per-pair bytes via the
per-resource cut ``max_r B_r / C_r^ub`` (per INTRA/DONOR phase, summed only
because the phases barrier), ``T_rec`` the cap-check min-max over the healthy
replicas (the fixed recovery overhead ``z_i`` is applied exactly once, at
composition inside ``RModel.credited_r`` — callers must not pre-add it), and the credited form
``R = [R_wall - B / Q]+`` closing the loop with the objective (§2-1).

Bandwidth dual track (§4-3): bounds consume optimistic capacities
(``BwTrack(name="spec")`` — or measured-best with the no-floor label);
candidate evaluation consumes measured idle/contended curves.
"""

from dataclasses import dataclass, field
from math import fsum
from typing import Iterable

from megatron.core.nonuniform_parallel_migration import MigrationPlan
from megatron.core.recovery_decision.capcheck import ReplicaTimeModel, allocate_microbatches
from megatron.core.recovery_decision.objective import credited_r

INTRA_PHASE = "intra"
DONOR_PHASE = "donor"


@dataclass(frozen=True)
class BwTrack:
    """Per-resource capacity model (bytes/s per GPU direction)."""

    per_gpu_bytes_per_s: float
    name: str  # spec, measured-best, idle or contended
    inter_node_bytes_per_s: float | None = None
    node_size: int = 8

    def capacity(self, source, target):
        if source // self.node_size != target // self.node_size and self.inter_node_bytes_per_s is not None:
            return self.inter_node_bytes_per_s
        return self.per_gpu_bytes_per_s


def segment_bytes(segment, *, dtype_bytes: int = 14) -> float:
    """Recovery payload: bf16 model (2), fp32 master (4) and two fp32 Adam moments (8)."""
    shape = segment.logical_shape
    if segment.partition_dim is None:
        numel = 1
        for dim in shape:
            numel *= dim
        return numel * dtype_bytes
    others = 1
    for idx, dim in enumerate(shape):
        if idx != segment.partition_dim:
            others *= dim
    return segment.reduced_axis_length * segment.partition_stride * others * dtype_bytes


def migration_bytes_by_phase(
    plan: MigrationPlan,
    weights: dict | None = None,
    *, track: BwTrack | None = None,
) -> dict[str, dict[int, dict[str, float]]]:
    """``{phase: {rank: {"in": bytes, "out": bytes}}}``; SELF segments omitted.

    SELF is a no-op self migration — nothing moves — so it contributes no
    bytes to any resource. ``weights`` (semantic id -> multiplicity, default
    1) prices one representative segment for every layer it stands for.
    Supplying a track accumulates transfer seconds on each endpoint instead.
    """
    per_phase: dict[str, dict[int, dict[str, float]]] = {}
    for segment in plan.segments:
        name = segment.source_class  # plain string: self | intra_replica | donor
        if name == "self":
            continue
        phase = INTRA_PHASE if name == "intra_replica" else DONOR_PHASE
        bucket = per_phase.setdefault(phase, {})
        nbytes = segment_bytes(segment)
        if weights is not None:
            nbytes *= weights.get(segment.semantic_id, 1)
        if track is not None:
            nbytes /= track.capacity(segment.source_rank, segment.target_rank)
        source = bucket.setdefault(int(segment.source_rank), {"in": 0.0, "out": 0.0})
        target = bucket.setdefault(int(segment.target_rank), {"in": 0.0, "out": 0.0})
        source["out"] += nbytes
        target["in"] += nbytes
    return per_phase


def t_tr_cut(plan: MigrationPlan, track: BwTrack, weights: dict | None = None) -> float:
    """L1 transfer lower bound: per-resource cut, phases summed (§4-1).

    Per phase, ``T >= max_r max(bytes_in_r, bytes_out_r) / C_r`` — the
    per-direction maximum is the admissible form under independent duplex
    engines; serializing both directions only ever takes longer. ``weights``
    as in :func:`migration_bytes_by_phase`.
    """
    per_phase = migration_bytes_by_phase(plan, weights, track=track)
    total = 0.0
    for _phase, ranks in per_phase.items():
        worst = 0.0
        for _rank, entry in ranks.items():
            worst = max(worst, entry["in"], entry["out"])
        total += worst
    return total


def t_tr_measured(plan: MigrationPlan, bytes_per_s: float) -> float:
    """L2 transfer estimate: aggregate bytes over the measured track curve."""
    per_phase = migration_bytes_by_phase(plan)
    total_bytes = sum(
        entry["in"] for ranks in per_phase.values() for entry in ranks.values()
    )
    return total_bytes / bytes_per_s


def replica_time_linear(stage_taus: Iterable[tuple[float, float]]) -> ReplicaTimeModel:
    """Linearize one replica's step time from per-stage (tau_f, tau_b) pairs.

    ``t(b) = fill + b * per`` with ``per`` the bottleneck stage's fwd+bwd and
    ``fill`` the pipeline's non-overlappable remainder (§3-3 t_i(b) model).
    """
    periods = [tau_f + tau_b for tau_f, tau_b in stage_taus]
    per = max(periods)
    fill = sum(periods) - per
    return ReplicaTimeModel(fill=fill, per=per)


def t_rec_capcheck(models, total_microbatches: int):
    """Cap-check the recovery split: exact min-max over healthy replicas."""
    alloc = allocate_microbatches(models, total_microbatches)
    worst = max(model(b) for model, b in zip(models, alloc))
    return alloc, worst


@dataclass(frozen=True)
class RModel:
    """Credit-aware R composition for one fault context."""

    w_const_s: float
    rho_overlap: float
    z_i_s: float
    group_create_s_by_size: dict[int, float] = field(default_factory=dict)
    recovery_step_s: float | None = None
    transfer_track: BwTrack | None = None
    reuse_groups: bool = False

    def __post_init__(self):
        if not 0.0 <= self.rho_overlap <= 1.0:
            raise ValueError(
                f"rho_overlap must be within [0, 1], got {self.rho_overlap}"
            )

    def transfer_s(self, plan, weights, *, fallback_track):
        return t_tr_cut(plan, self.transfer_track or fallback_track, weights)

    def group_cost(self, source, target):
        """Sum per-size creation latency for the exact runtime namespaces.

        The current globally ordered creator runs new_group calls serially.
        When an exact size was not probed, use the next larger probed size,
        clamping outside the measured range.
        """
        if not self.group_create_s_by_size:
            return 0.0
        from megatron.core.nonuniform_parallel import NonuniformParallelRuntime

        def keys(layout):
            groups = NonuniformParallelRuntime._process_group_specs_by_namespace(
                layout.build_topology(untied_embeddings=True)
            )
            return {(ns, ranks) for ns, specs in groups.items() for ranks in specs}

        new = keys(target)
        if self.reuse_groups:
            new -= keys(source)
        sizes = sorted(self.group_create_s_by_size)
        return fsum(
            self.group_create_s_by_size[next((s for s in sizes if s >= len(ranks)), sizes[-1])]
            for _, ranks in new
        )

    def r_wall(self, *, w_var_s: float, t_rec: float, t_tr: float) -> float:
        return (
            self.w_const_s
            + w_var_s
            + t_rec
            + t_tr
            - self.rho_overlap * min(t_rec, t_tr)
        )

    def credited_r(
        self, *, w_var_s: float, t_rec: float, t_tr: float, gbs: int, q: float | None
    ) -> float:
        wall = self.r_wall(w_var_s=w_var_s, t_rec=t_rec, t_tr=t_tr) + self.z_i_s
        return credited_r(r_wall=wall, gbs=gbs, q=q)


def admissible_check(t_lb: float, t_true: float, *, context: str = "") -> None:
    """Assert helper used by tests: a lower bound must never exceed truth."""
    if t_lb > t_true + 1e-9:
        raise AssertionError(
            f"inadmissible lower bound ({context}): {t_lb} > {t_true}"
        )


__all__ = [
    "BwTrack",
    "RModel",
    "INTRA_PHASE",
    "DONOR_PHASE",
    "admissible_check",
    "migration_bytes_by_phase",
    "replica_time_linear",
    "segment_bytes",
    "t_rec_capcheck",
    "t_tr_cut",
    "t_tr_measured",
]
