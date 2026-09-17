# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Admissible utility upper bounds over the candidate shape space.

One ``BoundsTables`` is built per compile; ``utility_ub`` then bounds, for any
complete shape, the fault-cycle utility of EVERY realization of that shape —
placement, record, and residual store included. The bound only needs to never
under-estimate (admissibility); looseness costs search speed, never
correctness. Components:

* Per-layer stage-time lower bound ``a_lb(tp)``: the roofline floor when the
  Tier-1 GEMM-floor table is populated — ``layer_flops *
  gemm_floor_seconds(tp) / ref_flops``, time semantics so
  ``timing_for_tp``'s linear 1/tp extrapolation is the physical floor
  direction for sharded GEMM work at UNPROBED tp sizes — CAPPED at the
  compute table through the SAME resolver scoring uses
  (``resolve_stage_compute`` reads ``compute_seconds_by_tp``, never the
  floor table, and the two tables carry no size ordering at unprobed
  sizes); without a floor table the compute table is the bound, which
  reproduces the pre-refactor arithmetic exactly. On top of the compute
  floor: ``collective(tp) + min_p2p`` when the collective is positive
  (charged as 0.0 unless the profile lists every link class, mirroring
  ``stage_link_overheads``' unlisted-class default), else the bare
  ``collective(tp)``. ``pi >= 0`` gives ``pi_lb = 0``.
* The measured stage-cell floor: for ``(tp, link)`` cells the scoring side
  consumes through ``resolve_stage_compute``, the cell IS the exact
  per-layer cost (it was timed with the group's communication included), so
  the floor follows the scoring branch per link — the cell when measured,
  else the cell-less scoring fallback's own lower bound ``compute(tp) +
  collective(tp)`` (there ``psi >= 1`` inflates the collective, never
  deflates it) — and takes the MIN over the reachable links, since a
  placement's stage may sit on any of them. The synthetic unit is NOT
  maxed on top: a cell measured faster than the model would make that max
  exceed the exact per-layer cost and prune the true optimum. A reachable
  link WITHOUT a cell is floored at the arithmetic it would actually run,
  never above it. ``reachable_tp_links`` names the classes the compile's
  topology can span (``physical_topology.reachable_link_classes``);
  ``None`` conservatively floors over every class. With no cells at a tp
  size the term is absent and the unit equals the pre-cell arithmetic
  bit-for-bit.
* Replica-time lower bound ``T_r >= max_s(cut_s * a_lb(tp_s))``; the
  microbatch split ``m_r`` is structural (a pure function of the shape and
  ``M``, replicated by ``microbatch_split`` and pinned bit-for-bit against
  ``materialize``), so the bottleneck lower bound
  ``max_r(m_r * T_r^lb)`` is tight up to the stage-time floor.
* ``q_post_ub`` is MEASUREMENT-FREE: the bound is the roofline floor
  alone. A real measurement can exceed the analytical roofline (the model
  is low-fidelity, not an upper bound on the hardware), so the former
  raise-only measured ceiling was removed — a measured candidate the
  search never materialized is kept sound by the template-directed
  measurement queries (``query.py`` / ``tasks.MeasurementQueryTask``)
  instead: every measured identity a record's space could realize is
  either materialized (its exact score competes) or covered by an open
  query task whose U^E bound dominates what the measurement could serve.
  Measurement gaps degrade to drain cost, never to unsoundness.
* The recovery-time floor on the certify path is
  :func:`recovery_floor_lb` — ``max(F + bytes_lb / beta_ub, r_const)``
  with ``F`` the measured fixed recovery constant
  (``communicator + restart + warmup``, the scoring estimate's own
  additive terms) and ``r_const`` the PROVEN recovery-time floor
  (``RecoveryProfile.recovery_time_lb``, 0.0 until a calibration on the
  target platform measures destroy-rebuild, group rebuild, state
  transfer, the recovery step and background cleanup). The ``max``
  composition mirrors the scoring side exactly: ``r_hat =
  max(migration_bytes / bw_eff + F, recovery_time_lb)`` (``perf_models.r_hat``),
  and every term of the bound is dominated term-by-term — ``bytes_lb <=
  migration_bytes`` (transportation floor), ``beta_ub >= bw_eff``
  (drop-the-term when the bandwidth table is partial), and ``r_const <=
  recovery_time_lb <= r_hat`` — so the floor never exceeds the scored
  recovery time of any realization. The old additive form
  ``r_const + bytes_lb / beta_ub`` is NOT admissible when the proven
  floor dominates: with ``F = 0``, a positive transfer term and
  ``recovery_time_lb = 10`` the scoring side serves ``10`` while the
  additive form certifies against ``11`` — pruning the true optimum.
  TRANSFER-FREE in the other direction: ``r_const`` itself is a
  fixed-parts floor; the transfer term rides on ``F`` (the scoring
  estimate's own additive face), never on top of ``r_const``, so a
  transfer-inclusive ``r_const`` would double-count the bytes.
  ``communicator``/``restart``/``warmup`` are MEASURED calibration
  values on the same probe that prices the score — same source, same
  object, so the additive half composes — and utility ``q_post *
  E[(C-r)^+]`` is increasing in ``q_post`` and decreasing in ``r``, so
  the relaxations compose.
  The priced ``r`` is the EQUIVALENT TRAINING INTERRUPTION
  ``[R_wall - G_rec/Q_post]+`` (``portfolio.utility``): for candidates
  whose pause produces progress (a fully-unchanged replica recovers as
  healthy contributors and reruns one live-gradient iteration), the served
  ``r`` is BELOW the wall clock — the credit ``G_rec/Q_post`` can push the
  model's ``r`` below any additive floor, so a floor-only erl factor
  UNDER-estimates such a candidate's model utility and the strict skip
  could discard the true argmax. The erl factor is therefore the
  credit-corrected two-term bound of :func:`credit_factor_ub`: erl
  re-evaluated at ``max(0, r_floor - G/q_ub)`` (the credit at the bound's
  own ``q_ub``, admissible because ``J(q) = q*erl([R_wall - G/q]+)`` is
  non-decreasing in ``q`` on the certified region — exact for the
  Weibull k=1 default, where ``dJ/dq = S(u)*(eta - G/q)`` — and the
  region-A term ``min(q_ub, G/r_floor)*MTTF`` bounds the clamped regime
  ``R_wall <= G/q`` with no monotonicity assumption at all), guarded by
  the sanity regime ``r_floor <= MTTF/4`` for ``k != 1``.
* The multiplicative ``(1 + 1e-6)`` slack covers the ~1e-9 series/Lentz seam
  of ``expected_residual_life``; it is applied only to the bound, never to
  exact values, so a larger slack is merely slower, never unsound.

The bound is sigma-independent: one value per shape serves every record.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from megatron.core.recovery_decision.fault_cycle import FaultModel, expected_residual_life
from megatron.core.recovery_decision.measurement import MeasurementTable
from megatron.core.recovery_decision.perf_models import RecoveryProfile, timing_for_tp
from megatron.core.recovery_decision.physical_topology import LinkClass
from megatron.core.recovery_decision.primitive_profiler import GEMM_FLOOR_REF_FLOPS
from megatron.core.recovery_decision.shape_space import (
    Shape,
    largest_remainder_split,
    replica_capacity,
)

FP_SLACK = 1.0 + 1e-6


def bytes_lb(source_counts: Counter, target_counts: Counter, shard_bytes) -> float:
    """LP-dual transportation floor on one (source, shape) pair's migration bytes.

    The transportation problem ships the surviving ranks' source classes into
    the target shape's class slots; moving a rank into target class ``t``
    costs ``shard_bytes(t)`` (the exact per-rank shard ``estimate_migration_bytes``
    charges), and staying put costs nothing. The dual solution ``y_t =
    shard_bytes(t)`` is feasible for every demand class ``t`` (``y_t ≤
    cost(s, t)`` for all ``s ≠ t``, with equality), so its objective — the
    per-class sum of SHORTFALLS times their shard bytes — is a lower bound:

        Σ_t max(0, cnt_tgt(t) − cnt_src(t)) · shard_bytes(t)

    The shortfall total equals the classic mismatch floor (at most
    ``cnt_src(s)`` ranks can stay in class ``s``), but the pricing is
    per-class instead of the minimum shard, so this dominates the old
    minimum-shard floor pointwise. Pure shape arithmetic; deterministic
    iteration over ``target_counts`` with a fixed summation order. Tiers
    through the tier-B certify bound per record — the target class keys
    carry absolute layer offsets, so this bound is per member and never
    fold-truncated.
    """

    total = 0.0
    for owner_class, count in target_counts.items():
        deficit = count - source_counts.get(owner_class, 0)
        if deficit > 0:
            total += deficit * shard_bytes(owner_class)
    return total


def beta_ub(profile: RecoveryProfile) -> float:
    """Bound-side bandwidth resolver: max over covered classes, drop-the-term if partial.

    Any placement's effective bandwidth is ``bw_for_link(max_link)`` ≤ the
    table max, so the max is admissible whenever every class is covered; a
    MISSING class could be faster than everything measured, so the bytes
    term is dropped entirely (β → ∞) — the same defensive posture as the
    ``min_p2p`` guard, and the reason zero-coverage bounds equal
    constants-only bounds bit-for-bit. The scoring path keeps ``bw_eff``'s
    strict raise: scoring must not lie.
    """

    bandwidths = []
    for link in LinkClass:
        try:
            value = float(profile.bw_for_link(link))
        except KeyError:
            return math.inf
        if not math.isfinite(value) or value <= 0.0:
            return math.inf
        bandwidths.append(value)
    return max(bandwidths)


def recovery_floor_lb(tables: BoundsTables, bytes_lb_value: float) -> float:
    """The tier-B certify recovery-time floor: ``max(F + bytes_lb/β_ub, r_const)``.

    The bound-side mirror of the scoring side's own ``r_hat`` composition
    (``perf_models.r_hat``): ``max(migration_bytes/bw_eff + F,
    recovery_time_lb)`` with the SAME fixed constant ``F``
    (``tables.fixed_recovery_const`` = communicator + restart + warmup, one
    calibration source). Every term is dominated from below — ``bytes_lb <=
    migration_bytes`` (the transportation floor), ``beta_ub >= bw_eff`` (a
    partial bandwidth table drops the term through ``β_ub = inf``, and
    ``x / inf == 0.0`` exactly), ``r_const <= recovery_time_lb`` — so the
    max never exceeds the scored recovery time of any realization, which is
    what the strict SC2 skip needs. The old additive form
    ``r_const + bytes_lb/β_ub`` certifies against ``r_const + transfer``
    even when the scored floor is ``recovery_time_lb`` alone — inadmissible
    whenever the proven floor dominates the additive estimate. Under zero
    coverage (``F = r_const = 0.0``) the value is the bare transfer term,
    bit-identical to the old form. One return expression, pinned by the
    F5 AST lint: max(Add(F, Div(bytes, β)), r_const).
    """

    # β_ub = inf → ``x / inf == 0.0`` exactly: the term drops, bit-for-bit.
    return max(tables.fixed_recovery_const + bytes_lb_value / tables.beta_ub, tables.r_const)


@dataclass(frozen=True)
class BoundsTables:
    """Per-compile bound inputs: per-TP stage-time floors and fixed terms.

    ``micro_batch_size`` bridges the stage-time floors to the SAMPLES-per-second
    unit every throughput in this package uses (see ``perf_models``). The
    Weibull parameters ride along so the credit-corrected erl factor (see
    :func:`credit_factor_ub`) can be evaluated at arbitrary ``r``; ``erl_lb``
    stays as the plain floor factor ``erl(r_const)`` for diagnostics.
    ``fixed_recovery_const`` is the measured fixed-recovery constant ``F``
    (communicator + restart + warmup) the tier-B certify floor composes its
    transfer term on — see :func:`recovery_floor_lb`.
    """

    stage_unit_lb: dict[int, float]
    erl_lb: float
    r_const: float
    beta_ub: float
    fixed_recovery_const: float = 0.0
    micro_batch_size: int = 1
    weibull_k: float = 1.0
    weibull_eta: float = 3600.0
    mttf: float = 0.0

    def fault_model(self) -> FaultModel:
        """The fault model these tables were built under."""

        return FaultModel(float(self.weibull_k), float(self.weibull_eta))

    def mean_time_to_failure(self) -> float:
        return self.fault_model().mean_time_to_failure()

    @classmethod
    def build(
        cls,
        *,
        profile: RecoveryProfile,
        measurement: MeasurementTable,
        fault_model: FaultModel,
        num_ranks: int,
        micro_batch_size: int = 1,
        layer_flops: float | None = None,
        reachable_tp_links: frozenset[LinkClass] | None = None,
    ) -> "BoundsTables":
        collective_by_tp = profile.collective_seconds_by_tp
        default_collective = 0.0
        compute_by_tp = profile.compute_seconds_by_tp
        default_compute = 1.0
        links = sorted(LinkClass) if reachable_tp_links is None else sorted(reachable_tp_links)
        p2p_by_link = {
            LinkClass(link): float(value) for link, value in profile.p2p_seconds_by_link.items()
        }
        # ``stage_link_overheads`` reads unlisted link classes as 0.0, so the
        # stage floor may charge the measured minimum only when every class is
        # listed — otherwise the floor could exceed the exact stage time and
        # under-estimate utilities (an inadmissible bound).
        min_p2p = min(p2p_by_link.values()) if set(p2p_by_link) == set(LinkClass) else 0.0
        floor_by_tp = dict(profile.gemm_floor_seconds_by_tp)
        if floor_by_tp and layer_flops is None:
            raise ValueError(
                "a populated GEMM-floor table requires layer_flops (the roofline floor "
                "converts reference-GEMM seconds to a per-layer stage floor through it)"
            )

        stage_unit_lb = {}
        cells = profile.stage_cell_seconds
        for tp_size in range(1, num_ranks + 1):
            compute_table = timing_for_tp(compute_by_tp, tp_size, default_compute, scale=True)
            if floor_by_tp:
                # The scoring side resolves per-layer compute through the
                # COMPUTE table (``resolve_stage_compute``) — never through
                # the floor table — so the roofline floor is admissible only
                # where it does not exceed that arithmetic: two different
                # tables (and their nearest-size fallbacks) carry no size
                # ordering, and a floor above the scored compute would prune
                # the true optimum.
                roofline = (
                    layer_flops
                    * timing_for_tp(floor_by_tp, tp_size, default_compute, scale=True)
                    / GEMM_FLOOR_REF_FLOPS
                )
                compute = min(roofline, compute_table)
            else:
                compute = compute_table
            collective = timing_for_tp(collective_by_tp, tp_size, default_collective, scale=False)
            unit = compute + (collective + min_p2p if collective > 0.0 else collective)
            # The measured-cell floor follows the SCORING side's own branch:
            # a reachable link's exact per-layer cost is its cell when
            # measured (the cell replaces the synthesized term there — it
            # was timed with the group's communication included), else the
            # cell-less fallback's floor ``compute + collective`` (``psi >=
            # 1`` inflates the collective there, never deflates it). The
            # min over reachable links therefore floors every placement the
            # topology can assign; maxing the synthetic unit on top would
            # exceed a cell measured FASTER than the model and prune the
            # true optimum.
            covered = {
                link: cells[(tp_size, link)] for link in links if (tp_size, link) in cells
            }
            if covered:
                unit = min(covered.get(link, compute_table + collective) for link in links)
            stage_unit_lb[tp_size] = unit
        # The bound-side recovery-time floor is the PROVEN one, not the
        # scoring estimate: a bound must never exceed the real equivalent
        # interruption, and the probe-derived heuristics are not proven.
        # Uncalibrated it is 0.0 — loose, hence slower, never unsound.
        r_const = float(profile.recovery_time_lb)
        # The scoring estimate's own additive fixed terms, measured by the
        # same calibration: ``recovery_floor_lb`` reuses them so the certify
        # floor mirrors ``r_hat``'s max composition term for term.
        fixed_recovery_const = (
            float(profile.communicator_seconds)
            + float(profile.restart_seconds)
            + float(profile.warmup_seconds)
        )
        return cls(
            stage_unit_lb=stage_unit_lb,
            erl_lb=expected_residual_life(r_const, fault_model),
            r_const=r_const,
            beta_ub=beta_ub(profile),
            fixed_recovery_const=fixed_recovery_const,
            micro_batch_size=micro_batch_size,
            weibull_k=fault_model.k,
            weibull_eta=fault_model.eta,
            mttf=fault_model.mean_time_to_failure(),
        )


def microbatch_split(shape: Shape, total_microbatches: int) -> list[int]:
    """The production capacity split (``shape_space.largest_remainder_split``) on a raw shape.

    Capacity ratios come from the profile tuples, so the split matches the
    materialized layout's bit-for-bit (pinned by tests) without materializing.
    """

    capacities = [replica_capacity(profile.cut, profile.sizes) for profile in shape.profiles]
    return largest_remainder_split(capacities, total_microbatches)


def q_post_ub(shape: Shape, total_microbatches: int, tables: BoundsTables) -> float:
    """Upper-bound the post-recovery throughput of every realization of ``shape``.

    In effective training SAMPLES per second, like every throughput in the
    package: the stage-time floor gives MICROBATCH SLOTS per second
    (``M / bottleneck``), so the roofline term scales it by the samples a
    microbatch carries to reach a comparable unit. The bound reads nothing
    from the measurement table — a measured throughput above this roofline
    is exactly what the directed measurement queries exist to surface.
    """

    unit = tables.stage_unit_lb
    microbatches = microbatch_split(shape, total_microbatches)
    bottleneck_lb = max(
        count * max(layers * unit[size] for size, layers in zip(profile.sizes, profile.cut))
        for count, profile in zip(microbatches, shape.profiles)
    )
    if not math.isfinite(bottleneck_lb) or bottleneck_lb <= 0.0:
        return math.inf
    return total_microbatches * tables.micro_batch_size / bottleneck_lb


def credit_factor_ub(
    tables: BoundsTables, *, r_floor: float, q_ub: float, credit_samples: float
) -> float:
    """The credit-corrected erl factor: an upper bound on ``erl(r_true)``.

    The utility prices ``J = q * erl([R_wall - G/q]+)`` with the pause
    progress ``G`` (one target iteration, in samples) credited against the
    wall. Two regimes, each bounded with no assumption the other needs:

    * clamped regime ``R_wall <= G/q``: ``J = q*MTTF`` with ``q <= q_ub``
      and ``q <= G/R_wall <= G/r_floor`` — bounded by
      ``min(q_ub, G/r_floor) * MTTF``, exact for every Weibull shape;
    * positive regime: ``J`` is non-decreasing in ``q`` (for the k=1
      default, ``dJ/dq = S(u)*(eta - G/q)`` and the guard below keeps
      ``G/q <= MTTF = eta``; k != 1 additionally requires the sanity
      regime ``r_floor <= MTTF/4``, enforced below), so evaluating the
      credit at ``q_ub`` and the wall at ``r_floor`` dominates:
      ``J <= q_ub * erl(max(0, r_floor - G/q_ub))``.

    Returns the FACTOR (the ``q_ub`` multiplier): ``max`` of the two
    terms, never below ``erl(max(0, r_floor - G/q_ub))`` and never above
    ``MTTF``. Under ``r_floor == 0`` both terms are exactly ``MTTF``, so
    the uncalibrated bound is bit-identical to the old ``erl(0)`` factor.
    """

    mttf = tables.mean_time_to_failure()
    model = tables.fault_model()
    if r_floor <= 0.0:
        return mttf
    if model.k != 1.0 and r_floor > mttf / 4.0:
        # Sanity regime for the non-exact shapes: recovery rivaling the
        # fault-free scale is not a configuration these bounds certify.
        return mttf
    credit_at_bound = credit_samples / q_ub if q_ub > 0.0 else math.inf
    tight = expected_residual_life(max(0.0, r_floor - credit_at_bound), model)
    clamped = min(q_ub, credit_samples / r_floor) * mttf
    return max(tight, clamped / q_ub if q_ub > 0.0 else mttf)


# The step grid the kernel and the eager scan share: the factor is
# non-increasing in q, so a left-endpoint step table dominates it
# everywhere while staying bit-identical between the Python reference and
# the Rust kernel (both read the SAME grid — the differential tests pin
# the two implementations equal to the last bit).
_FACTOR_GRID_POINTS = 256
_FACTOR_GRID_Q_MIN = 1.0e-6
_FACTOR_GRID_Q_MAX = 1.0e9
_FACTOR_GRID_CACHE: dict = {}


def erl_factor_grid(
    tables: BoundsTables, *, total_microbatches: int
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """The step grid of :func:`credit_factor_ub` over ``q`` for one space.

    ``credit_samples = total_microbatches * micro_batch_size`` fixes the
    curve; the grid samples it log-spaced (plus the exact ``q=0`` point,
    where the factor is ``MTTF``), forces the non-increasing order the
    step lookup relies on, and is deterministic — same tables and space,
    same floats, in every process. Memoized per (tables identity, space):
    each point prices one erl evaluation, and the eager scan reads the
    grid once per shape.

    DELIBERATE ASYMMETRY (do not "fix"): the grid — the tier-A and stream
    bound — evaluates the factor at the plain proven floor ``r_const``,
    while the per-record tier-B certify bound (``search.absent_bound_ub``)
    re-evaluates at the tighter :func:`recovery_floor_lb` combination.
    Both are admissible (``r_const`` is the looser floor); pinning the
    grid to ``r_const`` keeps the kernel's emitted stream, its golden
    tables and every bound-order contract stable across calibrations.
    Tightening this grid to the tier-B floor would re-order the stream and
    break the golden surfaces for no certification gain.
    """

    import math as _math

    key = (id(tables), total_microbatches)
    cached = _FACTOR_GRID_CACHE.get(key)
    if cached is not None and cached[0] is tables:
        return cached[1]
    credit = float(total_microbatches * tables.micro_batch_size)
    span = _math.log(_FACTOR_GRID_Q_MAX / _FACTOR_GRID_Q_MIN)
    qs = [0.0] + [
        _FACTOR_GRID_Q_MIN * _math.exp(span * index / (_FACTOR_GRID_POINTS - 1))
        for index in range(_FACTOR_GRID_POINTS)
    ]
    factors = [
        credit_factor_ub(tables, r_floor=tables.r_const, q_ub=q, credit_samples=credit)
        for q in qs
    ]
    factors[0] = tables.mean_time_to_failure()  # q=0: the factor is MTTF exactly
    # Safety of the step lookup: the value served for q in [q_i, q_{i+1})
    # is f_i, which must dominate the true factor — a non-increasing f.
    running = factors[0]
    for index in range(1, len(factors)):
        running = min(running, factors[index])
        factors[index] = running
    grid = (tuple(qs), tuple(factors))
    _FACTOR_GRID_CACHE[key] = (tables, grid)
    return grid


def clear_factor_grid_cache() -> None:
    """Drop the per-compile factor grids (semantically neutral; bounds rebuild on demand)."""

    _FACTOR_GRID_CACHE.clear()


def erl_factor_at(grid: tuple[tuple[float, ...], tuple[float, ...]], q: float) -> float:
    """Step-lookup the credit-corrected factor at ``q`` (never below the exact one)."""

    qs, factors = grid
    if q <= qs[0]:
        return factors[0]
    low, high = 0, len(qs)
    while low < high:
        mid = (low + high) // 2
        if qs[mid] <= q:
            low = mid + 1
        else:
            high = mid
    return factors[low - 1]


def utility_ub(shape: Shape, total_microbatches: int, tables: BoundsTables) -> float:
    """Upper-bound the fault-cycle utility of every realization of ``shape``.

    The erl factor is the credit-corrected step grid (the SAME grid the
    Rust kernel reads — the quotient differential tests pin the eager scan
    and the kernel bit-equal), so a candidate whose recovery pause
    produces training progress is bounded by ``erl`` evaluated with its
    credit subtracted, never by the raw additive floor alone.
    """

    q_ub = q_post_ub(shape, total_microbatches, tables)
    factor = erl_factor_at(erl_factor_grid(tables, total_microbatches=total_microbatches), q_ub)
    return q_ub * factor * FP_SLACK


__all__ = [
    "BoundsTables",
    "beta_ub",
    "bytes_lb",
    "clear_factor_grid_cache",
    "credit_factor_ub",
    "erl_factor_at",
    "erl_factor_grid",
    "microbatch_split",
    "q_post_ub",
    "recovery_floor_lb",
    "utility_ub",
]
