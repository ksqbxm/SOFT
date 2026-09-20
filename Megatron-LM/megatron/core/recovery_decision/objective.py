"""Objective and accounting (design doc §2, frozen form).

``J(p) = Q(p) * H(R(p))`` with ``H(r) = E[(C - r)+]`` defined for any
monotone-decreasing hazard; the algorithm body stays hazard-generic and the
exponential special case (the fault injector's model, fact D) collapses all
comparisons to ``log Q - lambda * R`` linear arithmetic in which the
candidate-independent ``W`` cancels exactly — so measured W may sit on both
sides of a pruning comparison at zero cost to correctness (§2-2).

Credited accounting (fact A): the recovery step completes the full global
window whenever the healthy set is nonempty, so
``R = [R_wall - G_rec / Q]+`` with ``G_rec = B``; an empty healthy set gets
no credit at all.
"""

import math
from typing import Protocol


class HazardModel(Protocol):
    """H(r) = E[(C - r)+], monotone decreasing in r."""

    def h(self, r: float) -> float: ...


class ExponentialHazard:
    """H(r) = exp(-lambda * r) / lambda (fault_injector's model)."""

    def __init__(self, *, rate: float):
        if rate <= 0:
            raise ValueError(f"hazard rate must be positive, got {rate}")
        self.rate = rate

    def h(self, r: float) -> float:
        if r <= 0:
            return 1.0 / self.rate
        return math.exp(-self.rate * r) / self.rate


def log_j_exponential(*, q: float, r: float, hazard: ExponentialHazard) -> float:
    """log J for the exponential special case (drop the -log(lambda) const).

    ``W`` and every other candidate-independent constant may be folded into
    ``r`` identically on both sides of a comparison — they cancel exactly.
    """
    return math.log(q) - hazard.rate * r


def credited_r(*, r_wall: float, gbs: int, q: float | None) -> float:
    """R = [R_wall - G_rec / Q]+ with G_rec = B iff the healthy set is nonempty.

    ``q=None`` encodes the empty healthy set (no credit, G_rec = 0).
    """
    if q is None or q <= 0:
        return max(r_wall, 0.0)
    return max(r_wall - gbs / q, 0.0)


def objective_value(*, q: float, r: float, hazard: HazardModel) -> float:
    """J = Q * H(R) for any hazard; use log_j_exponential when comparing."""
    return q * hazard.h(r)
