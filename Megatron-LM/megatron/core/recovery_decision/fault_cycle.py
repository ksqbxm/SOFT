# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Pure-standard-library fault-cycle objective for recovery decisions."""

from __future__ import annotations

import math
from dataclasses import dataclass

_EPSILON = 1.0e-15
_MAX_ITERATIONS = 10_000
_TINY = 1.0e-300


def upper_incomplete_gamma(s: float, x: float) -> float:
    """Return the upper incomplete gamma function ``Gamma(s, x)``.

    The implementation uses the lower-gamma series for ``x < s + 1`` and
    Lentz's continued fraction for the upper tail otherwise.  Keeping this
    implementation local makes the online decision path independent of scipy.
    """

    if not math.isfinite(s) or s <= 0.0:
        raise ValueError("s must be finite and positive")
    if not math.isfinite(x) or x < 0.0:
        raise ValueError("x must be finite and non-negative")
    gamma_s = math.gamma(s)
    if x == 0.0:
        return gamma_s

    exponential = math.exp(-x + s * math.log(x))
    if x < s + 1.0:
        total = 1.0 / s
        term = total
        for iteration in range(1, _MAX_ITERATIONS + 1):
            term *= x / (s + iteration)
            total += term
            if abs(term) <= abs(total) * _EPSILON:
                break
        else:
            raise ArithmeticError("lower incomplete gamma series did not converge")
        return max(0.0, gamma_s - exponential * total)

    b = x + 1.0 - s
    c = 1.0 / _TINY
    d = 1.0 / max(abs(b), _TINY)
    if b < 0.0:
        d = -d
    fraction = d
    for iteration in range(1, _MAX_ITERATIONS + 1):
        coefficient = -iteration * (iteration - s)
        b += 2.0
        d = coefficient * d + b
        if abs(d) < _TINY:
            d = _TINY
        c = b + coefficient / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        delta = d * c
        fraction *= delta
        if abs(delta - 1.0) <= _EPSILON:
            break
    else:
        raise ArithmeticError("upper incomplete gamma continued fraction did not converge")
    return max(0.0, exponential * fraction)


@dataclass(frozen=True)
class FaultModel:
    """Weibull fault-free-window model with shape ``k`` and scale ``eta``."""

    k: float
    eta: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.k) or self.k <= 0.0:
            raise ValueError("Weibull shape k must be finite and positive")
        if not math.isfinite(self.eta) or self.eta <= 0.0:
            raise ValueError("Weibull scale eta must be finite and positive")

    def mean_time_to_failure(self) -> float:
        """Return the Weibull mean time to failure."""

        return self.eta * math.gamma(1.0 + 1.0 / self.k)


def expected_residual_life(r: float, model: FaultModel) -> float:
    """Return ``E[(C-r)^+]`` for a Weibull fault-free window ``C``."""

    if not math.isfinite(r) or r < 0.0:
        raise ValueError("recovery time r must be finite and non-negative")
    if r == 0.0:
        return model.mean_time_to_failure()
    scaled = (r / model.eta) ** model.k
    return (model.eta / model.k) * upper_incomplete_gamma(1.0 / model.k, scaled)


def fault_cycle_gain(q: float, r: float, model: FaultModel) -> float:
    """Return fault-cycle utility ``q * E[(C-r)^+]``."""

    if not math.isfinite(q) or q < 0.0:
        raise ValueError("post-recovery throughput q must be finite and non-negative")
    return q * expected_residual_life(r, model)


__all__ = ["FaultModel", "expected_residual_life", "fault_cycle_gain", "upper_incomplete_gamma"]
