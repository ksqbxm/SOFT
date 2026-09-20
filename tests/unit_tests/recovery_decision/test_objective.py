"""Objective function tests (design doc §2): J = Q * H(R), credited R.

Covers: the exponential hazard's closed form vs numeric integration, general
monotone hazards, credited accounting (G_rec = B iff the healthy set is
nonempty), and the W exact-cancellation identity in log comparisons.
"""

import math

import pytest
from megatron.core.recovery_decision.objective import (ExponentialHazard,
                                                       credited_r,
                                                       log_j_exponential)


class TestExponentialHazard:
    def test_closed_form_matches_numeric_expectation(self):
        lam = 1.0 / 120.0
        h = ExponentialHazard(rate=lam)
        for r in (0.0, 5.0, 60.0, 500.0):
            numeric = quad(lambda c, r=r: max(c - r, 0.0) * lam * math.exp(-lam * c), 0, 5000)
            assert h.h(r) == pytest.approx(numeric, rel=1e-3), r

    def test_monotone_decreasing(self):
        h = ExponentialHazard(rate=1 / 30)
        values = [h.h(r) for r in (0, 1, 10, 100)]
        assert all(a >= b for a, b in zip(values, values[1:]))

    def test_log_j_linear_in_r(self):
        h = ExponentialHazard(rate=1 / 120)
        got = log_j_exponential(q=3.0, r=10.0, hazard=h)
        assert got == pytest.approx(math.log(3.0) - (10.0 / 120.0))


class TestCreditedR:
    def test_credit_equals_step_time_when_healthy(self):
        # G_rec = B and Q = B / T_step  ⟹  credit = T_step.
        r = credited_r(r_wall=8.0, gbs=32, q=32 / 5.366)
        assert r == pytest.approx(max(8.0 - 5.366, 0.0))

    def test_clamped_at_zero(self):
        r = credited_r(r_wall=2.0, gbs=32, q=32 / 5.366)
        assert r == 0.0

    def test_no_credit_when_no_healthy_replicas(self):
        # Callers pass q = None for the empty healthy set: no credit at all.
        r = credited_r(r_wall=8.0, gbs=32, q=None)
        assert r == 8.0


class TestWExactCancellation:
    def test_log_comparison_invariant_to_w(self):
        # The pruning comparison log U - log J* must not depend on the
        # candidate-independent W added to both m-low and the incumbent's R.
        lam = 1 / 120
        h = ExponentialHazard(rate=lam)
        for w in (0.0, 1.7, 30.0):
            gap_zero = (
                log_j_exponential(q=2.5, r=4.0 + w, hazard=h)
                - log_j_exponential(q=2.0, r=9.0 + w, hazard=h)
            )
            if w == 0.0:
                baseline = gap_zero
            else:
                assert gap_zero == pytest.approx(baseline, abs=1e-12)


def quad(f, lo, hi, steps=200000):
    total = 0.0
    dt = (hi - lo) / steps
    for i in range(steps):
        total += f(lo + (i + 0.5) * dt) * dt
    return total
