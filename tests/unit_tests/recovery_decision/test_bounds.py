"""Credit-aware lower bounds (design doc §2-2 / §4-2) and their admissibility.

The m-low region bound is what the outer ladder prunes on; its legitimacy
requires every component to be a true lower bound on the SAME strategy set
{p : Q_p >= a}. These tests brute-force random small strategy universes and
assert exactly that, for every threshold a — including the case where the
credit-free form (the v2.4 mistake the design doc reverted) would violate.
"""

import random

import pytest
from megatron.core.recovery_decision.bounds import CreditBounds
from megatron.core.recovery_decision.objective import credited_r


def random_universe(rng, n=8):
    """Synthetic strategies: (q, w_var, t_rec, t_tr, healthy_nonempty)."""
    return [
        (
            rng.uniform(1.0, 6.0),  # q
            rng.uniform(0.0, 2.0),  # w_var
            rng.uniform(0.5, 10.0),  # t_rec
            rng.uniform(0.0, 8.0),  # t_tr
            rng.random() > 0.15,  # healthy nonempty?
        )
        for _ in range(n)
    ]


GBS = 32
W_CONST = 1.5
BOUNDS = CreditBounds(gbs=GBS)


def true_r(strategy, *, w_const=W_CONST):
    q, w_var, t_rec, t_tr, healthy = strategy
    wall = w_const + w_var + t_rec + t_tr  # rho_overlap = 0 conservative case
    return credited_r(r_wall=wall, gbs=GBS, q=q if healthy else None)


class TestAdmissibility:
    def test_region_bound_never_exceeds_min_true_r(self):
        rng = random.Random(11)
        for _universe in range(300):
            strategies = random_universe(rng)
            trues = [true_r(s) for s in strategies]
            for a in (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 5.9):
                region = [
                    (s, r)
                    for s, r in zip(strategies, trues)
                    if s[0] >= a
                ]
                if not region:
                    continue
                min_true = min(r for _s, r in region)
                # Valid lower-bound inputs: minima over the region.
                t_rec_lb = min(s[2] for s, _r in region)
                t_tr_lb = min(s[3] for s, _r in region)
                m_low = BOUNDS.region_m_low(
                    t_rec_lb=t_rec_lb, t_tr_lb=t_tr_lb, a=a
                )
                assert m_low <= min_true + 1e-9, (a, m_low, min_true)

    def test_credit_free_form_would_violate(self):
        # The v2.4 mistake: max(T_rec^lb, T_tr^lb) WITHOUT the credit term is
        # not admissible under credited accounting — pin that the credited
        # form is strictly the one that holds.
        rng = random.Random(3)
        violations = 0
        checked = 0
        for _universe in range(300):
            strategies = random_universe(rng)
            trues = [true_r(s) for s in strategies]
            for a in (1.5, 2.5, 3.5):
                region = [(s, r) for s, r in zip(strategies, trues) if s[0] >= a]
                if not region:
                    continue
                min_true = min(r for _s, r in region)
                naive = max(
                    min(s[2] for s, _r in region), min(s[3] for s, _r in region)
                )
                checked += 1
                if naive > min_true + 1e-9:
                    violations += 1
        assert checked > 100 and violations > 10, (checked, violations)

    def test_candidate_bound_never_exceeds_true_r(self):
        rng = random.Random(5)
        for _universe in range(300):
            for s in random_universe(rng):
                q, _w_var, t_rec, t_tr, healthy = s
                r = true_r(s)
                cand = BOUNDS.candidate_r_lb(
                    t_rec_lb=t_rec, t_tr_lb=t_tr, q_lb=q
                )
                assert cand <= r + 1e-9
                if not healthy:
                    empty = BOUNDS.candidate_r_lb(
                        t_rec_lb=t_rec, t_tr_lb=t_tr, q_lb=None
                    )
                    assert empty <= r + 1e-9

    def test_branch_bound_with_frozen_healthy_set(self):
        rng = random.Random(7)
        bounds = CreditBounds(gbs=GBS, w_const_s=W_CONST)
        for _universe in range(200):
            for s in random_universe(rng):
                q, w_var, t_rec, t_tr, healthy = s
                r = true_r(s)
                if healthy:
                    m = bounds.branch_m_low(
                        w_var_s=0.0,
                        t_rec_lb=t_rec,
                        t_tr_lb=t_tr,
                        a_h=max(q, 1e-9),
                    )
                else:
                    m = bounds.branch_m_low_empty(t_tr_lb=t_tr)
                assert m <= r + 1e-9, (s, m, r)

    def test_three_part_synthesis_takes_max(self):
        m = CreditBounds.synthesize(
            hierarchical=1.0, template_byte=2.5, dp_relax=0.5
        )
        assert m == 2.5


class TestWHandling:
    def test_measured_w_on_both_sides_is_safe(self):
        # Region bound excludes W while branch includes it: the search may put
        # the measured W on both the m-low and incumbent sides (§2-2 note) —
        # the comparison outcome is invariant to W either way.
        bounds = CreditBounds(gbs=GBS, w_const_s=W_CONST)
        # Values chosen unclamped so the W offset is visible, not absorbed
        # by the positive part.
        m_region = BOUNDS.region_m_low(t_rec_lb=20.0, t_tr_lb=15.0, a=3.0)
        m_branch = bounds.branch_m_low(
            w_var_s=0.0, t_rec_lb=20.0, t_tr_lb=15.0, a_h=3.0
        )
        assert m_region > 0 and m_branch == pytest.approx(m_region + W_CONST)
