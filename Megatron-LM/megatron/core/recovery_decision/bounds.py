"""Credit-aware lower bounds (design doc §2-2 / §4-2).

The unified admissible forms for the credited accounting
``R = [R_wall - G_rec/Q]+`` (G_rec = B iff the healthy set is nonempty):

- candidate level (per complete layout, for J^ub):
  ``R^lb = [max(T_rec^lb, T_tr^lb) - B / Q^lb]+`` with ``W^lb = 0``;
- region level (interval [a, q_bar], healthy set undecided — the most
  optimistic branch carries the largest credit ``B / a``):
  ``m_low(a) = [max(T_rec^lb, T_tr^lb) - B / a]+``;
- branch level (healthy set frozen):
  ``m_low|H = W + max(T_rec^lb(H), T_tr^lb(H)) - B / a_H`` when H is
  nonempty (a_H = the branch's Q lower bound), and
  ``m_low|H=empty = W + T_tr^lb`` — no credit, nothing to overlap with;
- the three-part synthesis takes the max of the hierarchical floor, the
  template byte lower bound (per-resource cut form), and the DP relaxation
  bound (§4-2).

The credit term is what makes these admissible: the v2.4 credit-free form
``max(T_rec^lb, T_tr^lb)`` is NOT a lower bound of credited R and would
mis-prune the optimum (pinned by tests).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class CreditBounds:
    """Region / branch / candidate R lower bounds for one fault context."""

    gbs: int
    w_const_s: float = 0.0

    def candidate_r_lb(
        self, *, t_rec_lb: float, t_tr_lb: float, q_lb: float | None
    ) -> float:
        """Candidate level; ``q_lb=None`` encodes the empty healthy set."""
        if q_lb is None:
            return max(t_rec_lb, t_tr_lb)
        return max(max(t_rec_lb, t_tr_lb) - self.gbs / q_lb, 0.0)

    def region_m_low(self, *, t_rec_lb: float, t_tr_lb: float, a: float) -> float:
        """Region [a, q_bar] over candidates whose ACTUAL q >= a: the most
        optimistic branch's credit is B / a.

        Callers that key region membership on a throughput UPPER bound
        (``a <= q_ub <= q_bar`` certifies only ``q <= q_bar``) must evaluate
        this at ``a=q_bar`` and pair it with the credit-saturated branch —
        see the two-branch rung upper in ``search.RecoverySearch.search``.
        """
        return max(max(t_rec_lb, t_tr_lb) - self.gbs / a, 0.0)

    def branch_m_low(
        self, *, w_var_s: float, t_rec_lb: float, t_tr_lb: float, a_h: float
    ) -> float:
        """Branch with a frozen nonempty healthy set (credit B / a_H)."""
        floor = self.w_const_s + w_var_s + max(t_rec_lb, t_tr_lb)
        return max(floor - self.gbs / a_h, 0.0)

    def branch_m_low_empty(self, *, t_tr_lb: float) -> float:
        """Empty healthy set: no credit, no recovery-step overlap for T_tr."""
        return self.w_const_s + t_tr_lb

    @staticmethod
    def synthesize(
        *, hierarchical: float, template_byte: float, dp_relax: float
    ) -> float:
        """m-low(a) = max of the three §4-2 bounds."""
        return max(hierarchical, template_byte, dp_relax)
