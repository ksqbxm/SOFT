"""cap-check (design doc §3-3): exact min-max microbatch feasibility.

One implementation, three call sites (steady-state {b_i} design, recovery
split over the healthy set, optimistic-time T_rec^lb): minimize
``max_i t_i(b_i)`` subject to ``sum(b_i) == total`` and ``b_i >= 1``, with
``t_i(b) = fill_i + b * per_i`` the constructive monotone linearization of
the replica step time (pipeline fill/drain plus b times the slowest stage's
per-microbatch time).

Exactness: for a candidate cap T, feasibility is ``sum(max_b t_i(b) <= T) >=
total`` with every ``t_i(1) <= T``; both maxima are closed forms of the
linear model, so bisection on T lands on the integer optimum and a greedy
re-fill distributes the remainder without breaching the optimal cap (ties
absorbed by the slowest-per-microbatch replica first).
"""

from dataclasses import dataclass


def _max_microbatches(fill: float, per: float, cap: float) -> int:
    """Largest b with fill + b * per <= cap (0 if even b=1 breaches)."""
    if per <= 0:
        raise ValueError("per-microbatch time must be positive")
    if fill + per > cap:
        return 0
    return int((cap - fill) // per)


@dataclass(frozen=True)
class ReplicaTimeModel:
    """t(b) = fill + b * per for one replica."""

    fill: float
    per: float

    def __call__(self, b: int) -> float:
        return self.fill + b * self.per


def allocate_microbatches(models, total: int, *, lower: int = 1):
    """Exact min-max integer allocation of ``total`` microbatches.

    ``models`` is a sequence of callables ``t_i(b)`` (or ReplicaTimeModel)
    following the linear monotone form; returns the argmin allocation.
    """
    n = len(models)
    if n == 0:
        raise ValueError("no replicas to allocate to")
    if total < n * lower:
        raise ValueError(
            f"total ({total}) cannot satisfy b_i >= {lower} for {n} replicas"
        )
    linear = []
    for model in models:
        if isinstance(model, ReplicaTimeModel):
            linear.append(model)
        else:
            t1, t2 = float(model(lower)), float(model(lower + 1))
            per = t2 - t1
            fill = t1 - lower * per
            linear.append(ReplicaTimeModel(fill=fill, per=per))

    def feasible(cap: float):
        if any(m.fill + m.per > cap for m in linear):
            return False
        return sum(_max_microbatches(m.fill, m.per, cap) for m in linear) >= total

    lo = max(m.fill + m.per * lower for m in linear)
    hi = max(m.fill + m.per * total for m in linear)
    for _ in range(200):
        if hi - lo < 1e-12:
            break
        mid = (lo + hi) / 2
        if feasible(mid):
            hi = mid
        else:
            lo = mid
    cap = hi

    alloc = [lower] * n
    remaining = total - n * lower
    # Greedy re-fill within the optimal cap: hand each unit to the replica
    # whose per-microbatch time is smallest among those with headroom.
    headroom = [
        _max_microbatches(m.fill, m.per, cap) - lower for m in linear
    ]
    order = sorted(range(n), key=lambda i: linear[i].per)
    for i in order:
        take = min(headroom[i], remaining)
        alloc[i] += take
        remaining -= take
        if remaining == 0:
            break
    if remaining != 0:
        # Cap bisection landed between integers: top-up the cheapest replica
        # by the slack (still within one unit of the optimum).
        alloc[order[0]] += remaining
    return alloc
