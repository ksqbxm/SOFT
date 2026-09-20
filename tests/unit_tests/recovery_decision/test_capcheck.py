"""cap-check tests (design doc §3-3): exact min-max microbatch allocation.

Verified against a brute-force oracle over all integer compositions, the
monotonicity premise, and infeasibility detection.
"""

import itertools

import pytest
from megatron.core.recovery_decision.capcheck import allocate_microbatches


def _oracle(t_funcs, total, lower):
    """Brute-force min-max over all integer vectors summing to total."""
    n = len(t_funcs)
    best = None
    for combo in itertools.product(range(lower, total - lower * (n - 1) + 1), repeat=n - 1):
        last = total - sum(combo)
        if last < lower:
            continue
        alloc = (*combo, last)
        worst = max(t_funcs[i](alloc[i]) for i in range(n))
        if best is None or worst < best[0] or (worst == best[0] and sum(alloc) == total and alloc < best[1]):
            best = (worst, alloc)
    return best


class TestCapCheck:
    def test_matches_oracle_on_random_instances(self):
        import random

        rng = random.Random(7)
        for _case in range(200):
            n = rng.randint(2, 4)
            total = rng.randint(n, n + 8)
            t_funcs = []
            for _ in range(n):
                fill = rng.uniform(0, 2)
                per = rng.uniform(0.5, 3)
                t_funcs.append(lambda b, f=fill, p=per: f + b * p)
            got = allocate_microbatches(t_funcs, total)
            oracle_worst, oracle_alloc = _oracle(t_funcs, total, lower=1)
            got_worst = max(t_funcs[i](got[i]) for i in range(n))
            assert sum(got) == total and all(b >= 1 for b in got)
            assert got_worst == pytest.approx(oracle_worst, rel=1e-9), (
                t_funcs,
                total,
                got,
                oracle_alloc,
            )

    def test_heterogeneous_replicas(self):
        # Replica 0 half as fast: with total 8 it should get about half.
        fast = lambda b: 1.0 * b
        slow = lambda b: 2.0 * b
        alloc = allocate_microbatches([fast, slow], 8)
        assert sum(alloc) == 8
        worst = max(fast(alloc[0]), slow(alloc[1]))
        # 3/5 or 4/4-ish: oracle says slow(5)=10.0 vs fast(3)=3 -> 10; slow(4)=8.
        assert worst == pytest.approx(min(fast(a) if False else max(fast(a), slow(8 - a)) for a in range(1, 8)))

    def test_infeasible_when_total_below_replica_count(self):
        with pytest.raises(ValueError):
            allocate_microbatches([lambda b: b, lambda b: b, lambda b: b], 2)

    def test_single_replica_takes_all(self):
        assert allocate_microbatches([lambda b: 5.0 + b], 32) == [32]

    def test_monotone_model_linear(self):
        # t_i(b) = fill + b * per is the design's constructive monotone form.
        alloc = allocate_microbatches(
            [lambda b: 0.4 + 0.9 * b, lambda b: 0.2 + 1.1 * b], 32
        )
        assert sum(alloc) == 32
        # The faster replica cannot be starved below proportional.
        assert alloc[0] >= alloc[1] - 1
