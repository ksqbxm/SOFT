# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The lazy member stream over the fold quotient — the Rust kernel adapter.

The eager ``SpaceSearch.scan`` bounded every shape of the space
(O(|space|) — 1e23+ at 32 cards) before the certification walk could start.
This module replaces the scan: the space is generated lazily at the
altitude of fold classes — multisets of per-replica stage multisets — and
members are emitted one at a time in the walk's exact consumption order.

The generation itself lives in the embedded Rust kernel
``rust/walk_core`` (PyO3 surface ``walk_core_py``): the K2/K3/K4/K5 core —
trie expansion, member enumeration, emission merge, bound evaluation —
validated bit-exact against the pure-Python reference (``generation.py``,
retired from production emission) by the differential harness. This module is
the THIN ADAPTER holding the production contract in place: the same
constructor face, the same ``positions(start, stop_below)`` / ``bound_at``
consumer seam, ``stopped_below`` admissibility over every unemitted member,
and the same diagnostic counters into the caller's ``stats`` dict. The
kernel's bound is the differential-pinned ``utility_ub`` — there is exactly
one scorer, and it lives in the kernel's tables.

Emission order, tie structures, the bulk-tail stop and the replayable
emitted prefix are the kernel's: (bound desc, canonical key asc) globally;
a member is emitted only while its bound strictly exceeds the frontier top
(the SC2 equality-materializes rule); records resume from their own cursor
position.
"""

from __future__ import annotations

from megatron.core.recovery_decision.bounds import BoundsTables, erl_factor_grid
from megatron.core.recovery_decision.shape_space import ReplicaProfile, Shape


class _LazyStreamShape:
    """The stream's yield-time shape facade: the kernel row held in
    O(1), the frozen ``Shape`` built on first touch — unconsumed members
    (bound-only walks, counting drains, replay tails) never pay the ~6.5 µs
    construction. Hash, equality, and every attribute delegate to the
    materialized object, so the facade is indistinguishable from a real
    Shape wherever it lands (memo keys, sets, comparisons); there is no
    cross-type seam because delegation, not imitation, answers."""

    __slots__ = ("_row", "_shape")

    def __init__(self, profiles_row) -> None:
        self._row = profiles_row
        self._shape = None

    def _materialize(self):
        shape = self._shape
        if shape is None:
            shape = Shape(
                tuple(
                    ReplicaProfile(sizes=tuple(sizes), cut=tuple(cut))
                    for sizes, cut in self._row
                )
            )
            self._shape = shape
        return shape

    def __getattr__(self, name):
        return getattr(self._materialize(), name)

    def __hash__(self) -> int:
        return hash(self._materialize())

    def __eq__(self, other) -> bool:
        return self._materialize() == other

    def __ne__(self, other) -> bool:
        return self._materialize() != other

    def __repr__(self) -> str:
        return repr(self._materialize())


class QuotientStream:
    """The lazy bound-ordered member stream over one space's fold classes.

    THE RUST KERNEL EMBEDDED: see the module docstring — this class is the
    adapter over ``walk_core_py.Stream`` carrying the production consumer
    contract.
    """

    def __init__(
        self,
        *,
        num_ranks: int,
        num_layers: int,
        total_microbatches: int,
        allowed: frozenset[int] | None,
        tables: BoundsTables,
        stats: dict | None = None,
    ) -> None:
        from megatron.core.recovery_decision import walk_core_py

        self.num_ranks = num_ranks
        self.num_layers = num_layers
        self.total_microbatches = total_microbatches
        self.tables = tables
        self.stats = stats if stats is not None else {}
        sizes = sorted(allowed) if allowed is not None else None
        # The kernel takes a DENSE unit vector indexed by tp size; the
        # differential harness builds exactly this list ([0.0] + tp 1..n).
        unit = [0.0] + [tables.stage_unit_lb[tp] for tp in range(1, num_ranks + 1)]
        # The credit-corrected erl factor as a shared step grid: the kernel
        # reads the SAME floats the eager scan does (their bounds are pinned
        # bit-equal), and each step dominates the exact factor at every q in
        # its interval. Under r_const == 0 the grid is the constant MTTF and
        # the bound is bit-identical to the pre-credit scalar factor.
        grid_q, grid_f = erl_factor_grid(tables, total_microbatches=total_microbatches)
        self._inner = walk_core_py.Stream(
            num_ranks,
            num_layers,
            total_microbatches,
            sizes,
            unit,
            list(grid_q),
            list(grid_f),
            float(tables.micro_batch_size),
        )
        self._sync_stats()

    # -- diagnostics ---------------------------------------------------------

    def _sync_stats(self) -> None:
        self.stats["clusters_seen"] = self._inner.clusters_seen
        self.stats["members_emitted"] = self._inner.members_emitted

    @property
    def exhausted(self) -> bool:
        return self._inner.exhausted

    @property
    def stopped_below(self) -> float | None:
        return self._inner.stopped_below

    # -- the consumer seam ------------------------------------------------------

    def positions(self, start: int, *, stop_below: float | None = None):
        """Yield ``(position, shape, member bound)`` at/after ``start``.

        ``start`` must not exceed the emitted prefix length. ``stop_below``
        (the walk's stop threshold — the current best's utility) arms the
        bulk tail certificate: the stream stops once the next member would
        have to come from the frontier, whose top bound is certified below
        it. The emitted prefix stays replayable across a stop latch reset.
        """

        self._inner.reset_stop()
        self._inner.arm_prune_floor(stop_below)
        position = start
        while True:
            while position >= self._inner.emitted_len:
                if not self._inner.next_step(stop_below):
                    return
                self._sync_stats()
            _position, bound, profiles = self._inner.emitted_at(position)
            yield position, _LazyStreamShape(profiles), bound
            position += 1

    def bound_at(self, position: int) -> float | None:
        """The emitted prefix's bound at ``position``, or ``None`` past its end."""

        return self._inner.bound_at(position)


__all__ = [
    "QuotientStream",
]
