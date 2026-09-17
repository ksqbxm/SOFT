# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Proof obligations behind derived certification.

Certification is no longer a latched walk flag: a record is certified when
its incumbent STRICTLY dominates the bound of every OPEN proof task,
``L_r > max_{t in O_r} U_t`` (strict — a tie is an obligation, the SC2
equality-materializes rule). The tasks are the single representation of
"what could still beat or re-open this record's answer", and one round-
scoped registry answers both questions the old bookkeeping answered with
two dead sets (``stream_terminal``/``rejected``):

* may the record stop? — no open task's bound survives the incumbent;
* what must a new frozen table re-open? — every task whose bound no
  longer sits below the new incumbent (``U_t >= L_r``, equality
  included), re-expanded by :meth:`ProofTask.expand`.

Four task kinds, defined once and completely:

* :class:`AnalyticTailTask` — one per candidate space: the stream's
  bulk-tail certificate. ``U_t`` is the frontier top the kernel latched
  (``stopped_below``), ``-inf`` once the space is exhausted (no ungiven
  member exists, the obligation can never reopen), and — for a record
  holding a region certificate — that certificate's bound, which covers
  the ungenerated tail by the stream's bound-descending construction.
* :class:`SuspendedCandidateTask` / :class:`SuspendedRegionTask` — the
  skip certificates the certification walk registers instead of
  forgetting: a tier-B candidate skip as ``(key, position, tier_b_bound)``
  and a tier-A stop as a region ``(from_position, tier_a_bound)`` whose
  certificate covers ``[position, inf)`` plus the ungenerated tail. The
  walk re-judges a reopened task's position from the emitted prefix
  replay (deterministic, threshold-independent — pinned by the ledger
  suite).
* :class:`MeasurementQueryTask` — the template-directed measurement
  query (phase 2). Defined here so the registry, the certification
  predicate and the round logic are complete; the production registry
  stays empty until the directed-query leg lands.
* :class:`PendingScoreTask` — one per not-yet-scored entry: ``U_t =
  +inf`` — an unscored entry cannot be certified over, because its true
  utility is unknown, only bounded. The certifier clears them by scoring
  before it derives certification; a round that marks scores stale
  re-creates them by the same derived diff.

Tasks carry stable identities (pure data, JSON-able) so a session log can
record the registry, and every bound is the admissible bound the task was
registered under — bounds never move; only the incumbent does.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from megatron.core.recovery_decision.coverage import RecordBuild

INF = float("inf")


class HandleReason(enum.Enum):
    """Why a structural key is retired from a record's live pool.

    ``MEASURED_INFEASIBLE`` is the frozen measurement table's deterministic
    resource verdict (measured OOM / illegal layout) for the candidate's
    exact ``(template_id, placement)`` identity. The verdict is stamped
    with the table version that produced it: a later round measuring the
    identity feasible again RETRACTS by removing the handled entry (the
    re-judged position is the structural key's stream position), never by
    interpreting a stale stamp.
    """

    MEASURED_INFEASIBLE = "measured_infeasible"


@dataclass(frozen=True)
class HandleInfo:
    """One handled key's verdict: the reason plus the stamping table version."""

    reason: HandleReason
    table_version: int


@dataclass(frozen=True)
class SkipCertificate:
    """A suspension certificate the certification walk registered.

    ``kind`` is ``candidate`` for a tier-B candidate skip (``key`` names the
    structural key, ``bound`` is the tier-B bound) and ``region`` for a
    tier-A stop or a bulk-tail stop (``key`` is ``None``; the certificate
    covers every position ``>= position`` — emitted or ungenerated — because
    the stream descends by bound). ``table_version`` stamps the frozen-table
    generation the bound was judged under.
    """

    kind: str
    key: Any
    position: int
    bound: float
    table_version: int

    @classmethod
    def candidate(cls, key, position: int, bound: float, table_version: int) -> "SkipCertificate":
        return cls(kind="candidate", key=key, position=position, bound=bound, table_version=table_version)

    @classmethod
    def region(cls, position: int, bound: float, table_version: int) -> "SkipCertificate":
        return cls(kind="region", key=None, position=position, bound=bound, table_version=table_version)


class ProofTask:
    """One open proof obligation over a record's certified argmax.

    The interface the certifier and the round logic share: a stable
    ``identity``, the admissible bound ``U_t`` (:meth:`bound`), the
    open/closed verdict against an incumbent (:meth:`is_open` — open iff
    ``U_t >= L_r``, equality included, or when no incumbent exists), the
    resume point a re-expansion starts from (:meth:`expand` — ``None``
    when the task's resolution is not walk work), and :meth:`release` to
    drop the underlying certificate once the walk re-judges it.
    """

    __slots__ = ("record",)

    def __init__(self, record: "RecordBuild") -> None:
        self.record = record

    @property
    def identity(self) -> tuple:
        raise NotImplementedError

    def bound(self) -> float:
        """The task's admissible bound ``U_t`` (never moved after registration)."""
        raise NotImplementedError

    def is_open(self, incumbent: float | None) -> bool:
        """Open iff the task still blocks certification at this incumbent."""
        if incumbent is None:
            return True
        return self.bound() >= incumbent

    def expand(self) -> int | None:
        """The stream position a re-expansion resumes from (``None``: no walk work)."""
        raise NotImplementedError

    def release(self) -> None:
        """Drop the underlying certificate (the walk re-judges and re-registers)."""
        raise NotImplementedError


class SuspendedTask(ProofTask):
    """Base over one :class:`SkipCertificate` in the record's suspended list."""

    __slots__ = ("certificate",)

    def __init__(self, record: "RecordBuild", certificate: SkipCertificate) -> None:
        super().__init__(record)
        self.certificate = certificate

    def bound(self) -> float:
        return self.certificate.bound

    def expand(self) -> int | None:
        return self.certificate.position

    def release(self) -> None:
        self.record.suspended.remove(self.certificate)


class SuspendedCandidateTask(SuspendedTask):
    """One tier-B candidate skip: ``(key, position, tier_b_bound)`` suspended."""

    __slots__ = ()

    @property
    def identity(self) -> tuple:
        return ("suspended-candidate", self.record.space, self.certificate.key)

    def expand(self) -> int | None:
        # Re-judge the candidate itself: replay reaches its position, and the
        # membership guards fast-forward everything present before it.
        return self.certificate.position


class SuspendedRegionTask(SuspendedTask):
    """One tier-A/bulk region stop: covers ``[position, inf)`` and the ungiven tail."""

    __slots__ = ()

    @property
    def identity(self) -> tuple:
        return ("suspended-region", self.record.space, self.certificate.position)


class AnalyticTailTask(ProofTask):
    """The space's bulk-tail certificate: one task per candidate space.

    ``U_t`` for a record:

    * ``-inf`` when the space's stream is exhausted — nothing ungenerated
      exists, so the obligation can never reopen (a full enumeration is its
      own certificate);
    * the record's own region certificate's bound when it holds one — the
      region certificate covers the ungenerated tail by construction, so
      the tail obligation is discharged exactly when the region one is;
    * the stream's latched ``stopped_below`` otherwise (the frontier top the
      kernel stopped under), and ``+inf`` while the stream carries no
      latched stop — the honest "nothing is proven about the tail yet".

    ``expand`` resumes a record's walk at its own examined frontier: the
    kernel's emitted prefix replays deterministically and generation
    continues past it under the new stop threshold. The task is DERIVED
    (nothing is stored to release), so ``release`` is a no-op.
    """

    __slots__ = ("space",)

    def __init__(self, record: "RecordBuild", space) -> None:
        super().__init__(record)
        self.space = space

    @property
    def identity(self) -> tuple:
        return (
            "analytic-tail",
            (self.space.num_ranks, self.space.num_layers, self.space.total_microbatches),
        )

    def bound(self) -> float:
        stream = self.space.stream()
        if stream.exhausted:
            return -INF
        region = next(
            (cert for cert in self.record.suspended if cert.kind == "region"), None
        )
        if region is not None:
            return region.bound
        stopped = stream.stopped_below
        return stopped if stopped is not None else INF

    def expand(self) -> int | None:
        return self.record.walk_pos

    def release(self) -> None:
        pass  # derived from the stream state; nothing stored to remove


class MeasurementQueryTask(ProofTask):
    """A template-directed measurement query over one record (phase 2).

    ``target`` is the query's stable identity (template id, descriptor
    class and the record's stream position it was derived from);
    ``upper_bound`` is the U^E admissibility bound the query was opened
    under — ``q_k * MTTF`` initially, ``q_k * erl(max(0, R_under - G/q_k))``
    once tightened. Until the query resolves (its candidate materialized
    and scored exactly, or its support branch closed), ``U_t`` is that
    bound: the record cannot be certified over an unknown measured value
    that the bound admits. The production registry stays empty until the
    directed-query leg lands; the class is defined here so certification,
    round logic and session serialization are complete against it.
    """

    __slots__ = ("target", "upper_bound")

    def __init__(self, record: "RecordBuild", target: tuple, upper_bound: float) -> None:
        super().__init__(record)
        self.target = target
        self.upper_bound = upper_bound

    @property
    def identity(self) -> tuple:
        return ("measurement-query", self.record.space, self.target)

    def bound(self) -> float:
        return self.upper_bound

    def expand(self) -> int | None:
        return None  # resolution is directed materialization, not walk work

    def release(self) -> None:
        self.record.queries.remove(self)


class PendingScoreTask(ProofTask):
    """One unscored entry: ``U_t = +inf`` until the entry is scored.

    An entry whose utility is unknown cannot be certified over — the
    incumbent's dominance proof needs every known utility below it. The
    certifier discharges these by scoring (``_score_pending``) before it
    derives certification; a round that invalidates scores re-creates them
    by the same derived (entries minus scored) diff.
    """

    __slots__ = ("key",)

    def __init__(self, record: "RecordBuild", key) -> None:
        super().__init__(record)
        self.key = key

    @property
    def identity(self) -> tuple:
        return ("pending-score", self.record.space, self.key)

    def bound(self) -> float:
        return INF

    def expand(self) -> int | None:
        return None  # discharged by scoring, not by walking


__all__ = [
    "AnalyticTailTask",
    "HandleInfo",
    "HandleReason",
    "MeasurementQueryTask",
    "PendingScoreTask",
    "ProofTask",
    "SkipCertificate",
    "SuspendedCandidateTask",
    "SuspendedRegionTask",
    "SuspendedTask",
]
