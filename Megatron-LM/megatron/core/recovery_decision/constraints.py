"""Recovery-target constraint checker (design doc §9-4).

One checker instance holds the fault context (source layout, failed ranks,
model dims, batch accounting, memory budget) and validates candidate target
layouts against every constraint the search must respect:

1. equal decoder-layer count with the source (also ``build_migration_plan``'s
   first precondition);
2. stage-local TP divisibility — ``validate_stage_local_model_dims``;
3. exact global-batch accounting: ``micro_batch_size * sum(b_i) == GBS`` with
   every ``b_i >= 1`` (fact C: the sampler alignment guarantees no integer
   holes once the sum is exact);
4. node-local TP and a live node-zero control plane; idle ranks cannot donate;
5. no foreign ranks, no failed ranks placed;
6. the coverage gate ``migration_is_feasible(source, failed)`` — exactly
   ``build_migration_plan``'s coverage condition, i.e. COVERAGE_GAP faults are
   physically unrecoverable and must never reach candidate enumeration;
7. optional per-stage memory budget via an injectable estimator (the E1
   ``mem(l, tp)`` table plugs in here once calibrated).

Structural guarantees (per-replica contiguous coverage of ``[0, L)``, unique
ranks, ``len(tp_ranks) == tp_size``) are enforced by ``ReplicaPlan`` /
``NonuniformParallelLayout`` construction itself; any target that exists as a
layout object already satisfies them.
"""

from dataclasses import dataclass
from typing import Callable

from ..nonuniform_parallel_layout import (
    NonuniformParallelLayout,
    ReplicaStage,
    cross_node_tp_group_count,
    migration_is_feasible,
)

LAYER_COUNT_MISMATCH = "LAYER_COUNT_MISMATCH"
TP_DIVISIBILITY = "TP_DIVISIBILITY"
MICROBATCH_POSITIVE = "MICROBATCH_POSITIVE"
MICROBATCH_SUM = "MICROBATCH_SUM"
ALL_RANKS_PLACED = "ALL_RANKS_PLACED"
TARGET_NOT_SUBSET = "TARGET_NOT_SUBSET"
FAILED_RANK_PLACED = "FAILED_RANK_PLACED"
COVERAGE_GAP = "COVERAGE_GAP"
CROSS_NODE_TP = "CROSS_NODE_TP"
HBM_EXCEEDED = "HBM_EXCEEDED"


@dataclass(frozen=True)
class ModelDims:
    """Model dimensions that constrain stage-local TP sharding."""

    hidden_size: int
    num_attention_heads: int
    ffn_hidden_size: int
    num_query_groups: int | None = None
    padded_vocab_size: int | None = None


@dataclass(frozen=True)
class Violation:
    code: str
    detail: str


@dataclass(frozen=True)
class ConstraintReport:
    violations: tuple[Violation, ...]

    @property
    def ok(self) -> bool:
        return not self.violations

    @property
    def violation_codes(self) -> frozenset[str]:
        return frozenset(v.code for v in self.violations)

    def __str__(self) -> str:  # pragma: no cover - debugging aid
        if self.ok:
            return "ConstraintReport(ok)"
        return "ConstraintReport(" + "; ".join(f"{v.code}: {v.detail}" for v in self.violations) + ")"


class RecoveryConstraintChecker:
    """Validates recovery target layouts against one fault context."""

    def __init__(
        self,
        *,
        source: NonuniformParallelLayout,
        failed_ranks: frozenset[int],
        model_dims: ModelDims,
        global_batch_size: int,
        micro_batch_size: int,
        hbm_bytes_per_gpu: float | None = None,
        ranks_per_node: int = 8,
        stage_memory_bytes: Callable[[ReplicaStage], float] | None = None,
        allow_node0_idle: bool = False,
    ) -> None:
        if global_batch_size <= 0:
            raise ValueError(f"global_batch_size must be positive, got {global_batch_size}")
        if micro_batch_size <= 0:
            raise ValueError(f"micro_batch_size must be positive, got {micro_batch_size}")
        if ranks_per_node < 1:
            raise ValueError("ranks_per_node must be positive")
        self.ranks_per_node = ranks_per_node
        self.allow_node0_idle = allow_node0_idle
        self._coverage = {}
        self.source = source
        self.failed_ranks = frozenset(failed_ranks)
        self.model_dims = model_dims
        self.global_batch_size = global_batch_size
        self.micro_batch_size = micro_batch_size
        # The B7 model reserves 15% against underprediction. Report raw
        # predicted peaks, comparing them to the reduced budget only here.
        self.hbm_bytes_per_gpu = (None if hbm_bytes_per_gpu is None else
                                  hbm_bytes_per_gpu * getattr(stage_memory_bytes, "hbm_budget_fraction", 1.0))
        self.stage_memory_bytes = stage_memory_bytes

    @property
    def survivors(self) -> frozenset[int]:
        return frozenset(self.source.active_ranks) - self.failed_ranks

    def _covered(self, unavailable):
        if unavailable not in self._coverage:
            intact = any(unavailable.isdisjoint(replica.ranks) for replica in self.source.replicas)
            self._coverage[unavailable] = intact or migration_is_feasible(self.source, unavailable)
        return self._coverage[unavailable]

    def estimate_bytes(self, stage, replica):
        estimate = self.stage_memory_bytes
        if estimate is None:
            return None
        if hasattr(estimate, "for_replica_stage"):
            return estimate.for_replica_stage(stage, replica)
        return estimate(stage)

    def context_report(self) -> ConstraintReport:
        """Fault-level gate: can this fault be recovered at all?"""
        violations: list[Violation] = []
        if not self._covered(self.failed_ranks):
            violations.append(
                Violation(
                    COVERAGE_GAP,
                    f"failed ranks {sorted(self.failed_ranks)} leave some layer's "
                    "parameter slices without a surviving owner; physically "
                    "unrecoverable",
                )
            )
        return ConstraintReport(tuple(violations))

    def check(self, target: NonuniformParallelLayout, *, before_allocation=False) -> ConstraintReport:
        """Full validation of one candidate target (context included)."""
        violations: list[Violation] = list(self.context_report().violations)

        if target.num_layers != self.source.num_layers:
            violations.append(
                Violation(
                    LAYER_COUNT_MISMATCH,
                    f"target covers {target.num_layers} decoder layers, "
                    f"source has {self.source.num_layers}",
                )
            )

        try:
            target.validate_stage_local_model_dims(
                hidden_size=self.model_dims.hidden_size,
                num_attention_heads=self.model_dims.num_attention_heads,
                ffn_hidden_size=self.model_dims.ffn_hidden_size,
                num_query_groups=self.model_dims.num_query_groups,
                padded_vocab_size=self.model_dims.padded_vocab_size,
            )
        except ValueError as err:
            violations.append(Violation(TP_DIVISIBILITY, str(err)))

        for replica in target.replicas:
            if replica.num_microbatches < 1:
                violations.append(
                    Violation(
                        MICROBATCH_POSITIVE,
                        f"replica {replica.replica_id} has num_microbatches="
                        f"{replica.num_microbatches}, must be >= 1",
                    )
                )
        placed_bytes = (
            self.micro_batch_size * target.total_num_microbatches
        )
        if not before_allocation and placed_bytes != self.global_batch_size:
            violations.append(
                Violation(
                    MICROBATCH_SUM,
                    f"micro_batch_size({self.micro_batch_size}) * "
                    f"sum(num_microbatches={target.total_num_microbatches}) = "
                    f"{placed_bytes} != global_batch_size({self.global_batch_size})",
                )
            )

        source_ranks = frozenset(self.source.active_ranks)
        placed = frozenset(target.active_ranks)
        foreign = sorted(placed - source_ranks)
        if foreign:
            violations.append(
                Violation(
                    TARGET_NOT_SUBSET,
                    f"target places ranks {foreign} that never existed in the source",
                )
            )
        resurrected = sorted(placed & self.failed_ranks)
        if resurrected:
            violations.append(
                Violation(
                    FAILED_RANK_PLACED,
                    f"target places failed ranks {resurrected}",
                )
            )
        idle = self.survivors - placed
        if not self.allow_node0_idle and any(rank < self.ranks_per_node for rank in idle):
            violations.append(Violation(ALL_RANKS_PLACED, "cannot idle survivors on TCPStore node 0"))
        elif idle and not self._covered(self.failed_ranks | idle):
            violations.append(Violation(COVERAGE_GAP, "fault and idle ranks leave state uncovered"))
        if not foreign and cross_node_tp_group_count(target, self.ranks_per_node):
            violations.append(Violation(CROSS_NODE_TP, "a target TP group spans multiple nodes"))

        if not before_allocation and self.stage_memory_bytes is not None and self.hbm_bytes_per_gpu is not None:
            for replica in target.replicas:
                for stage in replica.stages:
                    estimate = self.estimate_bytes(stage, replica)
                    if estimate > self.hbm_bytes_per_gpu:
                        violations.append(
                            Violation(
                                HBM_EXCEEDED,
                                f"replica {replica.replica_id} stage "
                                f"{stage.local_stage_id} (layers "
                                f"[{stage.layer_start}, {stage.layer_end}) tp="
                                f"{stage.tp_size}) estimates {estimate:.3g} bytes > "
                                f"HBM budget {self.hbm_bytes_per_gpu:.3g}",
                            )
                        )

        return ConstraintReport(tuple(violations))
