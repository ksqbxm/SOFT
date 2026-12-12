"""Recovery compiler entry (design doc §9-1 / §10-3 ⑤): the decision contract.

``decide(...)`` runs the search and returns the four-part output plus the
mode label: the new layout (with the cap-check steady-state microbatch
split), the per-healthy-replica ``recovery_microbatch_plan`` (the
same-global-window contract of fact A), the exact ``MigrationPlan``, the
derived ``rebuild_target_replica_ids``, and the provenance label
``certified | calibrated-Q | no-floor``.
"""

import gc
import math
import time
from dataclasses import dataclass

from megatron.core.nonuniform_parallel_layout import (
    ReplicaMicrobatchPlan,
    rebuild_target_replica_ids,
)
from megatron.core.nonuniform_parallel_migration import build_migration_plan
from megatron.core.recovery_decision.constraints import ModelDims, RecoveryConstraintChecker
from megatron.core.recovery_decision.objective import HazardModel
from megatron.core.recovery_decision.qmodel import QModel
from megatron.core.recovery_decision.rmodel import BwTrack, RModel
from megatron.core.recovery_decision.search import RecoverySearch, SearchConfig, SearchOutcome


@dataclass(frozen=True)
class RecoveryDecision:
    new_layout: object
    recovery_microbatch_plans: dict  # replica_id -> ReplicaMicrobatchPlan
    migration_plan: object
    rebuild_target_replica_ids: frozenset
    mode_label: str
    outcome: SearchOutcome

    @property
    def ok(self) -> bool:
        return self.new_layout is not None


def mode_label_of(*, qmodel: QModel, delta_t_s: float) -> str:
    if qmodel.core.peak_source != "spec":
        return "no-floor"
    return "calibrated-Q" if delta_t_s > 0 else "certified"


def decide(
    *,
    source,
    failed_ranks,
    param_schema,
    model_dims: ModelDims,
    gbs: int,
    mbs: int,
    qmodel: QModel,
    rmodel: RModel,
    hazard: HazardModel,
    bw_lb: BwTrack,
    legal_tps,
    hbm_bytes_per_gpu: float | None = None,
    stage_memory_bytes=None,
    config: SearchConfig | None = None,
    universe=None,
    ranks_per_node: int = 8,
    materialize_plan: bool = True,
) -> RecoveryDecision:
    """Run the recovery compiler over one fault context."""
    start = time.perf_counter()
    config = config or SearchConfig()
    # The bounded coordinator path builds acyclic CPU metadata. A full
    # interpreter GC can walk the entire training process mid-candidate.
    # Preserve manual-GC training and resume normal GC after pricing.
    defer_gc = not materialize_plan and universe is None and math.isfinite(config.budget_ms) and gc.isenabled()
    if defer_gc:
        gc.disable()
    try:
        checker = RecoveryConstraintChecker(
            source=source,
            ranks_per_node=ranks_per_node,
            failed_ranks=frozenset(failed_ranks),
            model_dims=model_dims,
            global_batch_size=gbs,
            micro_batch_size=mbs,
            hbm_bytes_per_gpu=hbm_bytes_per_gpu,
            stage_memory_bytes=stage_memory_bytes,
        )
        label = mode_label_of(qmodel=qmodel, delta_t_s=qmodel.delta_t_s)
        search = RecoverySearch(
            source=source,
            failed_ranks=failed_ranks,
            param_schema=param_schema,
            checker=checker,
            qmodel=qmodel,
            rmodel=rmodel,
            hazard=hazard,
            bw_lb=bw_lb,
            mode="certified" if label == "certified" else "calibrated",
            legal_tps=legal_tps,
        )
        outcome = search.search(config, universe=universe, started_at=start)
        del search  # release folded ownership and routing caches before restoring GC
    finally:
        if defer_gc:
            gc.enable()
    if outcome.best is None:
        if not checker.context_report().ok:
            return RecoveryDecision(
                new_layout=None,
                recovery_microbatch_plans={},
                migration_plan=None,
                rebuild_target_replica_ids=frozenset(),
                mode_label=label,
                outcome=outcome,
            )
        raise RuntimeError("search found no feasible candidate")
    best = outcome.best
    plans = {}
    offset = 0
    donors = (r for r in best.layout.replicas if r.replica_id in best.healthy_ids)
    for replica, count in zip(donors, best.recovery_microbatches, strict=True):
        samples = mbs * count
        plans[replica.replica_id] = ReplicaMicrobatchPlan(
            local_num_microbatches=count, local_num_samples=samples,
            global_num_samples=gbs, global_sample_offset=offset,
        )
        offset += samples
    unavailable = frozenset(source.active_ranks) - frozenset(best.layout.active_ranks)
    migration_plan = (
        build_migration_plan(source, best.layout, param_schema, unavailable)
        if materialize_plan else None
    )
    return RecoveryDecision(
        new_layout=best.layout,
        recovery_microbatch_plans=plans,
        migration_plan=migration_plan,
        rebuild_target_replica_ids=rebuild_target_replica_ids(source, best.layout),
        mode_label=label,
        outcome=outcome,
    )
