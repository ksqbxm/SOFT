"""Recovery decision layer (the "recovery compiler") per exp/recovery_unified_design.md v1.0.

Pure-CPU package: no torch.distributed, no global process-group reads. The
mechanical layer (layout models, migration planner, world rebuild) lives in
``megatron.core.nonuniform_parallel*``; this package only decides *what* the
target layout should be after a fault.

Module map (design doc section in parentheses):

- ``legal_tp``      D_legal TP-degree constants shared with the E1 grid (§10-4)
- ``constraints``   recovery-target constraint checker (§9-4)
- ``model_shape``   per-stage parameter/memory accounting (§6 E1)
- ``layout_gen``    E1 set-cover layout generator + spec helpers (§6 E1)
- ``objective``     J = Q·H(R), credited accounting, exponential specials (§2)
- ``simulator``     1F1B scheduling simulator, the definition of T_step (§3-1)
- ``capcheck``      exact min-max microbatch feasibility, three call sites (§3-3)
- ``qmodel``        one physical core, four outlets (§3)
- ``rmodel``        credit-aware R, per-resource transfer cut (§4)
- ``bounds``        credit-aware m-low region/branch/candidate bounds (§2-2, §4-2)
- ``templates``     surgical template library for fast first solutions (§10-4)
- ``search``        outer Q ladder + region pruning + anytime (§10-3)
- ``compiler``      decide() entry and the four-part output contract (§9-1)
- ``calibration``   five-section calibration library, versioned margins (§8)
"""

from megatron.core.recovery_decision.bounds import CreditBounds
from megatron.core.recovery_decision.calibration import CalibrationLibrary
from megatron.core.recovery_decision.capcheck import (
    ReplicaTimeModel,
    allocate_microbatches,
)
from megatron.core.recovery_decision.compiler import RecoveryDecision, decide
from megatron.core.recovery_decision.constraints import (
    ALL_RANKS_PLACED,
    COVERAGE_GAP,
    FAILED_RANK_PLACED,
    HBM_EXCEEDED,
    LAYER_COUNT_MISMATCH,
    MICROBATCH_POSITIVE,
    MICROBATCH_SUM,
    TARGET_NOT_SUBSET,
    TP_DIVISIBILITY,
    ConstraintReport,
    ModelDims,
    RecoveryConstraintChecker,
    Violation,
)
from megatron.core.recovery_decision.layout_gen import (
    GRID_LAYER_CHOICES,
    E1GridPlan,
    StageGridPoint,
    cover_of,
    enumerate_candidate_layouts,
    generate_e1_grid_layouts,
    grid_points,
    layout_from_spec,
)
from megatron.core.recovery_decision.legal_tp import legal_tp_sizes
from megatron.core.recovery_decision.model_shape import (
    QWEN3_8B_SHAPE,
    ModelShape,
    stage_memory_bytes,
    stage_param_count,
)
from megatron.core.recovery_decision.objective import (
    ExponentialHazard,
    credited_r,
    log_j_exponential,
    objective_value,
)
from megatron.core.recovery_decision.qmodel import (
    PhysicalCore,
    QModel,
    StageTau,
    WorkloadSpec,
    stage_min_flops,
    stage_time_lb,
)
from megatron.core.recovery_decision.rmodel import (
    BwTrack,
    RModel,
    migration_bytes_by_phase,
    replica_time_linear,
    segment_bytes,
    t_rec_capcheck,
    t_tr_cut,
    t_tr_measured,
)
from megatron.core.recovery_decision.search import (
    CandidateEval,
    RecoverySearch,
    SearchConfig,
    SearchOutcome,
)
from megatron.core.recovery_decision.simulator import (
    ReplicaSimSpec,
    ReplicaSimResult,
    SimOp,
    simulate_replica,
)
from megatron.core.recovery_decision.templates import (
    spec_of,
    surgical_candidates,
)

__all__ = [
    "ALL_RANKS_PLACED",
    "BwTrack",
    "CalibrationLibrary",
    "CandidateEval",
    "COVERAGE_GAP",
    "ConstraintReport",
    "CreditBounds",
    "E1GridPlan",
    "ExponentialHazard",
    "FAILED_RANK_PLACED",
    "GRID_LAYER_CHOICES",
    "HBM_EXCEEDED",
    "LAYER_COUNT_MISMATCH",
    "MICROBATCH_POSITIVE",
    "MICROBATCH_SUM",
    "ModelDims",
    "ModelShape",
    "PhysicalCore",
    "QModel",
    "QWEN3_8B_SHAPE",
    "RecoveryConstraintChecker",
    "RecoveryDecision",
    "RecoverySearch",
    "ReplicaSimResult",
    "ReplicaSimSpec",
    "ReplicaTimeModel",
    "RModel",
    "SearchConfig",
    "SearchOutcome",
    "SimOp",
    "StageGridPoint",
    "StageTau",
    "TARGET_NOT_SUBSET",
    "TP_DIVISIBILITY",
    "Violation",
    "WorkloadSpec",
    "allocate_microbatches",
    "cover_of",
    "credited_r",
    "decide",
    "enumerate_candidate_layouts",
    "generate_e1_grid_layouts",
    "grid_points",
    "layout_from_spec",
    "legal_tp_sizes",
    "log_j_exponential",
    "migration_bytes_by_phase",
    "objective_value",
    "replica_time_linear",
    "segment_bytes",
    "simulate_replica",
    "spec_of",
    "stage_memory_bytes",
    "stage_min_flops",
    "stage_param_count",
    "stage_time_lb",
    "surgical_candidates",
    "t_rec_capcheck",
    "t_tr_cut",
    "t_tr_measured",
]