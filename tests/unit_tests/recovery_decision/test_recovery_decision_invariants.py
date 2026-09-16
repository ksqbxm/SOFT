# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""C6 architecture-invariant lints (AST) and totality rows.

The measurement axis and the bound axis are orthogonal in soundness, one-way
coupled in cost: measurement gaps degrade to drain cost, never to
unsoundness. The structural obligations are pinned here as AST lints over
``bounds.py`` (the bound-side resolution layer), so a future edit cannot
quietly re-open a per-callsite resolution path or read measurements through
anything but the single telescoped scalar:

* C6(b) — every per-TP/per-cell table on the bound path is resolved through
  ``timing_for_tp`` (or passed whole into it); the tables are never indexed
  directly. The p2p guard's ``.items()``/``.values()`` reads are validation,
  not resolution, and stay allowed.
* C6(d) — the bound touches the Delta-Q store through exactly one scalar,
  the max-``measured_throughput`` ceiling: no ``residual``/``q_hat_post``
  lookups, no per-sample ``measurement`` reads. Measurements enter the bound
  only in the raise-only direction.
"""

import ast
from pathlib import Path

import megatron.core.recovery_decision.bounds as _bounds_module
import megatron.core.recovery_decision.portfolio as _portfolio_module
from megatron.core.recovery_decision.bounds import BoundsTables, utility_ub
from megatron.core.recovery_decision.fault_cycle import FaultModel
from recovery_decision_test_shims import DeltaQStore
from megatron.core.recovery_decision.physical_topology import LinkClass
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.shape_space import shapes

# Resolved from the imported module, not a repo-relative path: the package
# lives inside the nested Megatron-LM checkout in this port.
BOUNDS_PATH = Path(_bounds_module.__file__)

TABLE_MEMBERS = (
    "compute_seconds_by_tp",
    "collective_seconds_by_tp",
    "gemm_floor_seconds_by_tp",
    "stage_cell_seconds",
    "p2p_seconds_by_link",
)
FORBIDDEN_STORE_READS = ("residual", "q_hat_post", "measurement", "low_fidelity_throughput")


def _attributes(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            yield node


def test_c6b_bound_never_subscripts_profile_tables_directly():
    # Resolution goes through timing_for_tp: a direct ``table[tp]`` subscript
    # anywhere in bounds.py would be a per-callsite resolver — exactly the
    # "same table, different entry" hazard C1'/'b' exists to prevent.
    tree = ast.parse(BOUNDS_PATH.read_text(encoding="utf-8"))
    offenders = [
        f"line {node.lineno}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr in TABLE_MEMBERS
    ]
    assert offenders == []


def test_c6d_bound_reads_the_store_through_one_scalar_only():
    # The telescoped ceiling is the single seam: max sample.measured_throughput.
    # residual()/q_hat_post()/sample.measurement reads would reintroduce the
    # additive-residual form the ceiling replaced.
    tree = ast.parse(BOUNDS_PATH.read_text(encoding="utf-8"))
    offenders = [
        f"line {node.lineno}: .{node.attr}"
        for node in _attributes(tree)
        if node.attr in FORBIDDEN_STORE_READS
    ]
    assert offenders == []
    source = BOUNDS_PATH.read_text(encoding="utf-8")
    assert "measured_throughput" in source  # the one allowed store read


PORTFOLIO_PATH = Path(_portfolio_module.__file__)
FORBIDDEN_STATIC_EVAL_NAMES = frozenset(
    {"measurement", "fault_model", "fault", "DeltaQStore", "FaultModel", "fault_cycle_gain"}
)


def test_c6c_static_eval_stays_delta_q_free():
    # StaticEval is the free incremental recalibration seam (rescore + rewalk
    # without re-placing): neither static_eval nor the StaticEval dataclass
    # may reference the Delta-Q store or the fault model. Docstrings are
    # string constants and never trip an AST name check.
    tree = ast.parse(PORTFOLIO_PATH.read_text(encoding="utf-8"))
    offenders = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in (
            "static_eval",
            "StaticEval",
        ):
            for sub in ast.walk(node):
                names = []
                if isinstance(sub, ast.Name):
                    names.append(sub.id)
                if isinstance(sub, ast.Attribute):
                    names.append(sub.attr)
                offenders += [
                    f"{node.name}: {name}" for name in names if name in FORBIDDEN_STATIC_EVAL_NAMES
                ]
    assert offenders == []


def test_c6a_partial_and_zero_tables_stay_total():
    # Totality by construction: a profile with PARTIAL Tier-1 tables (floor
    # probed at a strict subset of tp sizes, cells for one link class only)
    # and a zero-measurement profile both still bound every dims-ok shape —
    # the resolution layer never raises on a coverage gap.
    fault_model = FaultModel(1.0, 3600.0)
    partial = PrimitiveProfile(
        compute_seconds_by_tp={1: 1.0, 2: 0.5, 4: 0.25},
        collective_seconds_by_tp={1: 0.0, 2: 0.1, 4: 0.2},
        gemm_floor_seconds_by_tp={2: 0.5, 4: 0.25},
        stage_cell_seconds={(2, LinkClass.INTRA_NODE): 0.6},
    )
    for profile in (PrimitiveProfile.synthetic_default((1, 2, 3, 4)), partial):
        tables = BoundsTables.build(
            profile=profile,
            measurement=DeltaQStore(),
            fault_model=fault_model,
            num_ranks=4,
            layer_flops=1.0,
        )
        for shape in shapes(4, 4, 4):
            assert utility_ub(shape, 4, tables) > 0.0
