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
* C6(d) — the bound is MEASUREMENT-FREE: no ``measured_throughput`` /
  ``residual``/``q_hat_post`` reads of any kind. The former raise-only
  ceiling is gone; a measured candidate above the roofline is surfaced by
  the directed measurement queries (``query.py``), never by the bound.
"""

import ast
from pathlib import Path

from recovery_decision_test_shims import DeltaQStore

import megatron.core.recovery_decision.bounds as _bounds_module
import megatron.core.recovery_decision.portfolio as _portfolio_module
import megatron.core.recovery_decision.search as _search_module
from megatron.core.recovery_decision.bounds import BoundsTables, utility_ub
from megatron.core.recovery_decision.fault_cycle import FaultModel
from megatron.core.recovery_decision.physical_topology import LinkClass
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.shape_space import shapes

# Resolved from the imported module, not a repo-relative path: the package
# lives inside the nested Megatron-LM checkout in this port.
BOUNDS_PATH = Path(_bounds_module.__file__)
SEARCH_PATH = Path(_search_module.__file__)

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


def test_c6d_bound_reads_the_store_through_nothing():
    # The bound is measurement-free: the ceiling's max-measured_throughput
    # read is gone with the ceiling, and residual()/q_hat_post() reads stay
    # forbidden — a measured value enters the search only through scoring
    # and the directed queries, never through the bound.
    tree = ast.parse(BOUNDS_PATH.read_text(encoding="utf-8"))
    offenders = [
        f"line {node.lineno}: .{node.attr}"
        for node in _attributes(tree)
        if node.attr in FORBIDDEN_STORE_READS
    ]
    assert offenders == []
    source = BOUNDS_PATH.read_text(encoding="utf-8")
    assert "measured_throughput" not in source, (
        "bounds.py must not read measured throughputs (the measurement-free "
        "bound contract)"
    )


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


# -- F5: the tier-B recovery floor is the max-composition, never additive ----


def _function_of(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    return None


def test_f5_absent_bound_ub_never_regresses_to_the_additive_floor():
    # The old additive r floor (``r_const + bytes_lb/beta_ub``) is
    # inadmissible whenever the proven floor dominates the scored estimate
    # (F=0, transfer>0, recovery_time_lb=10: the score serves 10, the
    # additive form certifies against 11 — it would prune the true
    # optimum). The single admissible path is ``bounds.recovery_floor_lb``:
    # absent_bound_ub must call it, and no ``+`` composition of r_const
    # with a transfer term may reappear anywhere in search.py.
    tree = ast.parse(SEARCH_PATH.read_text(encoding="utf-8"))
    function = _function_of(tree, "absent_bound_ub")
    assert function is not None, "absent_bound_ub vanished from search.py"
    calls = {
        node.func.id
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "recovery_floor_lb" in calls, (
        "absent_bound_ub must derive its r floor through bounds.recovery_floor_lb "
        "(the max-composition seam), not an inline formula"
    )
    additive = [
        f"line {node.lineno}"
        for node in ast.walk(tree)
        if isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Add)
        and isinstance(node.left, ast.Attribute)
        and node.left.attr == "r_const"
    ]
    assert additive == [], f"additive r_const composition regressed: {additive}"


def test_f5_recovery_floor_lb_is_the_max_composition():
    # bounds.recovery_floor_lb must return max(F + bytes/β_ub, r_const):
    # a call to max with two arguments — an additive fixed-constant +
    # transfer term, and the plain proven floor. Rewriting it as the sum
    # ``r_const + transfer`` (or any single-term form) would resurrect the
    # inadmissible additive floor this shape replaced.
    tree = ast.parse(BOUNDS_PATH.read_text(encoding="utf-8"))
    function = _function_of(tree, "recovery_floor_lb")
    assert function is not None, "recovery_floor_lb vanished from bounds.py"
    returns = [
        node.value
        for node in ast.walk(function)
        if isinstance(node, ast.Return) and node.value is not None
    ]
    assert len(returns) == 1, "recovery_floor_lb must have exactly one return"
    ret = returns[0]
    assert isinstance(ret, ast.Call) and isinstance(ret.func, ast.Name) and ret.func.id == "max", (
        "recovery_floor_lb must return max(additive-face, r_const)"
    )
    assert len(ret.args) == 2
    additive, floor = ret.args
    assert isinstance(additive, ast.BinOp) and isinstance(additive.op, ast.Add), (
        "the first max term must be the additive face F + bytes/β_ub"
    )
    assert isinstance(additive.right, ast.BinOp) and isinstance(additive.right.op, ast.Div), (
        "the additive face must carry the transfer term bytes/β_ub"
    )
    names = " ".join(
        getattr(node, "attr", None) or getattr(node, "id", "") or ""
        for node in ast.walk(ret)
        if isinstance(node, (ast.Attribute, ast.Name))
    )
    assert "fixed_recovery_const" in names and "r_const" in names, (
        "recovery_floor_lb must read the fixed constant F and the proven floor r_const"
    )
