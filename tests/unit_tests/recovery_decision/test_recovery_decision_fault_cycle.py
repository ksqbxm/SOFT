# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import ast
import math
from pathlib import Path

import mpmath
import pytest

from megatron.core.recovery_decision import fault_cycle
from megatron.core.recovery_decision.fault_cycle import (
    FaultModel,
    expected_residual_life,
    fault_cycle_gain,
    upper_incomplete_gamma,
)


@pytest.mark.parametrize("s,x", [(0.2, 0.01), (0.5, 1.0), (1.0, 10.0), (3.25, 4.5)])
def test_upper_incomplete_gamma_matches_mpmath_reference(s, x):
    expected = float(mpmath.gammainc(s, x, mpmath.inf))
    assert upper_incomplete_gamma(s, x) == pytest.approx(expected, rel=1e-9, abs=1e-12)


def test_expected_residual_life_at_zero_equals_mttf():
    model = FaultModel(1.7, 120.0)
    assert expected_residual_life(0.0, model) == pytest.approx(model.mean_time_to_failure())


def test_expected_residual_life_monotone_decreasing_to_zero():
    model = FaultModel(1.4, 10.0)
    values = [expected_residual_life(value, model) for value in (0, 1, 10, 100)]
    assert values == sorted(values, reverse=True)
    assert values[-1] < 1e-10


def test_expected_residual_life_exponential_special_case():
    model = FaultModel(1.0, 7.0)
    for recovery_time in (0.0, 1.0, 12.0):
        assert expected_residual_life(recovery_time, model) == pytest.approx(
            7.0 * math.exp(-recovery_time / 7.0)
        )


def test_fault_cycle_gain_is_product():
    model = FaultModel(1.2, 50.0)
    assert fault_cycle_gain(3.0, 2.0, model) == pytest.approx(
        3.0 * expected_residual_life(2.0, model)
    )


@pytest.mark.parametrize("k,eta", [(0.0, 1.0), (1.0, 0.0), (math.inf, 1.0)])
def test_fault_model_rejects_invalid_params(k, eta):
    with pytest.raises(ValueError):
        FaultModel(k, eta)


def test_fault_cycle_pure_stdlib_no_scipy():
    tree = ast.parse(Path(fault_cycle.__file__).read_text(encoding="utf-8"))
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    assert imports <= {"__future__", "dataclasses", "math"}
