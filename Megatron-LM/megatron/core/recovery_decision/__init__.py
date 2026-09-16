# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Failure-context-aware recovery decisions: an exact offline compile and an
online table read.

The compile enumerates every runtime-reachable ``(source_layout, failed_ranks)``
identity reachable within the configured coverage bounds, searches each
record's candidate space exactly (SC2 certification against admissible utility
upper bounds), and freezes a decision per identity. The online engine is then
a pure table read: canonicalize, run the abort checks, serve the certified
argmax. Nothing is searched online and nothing is approximated offline — there
is no wall-clock budget, no ε stop rule and no gap certificate.

Throughput is uniformly EFFECTIVE TRAINING SAMPLES per second and pause
progress is SAMPLES, so retirement (which changes how many samples an
iteration carries) is never compared on iteration counts.

``engine``/``decide_recovery`` expose the same surface the executor's
``nonuniform_parallel_recovery_stub`` does, so the two engines are
interchangeable behind one contract.

Public symbols are resolved lazily because the retained execution-contract
types live in ``nonuniform_parallel_recovery_policy``, which itself imports the
pure layout transforms from this package.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "AbortRecovery": ("engine", "AbortRecovery"),
    "DamageSignature": ("context", "DamageSignature"),
    "FaultModel": ("fault_cycle", "FaultModel"),
    "LinkClass": ("physical_topology", "LinkClass"),
    "MODEL_SPECS": ("model_spec", "MODEL_SPECS"),
    "MeasurementOutcome": ("measurement", "MeasurementOutcome"),
    "MeasurementSample": ("measurement", "MeasurementSample"),
    "MeasurementTable": ("measurement", "MeasurementTable"),
    "ModelByteBudget": ("perf_models", "ModelByteBudget"),
    "OnlineRecoveryEngine": ("engine", "OnlineRecoveryEngine"),
    "PhysicalTopology": ("physical_topology", "PhysicalTopology"),
    "PlacementDescriptor": ("perf_models", "PlacementDescriptor"),
    "PrimitiveProfile": ("primitive_profiler", "PrimitiveProfile"),
    "PrimitiveProfiler": ("primitive_profiler", "PrimitiveProfiler"),
    "RecoveryContext": ("context", "RecoveryContext"),
    "RecoveryModelSpec": ("model_spec", "RecoveryModelSpec"),
    "ResourceClass": ("context", "ResourceClass"),
    "Skeleton": ("skeleton_library", "Skeleton"),
    "TemplateID": ("context", "TemplateID"),
    "apply_fault_injection_calibration": (
        "primitive_profiler",
        "apply_fault_injection_calibration",
    ),
    "build_recovery_profile": ("compiler", "build_recovery_profile"),
    "canonicalize": ("context", "canonicalize"),
    "compile_recovery_portfolio": ("compiler", "compile_recovery_portfolio"),
    "decide_recovery": ("engine", "decide_recovery"),
    "enumerate_skeletons": ("skeleton_library", "enumerate_skeletons"),
    "expected_residual_life": ("fault_cycle", "expected_residual_life"),
    "fault_cycle_gain": ("fault_cycle", "fault_cycle_gain"),
    "get_active_recovery_engine": ("engine", "get_active_recovery_engine"),
    "load_measurement_table": ("compiler", "load_measurement_table"),
    "load_model_spec": ("model_spec", "load_model_spec"),
    "place": ("placement", "place"),
    "realize_skeleton": ("skeleton_library", "realize_skeleton"),
    "set_active_recovery_engine": ("engine", "set_active_recovery_engine"),
    "upper_incomplete_gamma": ("fault_cycle", "upper_incomplete_gamma"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Resolve one public re-export without eager package-wide imports."""

    try:
        module_name, symbol_name = _EXPORTS[name]
    except KeyError as error:
        raise AttributeError(name) from error
    value = getattr(import_module(f"{__name__}.{module_name}"), symbol_name)
    globals()[name] = value
    return value
