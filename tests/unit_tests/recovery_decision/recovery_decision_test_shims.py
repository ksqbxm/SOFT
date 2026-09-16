# Copyright (c) 2026, Hygon Information Technology Co., Ltd.

"""The upstream fixture names, bound to this port's exact-compile types.

The DCU port replaced the certificate-bearing ``DeltaQStore`` /
``FullLayoutSample`` pair with ``measurement.MeasurementTable`` /
``MeasurementSample``: the frozen calibration table is now the only measured
input, its throughputs are effective training samples per second (so the
analytical throughput it is differenced against must be too), and it carries
no certificate fields. The fixture shapes are otherwise identical, so the
ported tests keep their original fixture names through this alias rather than
churning every construction site.
"""

from megatron.core.recovery_decision.measurement import (
    MeasurementOutcome,
    MeasurementSample,
    MeasurementTable,
)

DeltaQStore = MeasurementTable
FullLayoutSample = MeasurementSample

__all__ = ["DeltaQStore", "FullLayoutSample", "MeasurementOutcome"]
