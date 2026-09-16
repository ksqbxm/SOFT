# Copyright (c) 2026, Hygon Information Technology Co., Ltd.

"""Test bootstrap for the recovery-decision planner suite.

The planner lives in the Megatron-LM submodule (``megatron.core.recovery_decision``)
and is pure CPU Python plus the embedded Rust kernel, so the suite needs only
the submodule root on ``sys.path`` — no hcu patches, no distributed backend.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_DCU_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
_SUBMODULE_ROOT = os.path.join(_DCU_ROOT, "Megatron-LM")
for _path in (_SUBMODULE_ROOT, _HERE):
    if _path not in sys.path:
        sys.path.insert(0, _path)
