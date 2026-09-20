"""Pure-CPU tests for the recovery decision layer.

Deliberately minimal: sys.path bootstrap only, no hcu argument patches and no
distributed backend — the decision layer under ``megatron/core/recovery_decision``
must stay importable without either.
"""

import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
_MEGATRON_ROOT = os.path.join(_REPO_ROOT, "Megatron-LM")
for _path in (_MEGATRON_ROOT, _REPO_ROOT, os.path.dirname(__file__)):
    if _path not in sys.path:
        sys.path.insert(0, _path)
