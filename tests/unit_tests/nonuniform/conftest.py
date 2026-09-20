# Copyright (c) 2026, Hygon Information Technology Co., Ltd.

"""Test bootstrap for the nonuniform parallel executor suite.

The executor tests import ``megatron.*`` (submodule) and ``hcu_megatron.*``
(patch layer) and rely on the hcu argument patches (feature arguments +
feature validation) being active, exactly like the production entry
``pretrain_gpt_nu.py``. Importing ``megatron_adaptor`` here activates them.
"""

import os
import sys

_DCU_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_SUBMODULE_ROOT = os.path.join(_DCU_ROOT, "Megatron-LM")
for _path in (_SUBMODULE_ROOT, _DCU_ROOT):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from hcu_megatron import \
    megatron_adaptor  # noqa: F401,E402  (activates patches)
