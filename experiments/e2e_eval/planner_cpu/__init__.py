"""Offline view of the shared planner sources, without training package initialization.

The controller and trainer exchange only serialized layouts. Relative imports
keep each view self-contained, even if both are used in the same process.
"""
from ..config import ROOT

__path__ = [str(ROOT / "Megatron-LM" / "megatron" / "core")]
