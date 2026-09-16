# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Real-model specification axis for offline recovery search.

Axis separation (owner ruling 2026-09-06): the layer count ``L`` belongs to
the task-family axis (space size — a task id like ``n32l16`` pins ``L``);
the model dimensions belong to the model axis (divisibility-allowed TP set +
GEMM probe sizes + probe dtype — provided by :class:`RecoveryModelSpec`).
``num_layers`` on a spec is profiling/record metadata only;
:func:`apply_to_args` never writes it.

The module is a pure configuration pipeline: no GPU, no profiling, no search.
It composes with the existing single definition of the args-to-dims mapping
(``nonuniform_parallel_layout.stage_local_model_dims``) —
:func:`apply_to_args` writes exactly the attributes that mapping reads.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields, replace
from types import MappingProxyType, SimpleNamespace
from typing import Any, Mapping

from .shape_space import allowed_tp_sizes

_GEMM_DTYPES = ("bf16", "fp16")

_DIM_FIELDS = (
    "hidden_size",
    "num_attention_heads",
    "ffn_hidden_size",
    "padded_vocab_size",
)


@dataclass(frozen=True)
class RecoveryModelSpec:
    """One real model's dimensions and probe dtype.

    ``num_query_groups`` is ``None`` for models without group-query attention
    (classic GPT); under GQA it must divide ``num_attention_heads``.
    ``padded_vocab_size`` is the Megatron-padded value (the divisibility
    filter sees the padded number, not the raw tokenizer size).
    """

    name: str
    hidden_size: int
    ffn_hidden_size: int
    num_attention_heads: int
    num_query_groups: int | None
    padded_vocab_size: int
    num_layers: int
    gemm_dtype: str

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("model spec name must be non-empty")
        for field_name in (*_DIM_FIELDS, "num_layers"):
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer, got {value!r}")
        if self.gemm_dtype not in _GEMM_DTYPES:
            raise ValueError(f"gemm_dtype must be one of {_GEMM_DTYPES}, got {self.gemm_dtype!r}")
        if self.num_query_groups is not None:
            if not isinstance(self.num_query_groups, int) or self.num_query_groups <= 0:
                raise ValueError(f"num_query_groups must be a positive integer or None, got {self.num_query_groups!r}")
            if self.num_attention_heads % self.num_query_groups != 0:
                raise ValueError(
                    f"num_query_groups ({self.num_query_groups}) must divide "
                    f"num_attention_heads ({self.num_attention_heads})"
                )

    def model_dims(self) -> dict[str, int | None]:
        """Dims dict in ``stage_local_model_dims`` shape (None = not constrained)."""

        return {
            "hidden_size": self.hidden_size,
            "num_attention_heads": self.num_attention_heads,
            "num_query_groups": self.num_query_groups,
            "ffn_hidden_size": self.ffn_hidden_size,
            "padded_vocab_size": self.padded_vocab_size,
        }

    def stage_shape(self) -> tuple[int, int, int]:
        """Stage-cell probe shape ``(hidden, ffn, layers)`` at this model's true size."""

        return (self.hidden_size, self.ffn_hidden_size, self.num_layers)

    def model_dims_args(self) -> SimpleNamespace:
        """A minimal args namespace carrying exactly the dims ``_layer_flops_from_args`` reads."""

        return SimpleNamespace(
            hidden_size=self.hidden_size,
            ffn_hidden_size=self.ffn_hidden_size,
            num_attention_heads=self.num_attention_heads,
            group_query_attention=self.num_query_groups is not None,
            num_query_groups=self.num_query_groups,
            padded_vocab_size=self.padded_vocab_size,
            untie_embeddings_and_output_weights=False,
        )


# Preset registry. Padded vocab follows Megatron convention
# (make_vocab_size_divisible_by=128): llama2 32000 and llama3 128256 are
# already multiples of 128; GPT's 50257 pads to 50304.
MODEL_SPECS: Mapping[str, RecoveryModelSpec] = MappingProxyType(
    {
        spec.name: spec
        for spec in (
            RecoveryModelSpec(
                name="llama2-7b",
                hidden_size=4096,
                ffn_hidden_size=11008,
                num_attention_heads=32,
                num_query_groups=None,
                padded_vocab_size=32000,
                num_layers=32,
                gemm_dtype="bf16",
            ),
            RecoveryModelSpec(
                name="llama3-8b",
                hidden_size=4096,
                ffn_hidden_size=14336,
                num_attention_heads=32,
                num_query_groups=8,
                padded_vocab_size=128256,
                num_layers=32,
                gemm_dtype="bf16",
            ),
            RecoveryModelSpec(
                name="llama3-70b",
                hidden_size=8192,
                ffn_hidden_size=28672,
                num_attention_heads=64,
                num_query_groups=8,
                padded_vocab_size=128256,
                num_layers=80,
                gemm_dtype="bf16",
            ),
            RecoveryModelSpec(
                name="gpt3-6.7b",
                hidden_size=4096,
                ffn_hidden_size=16384,
                num_attention_heads=32,
                num_query_groups=None,
                padded_vocab_size=50304,
                num_layers=32,
                gemm_dtype="bf16",
            ),
            RecoveryModelSpec(
                name="gpt3-175b",
                hidden_size=12288,
                ffn_hidden_size=49152,
                num_attention_heads=96,
                num_query_groups=None,
                padded_vocab_size=50304,
                num_layers=96,
                gemm_dtype="bf16",
            ),
            RecoveryModelSpec(
                name="llama3-scaled-2k",
                hidden_size=2048,
                ffn_hidden_size=8192,
                num_attention_heads=32,
                num_query_groups=8,
                padded_vocab_size=128256,
                num_layers=8,
                gemm_dtype="bf16",
            ),
        )
    }
)


def _spec_from_mapping(mapping: Mapping[str, Any]) -> RecoveryModelSpec:
    """Strict construction: exactly the dataclass fields, nothing else."""

    expected = {field.name for field in fields(RecoveryModelSpec)}
    given = set(mapping)
    if given != expected:
        missing = sorted(expected - given)
        unknown = sorted(given - expected)
        raise ValueError(f"model spec fields mismatch: missing={missing}, unknown={unknown}")
    return RecoveryModelSpec(**dict(mapping))


def load_model_spec(name_or_path: str | os.PathLike[str], **overrides: Any) -> RecoveryModelSpec:
    """Load a spec by preset name or JSON file path, then apply field overrides.

    Precedence: ``overrides`` > file > preset. Custom models are plain JSON
    files carrying exactly the :class:`RecoveryModelSpec` fields.
    """

    key = os.fspath(name_or_path)
    looks_like_path = key.endswith(".json") or os.sep in key or os.path.exists(key)
    if looks_like_path:
        with open(key, encoding="utf-8") as handle:
            spec = _spec_from_mapping(json.load(handle))
    elif key in MODEL_SPECS:
        spec = MODEL_SPECS[key]
    else:
        raise ValueError(
            f"unknown model spec {key!r}: not a JSON path and not a preset "
            f"(presets: {sorted(MODEL_SPECS)})"
        )
    if overrides:
        spec = replace(spec, **overrides)
    return spec


def apply_to_args(args: Any, spec: RecoveryModelSpec) -> None:
    """Write the model-axis attributes onto a compiler args namespace.

    Writes exactly what ``stage_local_model_dims`` reads: the four plain dims
    plus the GQA pair (flag on + groups under GQA, flag off + stale groups
    removed wholesale). Never touches ``num_layers`` (task-family axis).
    """

    for field_name in _DIM_FIELDS:
        setattr(args, field_name, getattr(spec, field_name))
    if spec.num_query_groups is None:
        args.group_query_attention = False
        if hasattr(args, "num_query_groups"):
            delattr(args, "num_query_groups")
    else:
        args.group_query_attention = True
        args.num_query_groups = spec.num_query_groups


def allowed_tp(spec: RecoveryModelSpec, num_ranks: int) -> frozenset[int]:
    """Divisibility-allowed TP sizes for this model at ``num_ranks`` ranks."""

    return allowed_tp_sizes(spec.model_dims(), num_ranks)


__all__ = ["MODEL_SPECS", "RecoveryModelSpec", "allowed_tp", "apply_to_args", "load_model_spec"]
