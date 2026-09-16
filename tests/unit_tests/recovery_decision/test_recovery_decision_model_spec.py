# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Model-axis spec interface: registry, loader precedence, args plumbing, allowed sets.

Pure configuration pipeline — no GPU, no profiling (the profile="none"
fixture discipline is untouched by design).
"""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, asdict
from types import SimpleNamespace
from typing import Any

import pytest

from megatron.core.nonuniform_parallel_layout import stage_local_model_dims
from megatron.core.recovery_decision.model_spec import (
    MODEL_SPECS,
    RecoveryModelSpec,
    allowed_tp,
    apply_to_args,
    load_model_spec,
)

PRESET_NAMES = {
    "llama2-7b",
    "llama3-8b",
    "llama3-70b",
    "gpt3-6.7b",
    "gpt3-175b",
    "llama3-scaled-2k",
}

# Divisibility-allowed TP sets at 32 ranks under the pool spec's MAX_TP_SIZE
# cap (phase 2a): GQA-8 models collapse to {1,2,4,8} by divisibility alone;
# the no-GQA models are where the cap genuinely binds (llama2-7b/gpt3-6.7b
# would allow 16/32, gpt3-175b 12/16/24/32, by divisibility alone).
ALLOWED_TP_AT_32 = {
    "llama2-7b": frozenset({1, 2, 4, 8}),
    "llama3-8b": frozenset({1, 2, 4, 8}),
    "llama3-70b": frozenset({1, 2, 4, 8}),
    "gpt3-6.7b": frozenset({1, 2, 4, 8}),
    "gpt3-175b": frozenset({1, 2, 3, 4, 6, 8}),
    "llama3-scaled-2k": frozenset({1, 2, 4, 8}),
}


def test_registry_is_the_six_presets_and_immutable() -> None:
    assert set(MODEL_SPECS) == PRESET_NAMES
    with pytest.raises(TypeError):
        MODEL_SPECS["extra"] = MODEL_SPECS["llama3-8b"]  # type: ignore[index]


def test_specs_are_frozen() -> None:
    with pytest.raises(FrozenInstanceError):
        MODEL_SPECS["llama3-8b"].hidden_size = 1  # type: ignore[misc]


@pytest.mark.parametrize("name", sorted(PRESET_NAMES))
def test_allowed_tp_sets_pinned_at_32(name: str) -> None:
    assert allowed_tp(MODEL_SPECS[name], 32) == ALLOWED_TP_AT_32[name]


@pytest.mark.parametrize(
    ("name", "num_ranks", "expected"),
    [
        ("llama3-8b", 8, frozenset({1, 2, 4, 8})),
        ("llama3-70b", 8, frozenset({1, 2, 4, 8})),
        ("llama2-7b", 8, frozenset({1, 2, 4, 8})),
        ("gpt3-6.7b", 8, frozenset({1, 2, 4, 8})),
        ("gpt3-175b", 8, frozenset({1, 2, 3, 4, 6, 8})),
        ("gpt3-175b", 7, frozenset({1, 2, 3, 4, 6})),
    ],
)
def test_allowed_tp_sets_pinned_at_smaller_worlds(name: str, num_ranks: int, expected: frozenset[int]) -> None:
    assert allowed_tp(MODEL_SPECS[name], num_ranks) == expected


def test_load_by_preset_name() -> None:
    assert load_model_spec("llama3-8b") is MODEL_SPECS["llama3-8b"]


def _write_spec(path: Any, spec: RecoveryModelSpec) -> None:
    path.write_text(json.dumps(asdict(spec)), encoding="utf-8")


def test_load_from_json_file(tmp_path: Any) -> None:
    spec = RecoveryModelSpec(
        name="custom-gpt",
        hidden_size=5120,
        ffn_hidden_size=20480,
        num_attention_heads=40,
        num_query_groups=None,
        padded_vocab_size=50304,
        num_layers=40,
        gemm_dtype="fp16",
    )
    target = tmp_path / "custom_gpt.json"
    _write_spec(target, spec)
    assert load_model_spec(str(target)) == spec


def test_loader_precedence_override_beats_file_and_preset(tmp_path: Any) -> None:
    target = tmp_path / "custom.json"
    _write_spec(
        target,
        RecoveryModelSpec(
            name="custom",
            hidden_size=5120,
            ffn_hidden_size=20480,
            num_attention_heads=40,
            num_query_groups=None,
            padded_vocab_size=50304,
            num_layers=40,
            gemm_dtype="bf16",
        ),
    )
    loaded = load_model_spec(str(target), gemm_dtype="fp16")
    assert loaded.gemm_dtype == "fp16"
    from_preset = load_model_spec("llama3-8b", num_query_groups=None)
    assert from_preset.num_query_groups is None
    assert from_preset.name == "llama3-8b"


def test_unknown_name_lists_presets() -> None:
    with pytest.raises(ValueError, match="llama3-8b"):
        load_model_spec("gpt4")


def test_json_schema_is_strict(tmp_path: Any) -> None:
    target = tmp_path / "bad.json"
    target.write_text(json.dumps({"name": "x", "hidden_size": 8}), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        load_model_spec(str(target))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gemm_dtype": "fp8"},
        {"hidden_size": 0},
        {"padded_vocab_size": -1},
        {"num_layers": 0},
        {"num_query_groups": 0},
        {"num_query_groups": 12},  # does not divide 32 heads
    ],
)
def test_spec_validation(kwargs: dict[str, Any]) -> None:
    base = asdict(MODEL_SPECS["llama3-8b"])
    base.update(kwargs)
    with pytest.raises(ValueError):
        RecoveryModelSpec(**base)


def _fresh_args() -> SimpleNamespace:
    args = SimpleNamespace(
        num_layers=16,
        hidden_size=8,
        num_attention_heads=4,
        group_query_attention=False,
        ffn_hidden_size=16,
        padded_vocab_size=16,
    )
    return args


def test_apply_to_args_gqa_model_matches_stage_local_model_dims() -> None:
    args = _fresh_args()
    spec = MODEL_SPECS["llama3-8b"]
    apply_to_args(args, spec)
    assert stage_local_model_dims(args) == spec.model_dims()
    assert args.num_query_groups == 8
    # Task-family axis untouched: the layer count stays whatever the task set.
    assert args.num_layers == 16


def test_apply_to_args_non_gqa_model_disarms_stale_gqa_attrs() -> None:
    args = _fresh_args()
    args.group_query_attention = True
    args.num_query_groups = 16  # stale value from a previous model
    spec = MODEL_SPECS["gpt3-6.7b"]
    apply_to_args(args, spec)
    dims = stage_local_model_dims(args)
    assert dims["num_query_groups"] is None
    assert dims == spec.model_dims()
    assert not hasattr(args, "num_query_groups")


def test_stage_shape_is_true_model_size() -> None:
    spec = MODEL_SPECS["gpt3-175b"]
    assert spec.stage_shape() == (12288, 49152, 96)


def test_preset_padded_vocab_follows_megatron_convention() -> None:
    for name, padded in (
        ("llama2-7b", 32000),
        ("llama3-8b", 128256),
        ("gpt3-6.7b", 50304),
        ("gpt3-175b", 50304),
    ):
        assert MODEL_SPECS[name].padded_vocab_size == padded
        assert padded % 128 == 0
