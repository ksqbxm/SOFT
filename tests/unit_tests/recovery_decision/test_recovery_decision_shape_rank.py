# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Class count, template-inverse, and dims-filter tests.

``shape_count`` must match the drained enumeration total, ``shape_of_template``
must invert ``materialize`` + ``template_id``, and the dims helpers must be
exactly equivalent to the layout-level ``validate_stage_local_model_dims``
filter, including genuinely empty spaces (the ``allowed == {1}`` capacity
corner). The enumeration-order property that ``shape_rank``/``shape_at`` used
to pin is carried by the quotient suite (the trie stream against the scan
reference); the rank/unrank machinery itself is gone with the scan.
"""

from __future__ import annotations

import random

import pytest

from megatron.core.recovery_decision.context import template_id_of_layout
from megatron.core.recovery_decision.shape_rank import shape_count, shape_of_template
from megatron.core.recovery_decision.shape_space import (
    allowed_tp_sizes,
    any_dims_ok_shape,
    materialize,
    shape_dims_ok,
    shapes,
)

# The pinned count grid (mirrors test_recovery_decision_shape_space) plus
# max_replicas < num_ranks truncation points (T3) and mixed cases.
RANK_CASES = (
    (2, 2, 2),
    (4, 2, 2),
    (4, 2, 4),
    (5, 2, 5),
    (5, 2, 3),
    (6, 2, 6),
    (7, 2, 7),
    (4, 4, 4),
    (6, 4, 3),
    (6, 4, 6),
    (4, 8, 4),
    (5, 8, 5),
    (7, 8, 7),
    (8, 4, 8),
    (4, 16, 4),
    (4, 16, 2),
    (6, 3, 4),
    (5, 6, 5),
    (4, 6, 4),
)


@pytest.mark.parametrize("num_ranks,layers,max_replicas", RANK_CASES)
def test_count_matches_enumeration(num_ranks, layers, max_replicas):
    assert shape_count(num_ranks, layers, max_replicas) == len(
        list(shapes(num_ranks, layers, max_replicas))
    )


def test_count_on_the_large_pinned_space():
    # Pool spec (dp >= 2) pin: the dp = 1 block of the old 291601 pin is
    # gone; verified against the direct enumeration (test above) at landing.
    assert shape_count(7, 16, 7) == 237337


@pytest.mark.parametrize("num_ranks,layers,max_replicas", RANK_CASES)
def test_shape_of_template_round_trip(num_ranks, layers, max_replicas):
    enumerated = list(shapes(num_ranks, layers, max_replicas))
    checked = (
        enumerated
        if len(enumerated) <= 40
        else (
            enumerated[:10]
            + enumerated[len(enumerated) // 2 : len(enumerated) // 2 + 10]
            + enumerated[-10:]
            + random.Random(num_ranks * 100 + layers).sample(enumerated, 10)
        )
    )
    for shape in checked:
        template = template_id_of_layout(materialize(shape, max_replicas))
        recovered, microbatches = shape_of_template(template)
        assert recovered == shape
        assert sum(microbatches) == max_replicas


def _dims_ok_via_layout(shape, model_dims, total_microbatches):
    # Mirror stage_local_model_dims: every key present, missing values as None
    # (the validator skips None dimensions).
    full = {
        "hidden_size": None,
        "num_attention_heads": None,
        "ffn_hidden_size": None,
        "num_query_groups": None,
        "padded_vocab_size": None,
        **model_dims,
    }
    try:
        materialize(shape, total_microbatches).validate_stage_local_model_dims(**full)
    except Exception:
        return False
    return True


DIMS_CASES = (
    (4, 2, 4, {"hidden_size": 8, "num_attention_heads": 4, "ffn_hidden_size": 16}),
    (4, 2, 4, {"hidden_size": 7, "num_attention_heads": 4, "ffn_hidden_size": 16}),
    (6, 4, 6, {"hidden_size": 12, "num_attention_heads": 6, "ffn_hidden_size": 24}),
    (6, 4, 6, {"hidden_size": 30, "num_attention_heads": 14, "ffn_hidden_size": 5}),
    (5, 8, 5, {"hidden_size": 8}),
    (5, 8, 5, {}),
    (4, 16, 2, {"hidden_size": 8, "padded_vocab_size": 16}),
)


@pytest.mark.parametrize("num_ranks,layers,max_replicas,model_dims", DIMS_CASES)
def test_dims_helpers_match_layout_validation(num_ranks, layers, max_replicas, model_dims):
    allowed = allowed_tp_sizes(model_dims, num_ranks)
    assert 1 in allowed
    enumerated = list(shapes(num_ranks, layers, max_replicas))
    brute = [s for s in enumerated if _dims_ok_via_layout(s, model_dims, max_replicas)]
    filtered = [s for s in enumerated if shape_dims_ok(s, allowed)]
    assert filtered == brute
    assert any_dims_ok_shape(num_ranks, layers, max_replicas, allowed) == bool(brute)


def test_dims_emptiness_via_capacity():
    # allowed == {1} with num_ranks beyond layers * max_replicas: every replica
    # would need one rank per layer, so the space is genuinely empty and the
    # exact DP must say so (never assume non-emptiness).
    allowed = frozenset({1})
    assert not any_dims_ok_shape(5, 2, 2, allowed)
    assert list(shapes(5, 2, 2))  # the unfiltered space itself is not empty
    assert not [s for s in shapes(5, 2, 2) if shape_dims_ok(s, allowed)]
    assert any_dims_ok_shape(4, 2, 2, allowed)  # 4 <= 2 * 2: exactly fillable
