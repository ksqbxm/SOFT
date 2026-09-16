# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Hard-constraint spec (real-model-search phase 2): the candidate pool is
tp <= 8, pp <= 8 (stage count), dp >= 2 (replica count) — module constants,
not flags; there is no unconstrained path. These tests pin the constraint
face everywhere it lives: enumeration, existence gates, the warm-start
family, the DP's stage-count axis, and the kernel-backed stream.
"""

from __future__ import annotations

import math
from itertools import islice

import pytest

from megatron.core.recovery_decision.bounds import BoundsTables
from megatron.core.recovery_decision.fault_cycle import FaultModel
from recovery_decision_test_shims import DeltaQStore
from megatron.core.recovery_decision.generation import RateTables
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.quotient import QuotientStream
from megatron.core.recovery_decision.shape_space import (
    MAX_STAGES,
    MAX_TP_SIZE,
    MIN_REPLICAS,
    allowed_tp_sizes,
    any_dims_ok_shape,
    replica_profiles,
    shapes,
)
from megatron.core.recovery_decision.warm_start import family_shapes
from recovery_decision_test_utils import (
    compiler_args,
    layout_three_replicas,
    single_node_topology,
)


def _tables(num_ranks: int) -> BoundsTables:
    profile = PrimitiveProfile.synthetic_default(tuple(range(1, num_ranks + 1)))
    return BoundsTables.build(
        profile=profile,
        measurement=DeltaQStore(),
        fault_model=FaultModel(1.0, 3600.0),
        num_ranks=num_ranks,
    )


def _constraint_ok(shape) -> bool:
    return (
        len(shape.profiles) >= MIN_REPLICAS
        and all(len(profile.sizes) <= MAX_STAGES for profile in shape.profiles)
        and all(
            size <= MAX_TP_SIZE for profile in shape.profiles for size in profile.sizes
        )
    )


def test_constraint_constants_pinned() -> None:
    assert (MAX_TP_SIZE, MAX_STAGES, MIN_REPLICAS) == (8, 8, 2)


@pytest.mark.parametrize(
    ("num_ranks", "layers", "cap"),
    [(4, 2, 2), (6, 2, 3), (6, 4, 4), (8, 8, 8), (7, 16, 4)],
)
def test_every_enumerated_shape_satisfies_the_pool_constraints(num_ranks, layers, cap) -> None:
    enumerated = list(islice(shapes(num_ranks, layers, cap), 200_000))
    assert enumerated, "the small grids must not be emptied by the constraints"
    assert all(_constraint_ok(shape) for shape in enumerated)


def test_dp1_profile_survives_replica_profiles_but_never_as_a_shape() -> None:
    # replica_profiles describes ONE replica (dp axis absent by definition);
    # the pool constraint binds at shape level.
    singles = [profile for profile in islice(replica_profiles(4, 4), 500)]
    assert singles
    for num_ranks, layers, cap in ((4, 4, 4), (8, 16, 8)):
        for shape in islice(shapes(num_ranks, layers, cap), 50_000):
            assert len(shape.profiles) >= MIN_REPLICAS


def test_allowed_tp_capped_at_eight() -> None:
    dims = {"hidden_size": 4096, "num_attention_heads": 32, "num_query_groups": None,
            "ffn_hidden_size": 11008, "padded_vocab_size": 32000}  # llama2-7b: no GQA
    assert allowed_tp_sizes(dims, 32) == frozenset({1, 2, 4, 8})


def test_dp2_emptiness_decided_never_assumed() -> None:
    # allowed={2}, n=2, L=1: the dp=1 profile (tp2 single stage) exists, but no
    # dp>=2 partition does — the exact-cover gate must return False.
    assert any_dims_ok_shape(2, 1, 2, frozenset({2})) is False
    # The same grid WITH dp=1 legal pre-change is the regression pin: the
    # gate's answer flips exactly because the pool spec changed.
    assert any_dims_ok_shape(4, 2, 2, frozenset({1, 2, 4})) is True


def test_replica_profiles_stage_cap() -> None:
    for profile in islice(replica_profiles(16, 16), 5_000):
        assert len(profile.sizes) <= MAX_STAGES


def test_warm_start_family_is_pool_compliant() -> None:
    layout = layout_three_replicas()
    args = compiler_args(layout.num_active_ranks)
    tables = _tables(layout.num_active_ranks)
    from types import SimpleNamespace

    allowed = allowed_tp_sizes(
        {
            "hidden_size": args.hidden_size,
            "num_attention_heads": args.num_attention_heads,
            "num_query_groups": None,
            "ffn_hidden_size": args.ffn_hidden_size,
            "padded_vocab_size": args.padded_vocab_size,
        },
        layout.num_active_ranks,
    )
    for delta in ((0,), (1,), (2,)):
        survivors = tuple(rank for rank in layout.active_ranks if rank not in delta)
        record = SimpleNamespace(
            source=layout, delta=delta,
            space=(len(survivors), layout.num_layers, min(len(survivors), layout.total_num_microbatches)),
        )
        family = family_shapes(record, allowed, tables, {})
        assert family, f"delta={delta}: the dp>=2 family must stay non-empty here"
        assert all(_constraint_ok(shape) for shape in family)


def test_rate_dp_stage_axis_matches_bruteforce() -> None:
    # f's k axis must equal brute force over pp<=8 profiles: for every (v, l),
    # min over <=8-stage profiles of max(stage_layers * unit[size]).
    num_ranks, layers = 6, 4
    sizes = frozenset({1, 2, 4})
    tables = _tables(num_ranks)
    rates = RateTables(num_ranks, layers, 4, sizes, tables)
    unit = rates._unit
    for v in range(1, num_ranks + 1):
        for l in range(1, layers + 1):
            best = math.inf
            for profile in replica_profiles(v, l):
                if len(profile.sizes) > MAX_STAGES:
                    continue
                if any(size not in sizes for size in profile.sizes):
                    continue
                cost = max(cut * unit[size] for size, cut in zip(profile.sizes, profile.cut))
                best = min(best, cost)
            assert rates._f[v][l] == best, (v, l)


def test_kernel_stream_emits_only_pool_shapes() -> None:
    num_ranks, layers, microbatches = 6, 4, 4
    tables = _tables(num_ranks)
    stream = QuotientStream(
        num_ranks=num_ranks, num_layers=layers, total_microbatches=microbatches,
        allowed=None, tables=tables,
    )
    seen = 0
    for _position, shape, _bound in islice(stream.positions(0), 5_000):
        assert _constraint_ok(shape._materialize())
        seen += 1
    assert seen > 100, "the small grid must emit members under the constraints"


def test_single_node_topology_still_builds() -> None:
    # Guards the fixture import surface used above (cheap canary).
    assert single_node_topology(8).num_nodes == 1
