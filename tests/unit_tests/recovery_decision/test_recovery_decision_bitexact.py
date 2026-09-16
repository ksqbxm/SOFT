# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""H2': bit-exact equality of the served argmax between the production
compile and the exhaustive oracle.

The oracle (:mod:`tests.unit_tests.recovery_decision_oracle`) is a frozen
transcription of the certified-argmax spec (retranscribed 2026-09-02 from
the chain-spec pipeline): same reachable record set, every record fully
materialized, one decision per identity — the record's exhaustive argmax.
The production compile is certified lazily (strict SC2), so the two
equalities below are exactly the spec:

* per identity, the store's served decision equals the oracle's exhaustive
  argmax (``decisions`` compared in full — identity sets included);
* per fault context, online ``evaluate`` agrees (same argmax or the same
  abort reason), and the derived key-coverage sets are equal.

Everything is compared through order-sensitive nested ``repr`` projections
with plain ``==`` — floats are never ``approx``. The multi-node configs are
load-bearing: single-node symmetry can mask rank-label-dependent divergences
that only cross-rack topologies expose.

Heavy configurations run only with ``RECOVERY_ORACLE_GRID=extended``
(mirrors the ``RECOVERY_GOLDEN_GRID`` convention).
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout
from megatron.core.recovery_decision.compiler import compile_recovery_portfolio
from megatron.core.recovery_decision.engine import AbortRecovery
from recovery_decision_oracle import oracle_compile_recovery_portfolio
from recovery_decision_test_utils import (
    compiler_args,
    layout_three_replicas,
    layout_two_replicas_tp2_small,
)

MODEL_DIM_ATTRS = (
    "hidden_size",
    "num_attention_heads",
    "group_query_attention",
    "ffn_hidden_size",
    "padded_vocab_size",
)


def layout_two_small_l16() -> NonuniformParallelLayout:
    """Two TP2 single-stage replicas over 16 layers (the L=16 heap fixture)."""

    return NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": replica_id,
                    "num_microbatches": 1,
                    "stages": [
                        {
                            "layers": [0, 16],
                            "tp_size": 2,
                            "ranks": [2 * replica_id, 2 * replica_id + 1],
                        }
                    ],
                }
                for replica_id in range(2)
            ],
        }
    )


FIXTURES = {
    "two_small": layout_two_replicas_tp2_small,
    "three_replicas": layout_three_replicas,
    "two_small_l16": layout_two_small_l16,
}
WORLD_SIZES = {"two_small": 4, "three_replicas": 6, "two_small_l16": 4}
EVAL_CONTEXTS = {
    "two_small": [(0,), (1,), (2,), (3,), (0, 1), (0, 2), (1, 2), (2, 3)],
    "three_replicas": [(0,), (1,), (2,), (3,), (4,), (5,), (0, 1), (0, 3), (2, 4), (4, 5)],
    "two_small_l16": [(0,), (1,), (2,), (3,), (0, 1), (0, 2), (2, 3)],
}
# Curated so the default tier covers every semantic axis — cardinality 1/2,
# depth 1/2 (depth-2 explores data-lost children), dims on/off, fake ΔQ,
# k=4, L=16, and a cross-rack multi-node topology — while staying fast.
CORE_CONFIGS = (
    *[
        ("two_small", cardinality, depth, dims, 2, dq, "single")
        for cardinality in (1, 2)
        for depth in (1, 2)
        for dims in ("none", "set")
        for dq in ("empty", "fake")
    ],
    ("three_replicas", 1, 1, "none", 2, "empty", "single"),
    ("three_replicas", 1, 2, "set", 2, "empty", "single"),
    ("three_replicas", 2, 1, "none", 4, "fake", "single"),
    ("three_replicas", 2, 2, "set", 2, "empty", "single"),
    ("two_small_l16", 2, 1, "none", 2, "empty", "single"),
    ("three_replicas", 1, 1, "none", 2, "empty", "cross_rack"),
    ("three_replicas", 2, 1, "set", 2, "fake", "cross_rack"),
)
EXTENDED_CONFIGS = (
    *[
        ("three_replicas", cardinality, depth, dims, k, dq, "single")
        for cardinality in (1, 2)
        for depth in (1, 2)
        for dims in ("none", "set")
        for k in (2, 4)
        for dq in ("empty", "fake")
    ],
    # Depth 3: the only configs where records exist at two expansion depths,
    # so the chain's hop-2 certification is on the parity grid. (The old
    # depth-3 parity pin lived in the certificate-driver suite; it moved
    # here when that suite was deleted.)
    ("three_replicas", 1, 3, "set", 2, "empty", "single"),
    ("three_replicas", 2, 3, "none", 2, "empty", "single"),
    ("two_small_l16", 1, 2, "set", 4, "fake", "single"),
    ("two_small_l16", 2, 1, "set", 2, "fake", "cross_rack"),
)

_THREE_NODE_YAML = (
    "num_nodes: 3\ngpus_per_node: 2\nrank_to_node: [0, 0, 1, 1, 2, 2]\n"
    "rank_to_local_gpu: [0, 1, 0, 1, 0, 1]\nnode_to_rack: [0, 0, 1]\n"
)


def _config_id(config) -> str:
    fixture, cardinality, depth, dims, k, dq, topology = config
    return f"{fixture}|c{cardinality}|d{depth}|dims{dims}|k{k}|dq{dq}|{topology}"


def _make_args(world_size: int, config, topology_path: str | None) -> SimpleNamespace:
    _, cardinality, depth, dims, k, dq, _ = config
    base = vars(compiler_args(world_size))
    if dims == "none":
        base = {key: value for key, value in base.items() if key not in MODEL_DIM_ATTRS}
    args = SimpleNamespace(**base)
    args.recovery_physical_topology = topology_path
    args.recovery_coverage_cardinality = cardinality
    args.recovery_coverage_depth = depth
    args.recovery_representative_count = k
    args.recovery_full_layout_profile = "sparse" if dq == "fake" else "none"
    return args


def _make_runtime(fixture: str, *, dq: str) -> SimpleNamespace:
    layout = FIXTURES[fixture]()
    runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))
    if dq == "fake":
        runtime.profile_recovery_layout = lambda _layout: 10.0
    return runtime


def _evaluate_projection(engine, layout, faults) -> list:
    rows = []
    for fault in faults:
        try:
            evaluation = engine.evaluate(layout, list(fault))
        except AbortRecovery as abort:
            rows.append([",".join(map(str, fault)), f"ABORT:{abort.reason}"])
            continue
        rows.append(
            [
                ",".join(map(str, fault)),
                [
                    repr(evaluation.skeleton),
                    repr(evaluation.utility),
                    repr(evaluation.q_post),
                    repr(evaluation.recovery_seconds),
                ],
            ]
        )
    return rows


def _store_projection(engine) -> list:
    return [
        [repr(source), repr(delta), repr(evaluation.skeleton), repr(evaluation.utility)]
        + [repr(evaluation.q_post), repr(evaluation.recovery_seconds)]
        for (source, delta), evaluation in engine.decisions.items()
    ]


def _assert_config(config, cross_rack_path: str | None) -> None:
    fixture = config[0]
    layout = FIXTURES[fixture]()
    topology_path = cross_rack_path if config[6] == "cross_rack" else None
    args = _make_args(WORLD_SIZES[fixture], config, topology_path)
    runtime = _make_runtime(fixture, dq=config[5])

    production_engine = compile_recovery_portfolio(args=args, runtime=runtime, source_layout=layout)
    oracle_engine = oracle_compile_recovery_portfolio(
        args=args, runtime=runtime, source_layout=layout
    )
    # (a) the served decision per identity: identity sets AND argmaxes
    # (skeleton + full score reprs) must match the exhaustive oracle.
    assert _store_projection(production_engine) == _store_projection(oracle_engine)
    # (b) the derived key-coverage sets.
    assert production_engine.covered_keys == oracle_engine.covered_keys
    # (c) online evaluate per fault context: same argmax or same abort.
    assert _evaluate_projection(
        production_engine, layout, EVAL_CONTEXTS[fixture]
    ) == _evaluate_projection(oracle_engine, layout, EVAL_CONTEXTS[fixture])


@pytest.fixture(scope="module")
def cross_rack_yaml(tmp_path_factory):
    path = tmp_path_factory.mktemp("topology") / "three_node.yaml"
    path.write_text(_THREE_NODE_YAML, encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("config", CORE_CONFIGS, ids=_config_id)
def test_bitexact_core(config, cross_rack_yaml):
    """Served argmax == exhaustive argmax, bit-for-bit (core tier)."""

    _assert_config(config, cross_rack_yaml)


@pytest.mark.parametrize("config", EXTENDED_CONFIGS, ids=_config_id)
def test_bitexact_extended(config, cross_rack_yaml):
    """Served argmax == exhaustive argmax (extended tier)."""

    if os.environ.get("RECOVERY_ORACLE_GRID") != "extended":
        pytest.skip("extended tier: run with RECOVERY_ORACLE_GRID=extended")
    _assert_config(config, cross_rack_yaml)
