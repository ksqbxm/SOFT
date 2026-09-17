# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Frozen-table round differentials (main line B).

The round matrix — added / changed-value / removed measured identities,
newly-infeasible verdicts, retractions (feasible again), and the
COMM_FAILURE refusal — must re-derive incrementally to the SAME decisions,
scores and layouts as a cold compile under the new table (bit-level).
Retraction is a handled flip plus one re-judged position: zero bookkeeping.
"""

import json
from types import SimpleNamespace

import pytest
from recovery_decision_test_shims import DeltaQStore
from recovery_decision_test_utils import compiler_args, layout_two_replicas_tp2_small

from megatron.core.recovery_decision.compiler import compile_recovery_portfolio
from megatron.core.recovery_decision.measurement import (
    MeasurementOutcome,
    MeasurementSample,
    MeasurementTable,
)

_LAYOUT = None


def _layout():
    global _LAYOUT
    if _LAYOUT is None:
        _LAYOUT = layout_two_replicas_tp2_small()
    return _LAYOUT


def _run(tmp, *, table_path=None, store=None, return_artifacts=False):
    args = compiler_args(_layout().num_active_ranks)
    args.recovery_coverage_cardinality = 2
    args.recovery_coverage_depth = 2
    if table_path:
        args.recovery_measurement_table = table_path
    if store:
        args.recovery_session_store = store
    runtime = SimpleNamespace(topology=_layout().build_topology(untied_embeddings=False))
    return compile_recovery_portfolio(
        args=args,
        runtime=runtime,
        source_layout=_layout(),
        return_artifacts=return_artifacts,
    )


def _write(tmp, name, table):
    path = tmp / name
    path.write_text(json.dumps(table.to_document()))
    return str(path)


def _decisions(engine):
    return {
        identity: (
            evaluation.utility,
            evaluation.q_post,
            evaluation.recovery_seconds,
            evaluation.skeleton.name,
        )
        for identity, evaluation in engine.decisions.items()
    }


def _representative_face():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        _, artifacts = _run(Path(tmp), return_artifacts=True)
    rep = artifacts.representatives[0]
    return rep.static.template_id, rep.static.descriptor, rep.static.q_low


def test_round_matrix_incremental_equals_cold(tmp_path):
    template_id, descriptor, q_low = _representative_face()
    cold_layout = _layout()

    def table_for(value, source):
        return MeasurementTable(
            samples=(
                MeasurementSample(
                    template_id=template_id,
                    placement=descriptor,
                    measured_throughput=value,
                    low_fidelity_throughput=q_low,
                ),
            ),
            source=source,
        )

    cases = [
        ("added", table_for(q_low * 3.0, "added")),
        ("changed", table_for(q_low * 0.5, "changed")),
        ("removed", MeasurementTable(samples=(), source="removed")),
    ]
    for label, table in cases:
        path = _write(tmp_path, f"{label}.json", table)
        cold = _decisions(_run(tmp_path, table_path=path))
        store = str(tmp_path / f"session-{label}")
        # Round 1 seeds the session under the EMPTY table; round 2 applies
        # the case's table incrementally.
        _run(tmp_path, store=store)
        incremental = _decisions(_run(tmp_path, table_path=path, store=store))
        assert set(cold) == set(incremental), label
        for identity, face in cold.items():
            assert incremental[identity] == face, (label, identity)


def test_round_with_infeasible_and_retraction(tmp_path):
    template_id, descriptor, q_low = _representative_face()
    infeasible = MeasurementTable(
        samples=(
            MeasurementSample(
                template_id=template_id,
                placement=descriptor,
                outcome=MeasurementOutcome.INFEASIBLE,
                detail="unit-test OOM",
            ),
        ),
        source="infeasible",
    )
    path = _write(tmp_path, "infeasible.json", infeasible)
    store = str(tmp_path / "session")
    _run(tmp_path, store=store)
    engine_inf = _run(tmp_path, table_path=path, store=store)
    for evaluation in engine_inf.decisions.values():
        assert evaluation.q_post > 0.0, "an infeasible identity was served"
    # Retraction: the verdict goes away — the identity is feasible again and
    # the round re-prices it at the analytical value with no leftover stamp.
    empty = _write(tmp_path, "retracted.json", MeasurementTable(samples=(), source="clean"))
    cold = _decisions(_run(tmp_path, table_path=empty))
    incremental = _decisions(_run(tmp_path, table_path=empty, store=store))
    assert incremental == cold


def test_comm_failure_table_is_refused(tmp_path):
    template_id, descriptor, _q_low = _representative_face()
    broken = MeasurementTable(
        samples=(
            MeasurementSample(
                template_id=template_id,
                placement=descriptor,
                outcome=MeasurementOutcome.COMM_FAILURE,
                detail="unit-test link flap",
            ),
        ),
        source="broken",
    )
    path = _write(tmp_path, "broken.json", broken)
    store = str(tmp_path / "session")
    _run(tmp_path, store=store)
    with pytest.raises(RuntimeError, match="communication failure"):
        _run(tmp_path, table_path=path, store=store)


def test_handled_flip_is_zero_bookkeeping(tmp_path):
    # After a retraction round, no record may carry a handled stamp for the
    # retracted identity: the flip removed it and the walk re-judged the
    # position (observable through the re-served decisions matching cold).
    template_id, descriptor, _q_low = _representative_face()
    infeasible = MeasurementTable(
        samples=(
            MeasurementSample(
                template_id=template_id,
                placement=descriptor,
                outcome=MeasurementOutcome.INFEASIBLE,
            ),
        ),
        source="infeasible",
    )
    path = _write(tmp_path, "infeasible.json", infeasible)
    store = str(tmp_path / "session")
    _run(tmp_path, store=store)
    _run(tmp_path, table_path=path, store=store)
    retracted = _write(tmp_path, "clean.json", MeasurementTable(samples=(), source="clean"))
    engine = _run(tmp_path, table_path=retracted, store=store)
    cold = _decisions(_run(tmp_path, table_path=retracted))
    assert _decisions(engine) == cold
