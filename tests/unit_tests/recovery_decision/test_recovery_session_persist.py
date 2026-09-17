# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Session persistence and the calibration driver's two-round differential.

Three layers with explicit format versions, cross-process restore, the
opt-out equivalence (no store == pure in-memory path), and the driver's F4
face: the two-round incremental (preliminary session + frozen-table round)
equals a cold compile under the final table bit-for-bit (CPU stub path).
"""

import json
import subprocess
import sys
from types import SimpleNamespace

from recovery_decision_test_utils import compiler_args, layout_two_replicas_tp2_small

from megatron.core.recovery_decision.compiler import compile_recovery_portfolio
from megatron.core.recovery_decision.measurement import MeasurementSample, MeasurementTable
from megatron.core.recovery_decision.persist import (
    BASE_FORMAT,
    PUBLISH_FORMAT,
    STATE_FORMAT,
    SessionStore,
)

_LAYOUT = None


def _layout():
    global _LAYOUT
    if _LAYOUT is None:
        _LAYOUT = layout_two_replicas_tp2_small()
    return _LAYOUT


def _engine_run(tmp, *, table_path=None, store=None, return_artifacts=False):
    layout = _layout()
    args = compiler_args(layout.num_active_ranks)
    args.recovery_coverage_cardinality = 2
    args.recovery_coverage_depth = 2
    if table_path:
        args.recovery_measurement_table = table_path
    if store:
        args.recovery_session_store = store
    runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))
    return compile_recovery_portfolio(
        args=args,
        runtime=runtime,
        source_layout=layout,
        return_artifacts=return_artifacts,
    )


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


def test_three_layers_carry_versions_and_content(tmp_path):
    store = str(tmp_path / "session")
    _, artifacts = _engine_run(tmp_path, store=store, return_artifacts=True)
    raw = SessionStore(store)
    base = raw.load_base()
    publish = raw.load_publish()
    assert base["format"] == BASE_FORMAT and publish["format"] == PUBLISH_FORMAT
    assert base["identity"] == publish["identity"]
    assert publish["complete"] is True
    assert publish["table_digest"]
    lines = raw.replay_log()
    assert lines and lines[-1]["kind"] == "commit"
    state = lines[-1]["state"]
    assert state["format"] == STATE_FORMAT
    assert len(state["records"]) == len(artifacts.realizations)
    # The base layer carries the permanent assets; the state carries the
    # round-scoped logical state.
    assert "records" not in base and "memo" in base and "streams" in base
    assert "memo" not in state and "records" in state


def test_cross_process_restore_is_bit_identical(tmp_path):
    # Round-trip the snapshot through a REAL second process (a subprocess
    # restoring the session and re-serving the decisions): the decision
    # faces must match the parent process's byte for byte.
    store = str(tmp_path / "session")
    engine = _engine_run(tmp_path, store=store)
    expected = _decisions(engine)
    script = (
        "import json, sys\n"
        "sys.path[:0] = sys.argv[1:4]\n"
        "from types import SimpleNamespace\n"
        "from recovery_decision_test_utils import compiler_args, layout_two_replicas_tp2_small\n"
        "from megatron.core.recovery_decision.compiler import compile_recovery_portfolio\n"
        "layout = layout_two_replicas_tp2_small()\n"
        "args = compiler_args(layout.num_active_ranks)\n"
        "args.recovery_coverage_cardinality = 2\n"
        "args.recovery_coverage_depth = 2\n"
        "args.recovery_session_store = sys.argv[3]\n"
        "runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))\n"
        "engine = compile_recovery_portfolio(args=args, runtime=runtime, source_layout=layout)\n"
        "faces = {\n"
        "  (repr(k[0]), tuple(sorted(k[1]))): [v.utility, v.q_post, v.recovery_seconds, v.skeleton.name]\n"
        "  for k, v in engine.decisions.items()\n"
        "}\n"
        "print(repr({'faces': faces}))\n"
    )
    script_path = tmp_path / "restore_child.py"
    script_path.write_text(script)
    repo_root = str(__import__("pathlib").Path(__file__).resolve().parents[3])
    completed = subprocess.run(
        [
            sys.executable,
            str(script_path),
            repo_root + "/Megatron-LM",
            repo_root + "/tests/unit_tests/recovery_decision",
            store,
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    faces = eval(completed.stdout.splitlines()[-1], {"__builtins__": {}}, {})["faces"] if False else eval(
        completed.stdout.splitlines()[-1]
    )["faces"]
    ours = {
        (repr(identity[0]), tuple(sorted(identity[1]))): list(face)
        for identity, face in _decisions(engine).items()
    }
    assert faces == ours


def test_opt_out_matches_the_session_path(tmp_path):
    # Without a store the compile runs the identical in-memory path: the
    # served decisions equal a through-the-store run bit for bit.
    plain = _decisions(_engine_run(tmp_path))
    through_store = _decisions(_engine_run(tmp_path, store=str(tmp_path / "session")))
    assert plain == through_store


def test_driver_two_round_incremental_equals_cold(tmp_path):
    # F4: the driver's preliminary compile runs under a session; the
    # production compile carrying the SAME store path picks the frozen
    # table up as an incremental round. CPU stub path: driver-level
    # subprocess launches are stubbed by running the same two phases here.
    layout = _layout()
    _, warm = _engine_run(tmp_path, return_artifacts=True)
    rep = warm.representatives[0]
    table = MeasurementTable(
        samples=(
            MeasurementSample(
                template_id=rep.static.template_id,
                placement=rep.static.descriptor,
                measured_throughput=rep.static.q_low * 2.5,
                low_fidelity_throughput=rep.static.q_low,
            ),
        ),
        source="driver-stub",
    )
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps(table.to_document()))
    cold = _decisions(_engine_run(tmp_path, table_path=str(path)))
    store = str(tmp_path / "session")
    _engine_run(tmp_path, store=store)  # preliminary (table=None)
    incremental = _decisions(_engine_run(tmp_path, table_path=str(path), store=store))
    assert set(cold) == set(incremental)
    for identity, face in cold.items():
        assert incremental[identity] == face, identity
