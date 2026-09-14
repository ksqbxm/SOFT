# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Golden tests for the deterministic stub recovery engine.

Each fixture pins the full decision surface for one (layout, fault) pair so an
e2e recovery failure can be triaged into "stub decided wrong" versus
"recovery mechanism executed the right decision wrong" — the P4 prerequisite
from the porting plan (§6.1). Fixtures live in ``golden/stub_decisions.yaml``.
"""

from pathlib import Path

import pytest
import yaml

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout
from megatron.core.nonuniform_parallel_recovery_policy import RecoveryAction
from megatron.core.nonuniform_parallel_recovery_stub import (
    AbortRecovery,
    StubRecoveryEngine,
    _StubDirective,
    validate_stub_fault_table,
)

_FIXTURES = Path(__file__).resolve().parent / "golden" / "stub_decisions.yaml"
_RAW = yaml.safe_load(_FIXTURES.read_text(encoding="utf-8"))
_LAYOUTS = {name: NonuniformParallelLayout.from_dict(spec) for name, spec in _RAW["layouts"].items()}


def _engine_for(case) -> StubRecoveryEngine:
    directives = {}
    for entry in case.get("chain", [case]):
        action = RecoveryAction(entry["directive"])
        directives[frozenset(entry["kill_ranks"])] = _StubDirective(action=action)
    return StubRecoveryEngine(directives)


@pytest.mark.parametrize(
    "case",
    [case for case in _RAW["cases"] if "chain" not in case],
    ids=lambda case: case["name"],
)
def test_stub_decision_matches_golden(case):
    layout = _LAYOUTS[case["layout"]]
    engine = _engine_for(case)
    expect = case["expect"]

    if "abort" in expect:
        with pytest.raises(AbortRecovery, match=expect["abort"]):
            engine.decide(layout, case["kill_ranks"])
        return

    decision = engine.decide(layout, case["kill_ranks"])
    assert decision.action is RecoveryAction(expect["action"])
    assert decision.action.value == expect["action"]
    assert tuple(decision.target_layout.active_ranks) == tuple(expect["active_ranks"])
    assert len(decision.target_layout.replicas) == expect["replica_count"]
    assert decision.target_layout.total_num_microbatches == expect["total_microbatches"]
    assert tuple(decision.retired_replica_ids) == tuple(expect["retired"])
    assert set(decision.failed_ranks).isdisjoint(decision.target_layout.active_ranks)
    # Pin the full serialized target layout: a wrong survivor-to-stage or
    # microbatch binding must fail here even when the aggregate counts hold.
    assert decision.target_layout.to_dict() == expect["target"]


def test_stub_chain_replay_matches_golden_final_layout():
    case = next(c for c in _RAW["cases"] if "chain" in c)
    layout = _LAYOUTS[case["layout"]]
    engine = _engine_for(case)

    current = layout
    for entry in case["chain"]:
        current = engine.decide(current, entry["kill_ranks"]).target_layout

    assert tuple(current.active_ranks) == tuple(case["expect"]["final_active_ranks"])
    assert current.total_num_microbatches == case["expect"]["final_total_microbatches"]
    assert current.to_dict() == case["expect"]["final_target"]


def test_stub_is_deterministic_across_engine_instances():
    # Recovery correctness needs every rank/process to derive the identical
    # decision for the same (layout, fault); fresh engine instances (as each
    # rank constructs one) must agree bit-for-bit.
    layout = _LAYOUTS["triple_tp2"]
    first = StubRecoveryEngine().decide(layout, [2])
    second = StubRecoveryEngine().decide(layout, [2])
    assert first.target_layout.to_dict() == second.target_layout.to_dict()
    assert first.reason == second.reason


def test_stub_rejects_duplicate_failed_ranks():
    layout = _LAYOUTS["triple_tp2"]
    with pytest.raises(ValueError, match="duplicates"):
        StubRecoveryEngine().decide(layout, [2, 2])


def test_validate_stub_fault_table_loads_directives_and_replays_chain(tmp_path):
    """The production startup entry parses per-fault directives and replays them."""

    table = tmp_path / "faults.yaml"
    table.write_text(
        "faults:\n"
        "  - iteration: 10\n"
        "    kill_ranks: [2]\n"
        "    recovery_action: reconfigure\n"
        "  - iteration: 20\n"
        "    kill_ranks: [4]\n"
        "    recovery_action: retire_replica\n",
        encoding="utf-8",
    )
    engine = validate_stub_fault_table(table, source_layout=_LAYOUTS["triple_tp2"])
    first = engine.decide(_LAYOUTS["triple_tp2"], [2])
    assert first.action is RecoveryAction.RECONFIGURE
    second = engine.decide(first.target_layout, [4])
    assert second.action is RecoveryAction.RETIRE_REPLICA
    assert tuple(second.target_layout.active_ranks) == (0, 1, 3)

    # The default directive is reconfigure when recovery_action is omitted.
    default_table = tmp_path / "default.yaml"
    default_table.write_text(
        "faults:\n  - iteration: 10\n    kill_ranks: [2]\n", encoding="utf-8"
    )
    engine = validate_stub_fault_table(default_table, source_layout=_LAYOUTS["triple_tp2"])
    assert engine.decide(_LAYOUTS["triple_tp2"], [2]).action is RecoveryAction.RECONFIGURE


def test_validate_stub_fault_table_rejects_unknown_directive(tmp_path):
    table = tmp_path / "faults.yaml"
    table.write_text(
        "faults:\n  - iteration: 10\n    kill_ranks: [2]\n    recovery_action: shrink\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="reconfigure or retire_replica"):
        validate_stub_fault_table(table, source_layout=_LAYOUTS["triple_tp2"])


def test_validate_stub_fault_table_rejects_unrecoverable_chain(tmp_path):
    # Both ranks of the single tp2 replica die: no legal decision exists, and
    # the startup replay must surface it before training starts.
    table = tmp_path / "faults.yaml"
    table.write_text(
        "faults:\n  - iteration: 10\n    kill_ranks: [0, 1]\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="no legal stub recovery decision"):
        validate_stub_fault_table(table, source_layout=_LAYOUTS["single_tp2"])


def test_validate_stub_fault_table_rejects_ranks_absent_from_layout(tmp_path):
    # Rank 9 is outside the layout; the replayed chain must reject it at startup.
    table = tmp_path / "faults.yaml"
    table.write_text(
        "faults:\n  - iteration: 10\n    kill_ranks: [0, 9]\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="not present in the layout"):
        validate_stub_fault_table(table, source_layout=_LAYOUTS["single_tp2"])
