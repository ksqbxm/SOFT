"""CPU protocol regressions for the SOFT recovery group changes."""
from concurrent.futures import ThreadPoolExecutor
from threading import Condition
from types import SimpleNamespace

import pytest
from megatron.core.nonuniform_parallel_layout import (NonuniformParallelLayout,
                                                      ParameterSemanticId)
from megatron.core.nonuniform_parallel_migration import ParameterSpec
from megatron.core.nonuniform_parallel_recovery_policy import (
    RecoveryAction, RecoveryDecision)
from megatron.core.nonuniform_parallel_recovery_transfer import \
    _peer_connection_rounds

from experiments.e2e_eval.config import MODELS, layout
from hcu_megatron.features_manager.nonuniform import \
    nonuniform_recovery_engine as engine
from multi.check_nodes.probe_group_construction import specs


@pytest.mark.parametrize("conflicting", [False, True])
def test_store_coordinates_schema_search_and_idle_survivor(monkeypatch, conflicting):
    source = NonuniformParallelLayout.from_dict(layout(MODELS["8b"], 32))
    target_spec = source.to_dict()
    target_spec["replicas"] = target_spec["replicas"][:1]
    target = NonuniformParallelLayout.from_dict(target_spec)
    # A target with multiple idle survivors; none may disappear before agreement.
    survivors = list(range(31))
    key = ParameterSemanticId("output", None, "weight")
    monkeypatch.setattr(engine, "_param_schema_from_model", lambda source, rank, model, local_only:
                        {key: ParameterSpec(0, 1, (8 if conflicting and rank == 1 else 4,))})
    searches = []

    def search(source, failed, args, merged, budget):
        searches.append(args.rank)
        assert merged[key].logical_shape == (4,)
        return RecoveryDecision(RecoveryAction.RECONFIGURE, source, target, failed, (1,), "test")

    monkeypatch.setattr(engine, "_planner_decision", search)
    ready = Condition()
    values = {}

    class Store:
        def set(self, key, value):
            with ready:
                values[key] = value.encode()
                ready.notify_all()

        def get(self, key):
            with ready:
                assert ready.wait_for(lambda: key in values, timeout=15)
                return values[key]

    store = Store()

    def decide(rank):
        return engine.decide_recovery_via_store(source, [31], None, SimpleNamespace(rank=rank), store)
    with ThreadPoolExecutor(max_workers=len(survivors)) as pool:
        jobs = [pool.submit(decide, rank) for rank in survivors]
        for job in jobs:
            if conflicting:
                with pytest.raises(RuntimeError, match="inconsistent schema"):
                    job.result(timeout=20)
            else:
                assert job.result(timeout=20).target_layout == target
    assert searches == ([] if conflicting else [0])


def test_rounds_cover_directed_edges_and_have_no_shared_endpoints():
    edges = [(0, 2), (0, 1), (2, 3), (2, 0), (2, 0), (5, 5)]
    rounds = _peer_connection_rounds([SimpleNamespace(source_rank=a, target_rank=b) for a, b in edges])
    assert sorted(pair for group in rounds for pair in group) == [(0, 1), (0, 2), (2, 0), (2, 3)]
    assert rounds[0] == [(0, 1), (2, 3)]
    for group in rounds:
        assert len({r for pair in group for r in pair}) == 2 * len(group)


def test_probe_only_removes_unused_boundary_variant():
    target = NonuniformParallelLayout.from_dict(layout(MODELS["8b"], 32))
    all_groups = set(specs(target, False, False))
    replicated = set(specs(target, True, False))
    sharded = set(specs(target, True, True))
    assert replicated | sharded == all_groups
    assert all(ns.endswith("boundary") and len(rs) == 8 for ns, rs in all_groups-replicated)
    assert all(ns.endswith("boundary") and len(rs) == 2 for ns, rs in all_groups-sharded)
    assert replicated < all_groups and sharded < all_groups


def test_diag_records_new_and_reused_group_identity(monkeypatch):
    from megatron.core import nonuniform_parallel as nu

    from experiments.e2e_eval.recovery_diagnostics import RecoveryDiagnostics

    rows = []
    recorder = SimpleNamespace(rank=0, emit=lambda event, **fields: rows.append((event, fields)))
    world = SimpleNamespace(group_name="0")
    old = SimpleNamespace(group_name="7")
    monkeypatch.setattr(nu.dist, "group", SimpleNamespace(WORLD=world))
    monkeypatch.setattr(nu.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(nu, "nonuniform_parallel_distributed_ranks", lambda members: tuple(range(len(members))))
    monkeypatch.setattr(nu, "register_retained_recovery_group", lambda *a: None)
    monkeypatch.setattr(nu, "_create_ordered_groups", lambda ranks, **kwargs: {r: old for r in ranks})
    space = {key: lambda *a, **kw: None for key in ("_restore_nonuniform_parallel_data_path_after_recovery_step",
            "prepare_recovery_transfer", "reinitialize_nonuniform_distributed_world")}
    diag = RecoveryDiagnostics(recorder)
    diag.iteration = 3
    # The diagnostic hook wraps these globals for a worker process lifetime.
    from megatron.core import nonuniform_parallel_recovery_landing as landing
    from megatron.core import nonuniform_parallel_recovery_transfer as transfer

    for mod, key in ((landing, "connect_recovery_peers"), (transfer, "_planned_recovery_report"),
                     (transfer, "_validate_target_coverage")):
        monkeypatch.setattr(mod, key, getattr(mod, key))
    diag.install(space)
    space["reinitialize_nonuniform_distributed_world"]((0, 2))
    nu.register_retained_recovery_group(old, ("backend", "store"), (0, 1))
    for _ in range(2):
        nu._create_ordered_groups(((0, 2),), namespace="tp")
    ids = [row for event, row in rows if event == "recovery_group_identity"]
    assert [(r["pg_name"], r["origin"]) for r in ids] == [("0", "new"), ("7", "reused")]
    assert ids[1]["logical_members"] == [0, 2] and ids[1]["backend_members"] == [0, 1]
