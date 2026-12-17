"""Ablation checks for the isolated chain observer and measurement verifier."""
import io
import json
from dataclasses import asdict

import pytest

from experiments.e2e_eval import chain_planner as cp
from experiments.e2e_eval.chain_ablation import ABLATIONS
from experiments.e2e_eval.chain_report import aggregate, synthetic
from experiments.e2e_eval.config import read_json
from experiments.e2e_eval.faults.gen_sequences import V2, read_sequence
from experiments.e2e_eval.planner_cpu.recovery_decision import online
from experiments.e2e_eval.tests.test_chain_planner import _library


@pytest.mark.parametrize("ablation", ABLATIONS)
def test_observer_recomputes_same_policy(tmp_path, monkeypatch, ablation):
    monkeypatch.setenv("NU_DISABLE_SPLIT_GROUP", "1")
    library = cp.load_library(_library(tmp_path, monkeypatch))
    trace = read_sequence(V2 / "A-11-w64.json")
    if ablation == "drop_group_planner":
        trace["events"] = trace["events"][:1]
    dp = cp.dp2_prior({"sync_probe": {"control_exposed_s": .2}})
    table = cp.replay("14b", 8, trace, 2400, cp.BUDGET, library, global_uniform=True, dp_sync=dp, ablation=ablation)
    args = cp.model_args("14b", 2400)
    args.global_batch_size = table["gbs"]
    schema = [[asdict(k), asdict(v)] for k, v in cp.parameter_schema(args).items()]
    job = dict(table=table, args=vars(args), hbm=cp.BUDGET * cp.GIB, library=library, schema=schema, out=str(tmp_path))
    requests = "".join(f"{e['fault_index']}\n" for e in table["events"])
    monkeypatch.setattr(online.sys, "stdin", io.StringIO(json.dumps(job) + "\n" + requests + "0\n"))
    monkeypatch.setattr(online, "MULTI_FAULT_BUDGET_MS", 60_000)
    searches = []
    decide = online.decide

    def record(**kwargs):
        searches.append((kwargs["failed_ranks"], kwargs["legal_tps"], kwargs["config"].global_uniform))
        return decide(**kwargs)

    monkeypatch.setattr(online, "decide", record)
    online.main()
    for event in table["events"]:
        report = read_json(tmp_path / f"{event['fault_index']}.json")
        assert report["ablation"] == ablation and report["active_victims"] == event["active_victims"]
        assert report["online_match"] and report["schema_match"] and report["status"] == "selected"
    if ablation == "drop_group_planner":
        assert searches == [({8, 9, 10, 11}, (4,), True)]
        assert report["budget_ms"] == 60_000
    else:
        assert not searches and report["proof_scope"] == "no_search" and report["evaluated"] == 0


def test_summary_rejects_inconsistent_group_retirement(tmp_path):
    run = tmp_path / "chain"
    synthetic(run)
    table = read_json(run / "measurements/decision_table.json")
    table["ablation"] = "drop_group_heuristic"
    report = aggregate(run, table)
    assert report["ablation"] == table["ablation"] and report["status"] == "failed"
    assert "retired TP group" in report["failure_reason"]
