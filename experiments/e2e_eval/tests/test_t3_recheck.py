"""CPU-only tests for the paired 75c136c and 092c56d export."""
import csv
import json
import sys
from types import SimpleNamespace

import pytest

from scripts import batch4_cluster as cluster
from scripts import t3_recheck as t3


def _matrix(root, commit):
    report = root / "t3-14b/report"
    report.mkdir(parents=True)
    (root / "source.json").write_text(json.dumps(dict(source=dict(commit=commit, dirty=False))))
    paths = []
    for seq, mtti, cap in sorted(t3.MATRIX):
        meta = dict(sequence_id=seq, mtti_s=mtti, budget_gib=cap, file=f"{seq}-{mtti}-{cap}.json")
        paths.append(meta)
        events = []
        for i in range(1, 19 if seq == "B-11" else 33):
            victims = list(range(8)) if seq == "B-11" and i <= 2 else [i]
            active = 224 if commit == t3.OLD else 248
            event = dict(fault_index=i, failed_ranks=victims, offset=.2, status="selected", feasible=True,
                         active_ranks=list(range(active)), layout=dict(active=active),
                         strategy="drop_replica" if commit == t3.OLD and i == 1 else "cost_repartition")
            if commit == t3.NEW:
                event.update(proven_optimal=False, truncated=True, Q_star=10, U=11, optimality_gap=.1)
            events.append(event)
        path = dict(meta, model="14b", pp=4, gbs=128, events=events, initial_layout="initial",
                    calibration_digest="base", sequence_sha256=seq, model_fingerprint="model", param_schema_digest="p")
        (report / meta["file"]).write_text(json.dumps(path))
    (report / "summary.json").write_text(json.dumps(dict(
        paths=paths, model="14b", node0_verified=True, event_count=1140, gate_ok=False)))


def test_comparison_keeps_failed_gate_and_unknown_old_gap(tmp_path, monkeypatch):
    old, new = tmp_path / "old", tmp_path / "new"
    _matrix(old, t3.OLD)
    monkeypatch.setattr(cluster, "source_identity", lambda: dict(commit=t3.NEW, dirty=False))
    monkeypatch.setattr(cluster, "new_output", lambda path, dry, *, only=(): path)

    def controller():
        assert "--checked-run" in sys.argv and sys.argv[sys.argv.index("--only") + 1] == "t3-14b"
        suite = cluster.Collection(SimpleNamespace(dry_run=True, only=("t3-14b",), output=tmp_path / "preview",
                                                  calibration_root=old / "cal14/library",
                                                  node0_verified=old / "node0-check/verified.json"))
        cluster.run_matrix(suite, ("t3-14b",))
        argv = suite.plan[0]["argv"]
        assert {"--gres=none", "--time=180", "experiments.e2e_eval.chain_planner",
                str(suite.library), str(suite.node0)} <= set(argv)
        _matrix(new, t3.NEW)
        raise SystemExit("T3 blocked")

    monkeypatch.setattr(cluster, "main", controller)
    with pytest.raises(SystemExit, match="T3 blocked"):
        t3.main(old, new)
    dest = new / "t3-diff"
    assert (new / "t3-diff.tar.gz.sha256").exists()
    assert json.loads((dest / "summary.json").read_text())["new_gate_ok"] is False
    with (dest / "events.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1140
    assert rows[0]["delta_active"] == "24" and rows[1]["delta_retirements"] == "-1"
    assert rows[0]["old_gap"] == rows[0]["delta_gap"] == "" and rows[0]["new_gap"] == "0.1"
    assert rows[0]["same_source"] == "True" and rows[1]["same_source"] == "False"
    with (dest / "paths.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 40


def test_reject_mixed_inputs_and_preserve_stopped_suffix(tmp_path):
    _matrix(tmp_path, t3.NEW)
    key = ("A-11", 600, 30.6)
    new = t3._read(t3._index(tmp_path, t3.NEW)[key])
    with pytest.raises(ValueError, match="calibration"):
        t3._compare_path(dict(new, calibration_digest="other"), new, key)
    old = dict(new, events=[dict(e) for e in new["events"]])
    new["events"][-1].update(status="not_run", feasible=None, optimality_gap=None, proven_optimal=None)
    rows, total = t3._compare_path(old, new, key)
    assert rows[-1]["new_active"] is None and rows[-1]["delta_active"] is None
    assert total["new_active"] is None
    new["events"][0]["optimality_gap"] = .2
    with pytest.raises(ValueError, match="certificate"):
        t3._compare_path(old, new, key)
