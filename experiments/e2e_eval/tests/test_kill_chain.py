"""CPU checks for experiment isolation and the predeclared whole-chain retry rule."""
import json
from types import SimpleNamespace as NS

import pytest

from experiments.e2e_eval.config import read_json, write_json
from scripts import kill_chain as kc
from scripts import t3_fast


def test_smoke_keeps_verified_t3_target_and_agent(tmp_path, monkeypatch):
    monkeypatch.setattr(t3_fast, "checked_probe", lambda _: True)
    out = tmp_path / "paths"
    t3_fast.run(out, None, None, True)
    source = t3_fast.load_path(out, "smoke", 600, None)
    table = kc._prefix(source, 1)
    spec = kc.chain.manifest(tmp_path / "attempt-1", table, None)
    preview = kc.chain.batch.launcher.run_spec(spec, "1234", "n0,n1", dry_run=True)
    env = preview["environment"]
    plan = json.loads(env["SOFT_KILL_PLAN"])
    assert plan["events"][0]["target"] == source["events"][0]["active_victims"][0]
    assert len(plan["events"]) == 1 and len(source["events"]) == 2
    assert plan["events"][0]["domain"] == "tp"
    assert any(s.endswith("kill_supervisor.py") for s in preview["torchrun_argv"])
    assert env["TORCH_NCCL_ASYNC_ERROR_HANDLING"] == "0"
    assert env["LAUNCH_BACKEND"] == "torchrun" and "NCCL_MAX_NCHANNELS" not in env


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.setattr(kc, "source_identity", lambda: {"commit": "fixed", "dirty": False})
    monkeypatch.setattr(kc.chain, "sha", lambda _: "cache")
    monkeypatch.setattr(kc.shutil, "disk_usage", lambda path: NS(free=31*10**9))
    stages = [dict(ranks=[n, n+1]) for n in (0, 2)]
    old = dict(replicas=[dict(stages=stages), dict(stages=[dict(ranks=[4, 5])])])
    active = set(range(6))
    events = []
    for i, rank in enumerate([1, 2, 4], 1):
        active.remove(rank)
        events.append(dict(fault_index=i, failed_ranks=[rank], active_victims=[rank],
                           active_ranks=sorted(active), layout=old))
    table = dict(events=events, world_size=64, initial_layout=old, sequence_id="A-11-w64",
                 fault_stream_version=2, kill_windows=True)
    suite = NS(root=tmp_path, minutes=60, select=lambda root, n: root.mkdir())
    return table, suite


def test_second_event_miss_then_new_attempt(study, monkeypatch):
    table, suite = study
    seen = []

    def fake(suite, source, library, row):
        seen.append(kc._kill_plan(suite.root, source)["events"])
        row["events"] = [dict(e, status=s) for e, s in zip(
            seen[-1], ("hit", "miss", "not_run") if len(seen) == 1 else ("hit",)*3)]
        row["status"] = "miss" if len(seen) == 1 else "passed"

    monkeypatch.setattr(kc, "_attempt", fake)
    kc._series(suite, table, None, "fixed")
    result = read_json(suite.root / "attempts.json")
    assert result["status"] == "passed" and seen[0] == seen[1]
    assert [e.get("min_nbytes") for e in seen[0]] == [None, None, 20 * 1024**2]
    assert result["complete_chain_passes"] == 1
    assert [a["directory"] for a in result["attempts"]] == ["attempt-1", "attempt-2"]
    assert result["by_domain"]["tp"]["hits"] == 2
    assert result["by_domain"]["dp"]["executed"] == 1


@pytest.mark.parametrize("verdict,count", [("uncertain", 3), ("miss", 3), ("failed", 1), ("drift", 1)])
def test_attempt_cap_and_failure_priority(study, monkeypatch, verdict, count):
    table, suite = study

    def fake(suite, source, library, row):
        if verdict == "drift":
            source["events"][0]["failed_ranks"] = [5]
            row["status"] = "miss"
        elif verdict == "failed":
            raise TimeoutError("cleanup")
        else:
            row["status"] = verdict

    monkeypatch.setattr(kc, "_attempt", fake)
    with pytest.raises((RuntimeError, ValueError, TimeoutError)):
        kc._series(suite, table, None, "fixed")
    result = read_json(suite.root / "attempts.json")
    assert result["attempt_count"] == count
    assert result["status"] == ("insufficient_evidence" if count == 3 else "failed")


@pytest.mark.parametrize("problem", ["target", "cleanup", "unrelated_error", "unexpected_death", "none"])
def test_retry_requires_matching_intact_receipts(tmp_path, problem):
    folder = tmp_path / "measurements/kill"
    event = dict(index=1, step=21, domain="tp", target=1, survivors=[0])
    plan = dict(run_id="job", world_size=2, events=[event])
    write_json(folder / "decision.json", dict(status="miss", index=1, reason="too late",
                                               all_exits_verified=problem != "cleanup"))
    write_json(folder / "event-1.json", dict(event, target=0 if problem == "target" else 1, status="miss"))
    for r in range(2):
        write_json(folder / f"supervisor-{r}.json", dict(run_id="job", rank=r,
                   returncode=-9 if problem == "unexpected_death" else 0))
        path = tmp_path / f"attempts/0/events/rank-{r}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(event="error" if problem == "unrelated_error" else "runtime")))
    attempt = dict(events=[event])
    if problem != "none":
        with pytest.raises(RuntimeError):
            kc._result(tmp_path, {}, plan, attempt)
    else:
        kc._result(tmp_path, {}, plan, attempt)
        assert attempt["status"] == "miss"


@pytest.mark.parametrize("reuse", [True, False])
def test_prepare_preserves_pinned_t0_contract(tmp_path, monkeypatch, reuse):
    args = NS(commit="abcdefg", margin_minutes=30, exclude_nodes=None)
    calls = []
    old = tmp_path / "soft_chain_w64_5358fc6_t0/t0-14b/dp_sync.json"
    if reuse:
        write_json(old, {})
    monkeypatch.setattr(kc, "_verified_smoke", lambda *_: calls.append("smoke"))
    monkeypatch.setattr(kc, "LIBRARY", tmp_path)
    monkeypatch.setattr(kc.chain, "RUNS", tmp_path)
    monkeypatch.setattr(kc.chain, "checked_dp", lambda p: calls.append(p))
    monkeypatch.setattr(kc, "run_controller", lambda cmd: calls.append(cmd[2]))
    monkeypatch.setattr(kc.subprocess, "run", lambda *a, **kw: None)
    kc._prepare(args, ["11", "12"], args.commit)
    expected = [old] if reuse else ["scripts/batch4_cluster.py",
                                     tmp_path / "soft_chain_w64_abcdefg_t0/t0-14b/dp_sync.json"]
    assert calls == ["smoke", *expected, "scripts/chain_run.py"]
