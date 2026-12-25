"""Local tests for fresh-output, calibration and evidence guards."""
from types import SimpleNamespace

import pytest

from scripts import supplement_run as run


@pytest.mark.parametrize("case", run.CASES.values(), ids=lambda c: c.name)
def test_pair_contract(case):
    doc = run.contract(case)
    assert doc["failed"] == ([9] if case.name.startswith("tp-") else [8, 9])
    assert doc["failure_step"] == 21 and doc["offset"] == 0.20239074186485384
    assert [r["num_microbatches"] for r in doc["source"]["replicas"]] == [128] * case.dp
    assert doc["gbs"] == 128 * case.dp
    assert doc["lr_decay_iters"] == (164 if case.world == 128 else 92)
    assert doc["interval_s"] == (1200 if case.world == 128 else 2400)


def test_gate_saves_rejection_before_launch(monkeypatch, tmp_path):
    path = tmp_path / "decision.json"
    monkeypatch.setattr(run.sp.cp, "load_library", lambda *a: {})
    monkeypatch.setattr(run.sp, "preview", lambda *a: {"safe_headroom": False, "min_copies": 1})
    with pytest.raises(ValueError, match="blocked"):
        run.decision(run.CASES["tp-8b"], tmp_path, {}, path)
    assert not run.read_json(path)["safe_headroom"]


def test_archive_keeps_raw_evidence_without_weights(tmp_path):
    for name in ("ckpt/checkpoint/iter_0000020/metadata.json", "ckpt/checkpoint/model.pt",
                 "ckpt/half/train.log", "ckpt/half/events/rank-0.jsonl", "ckpt/checkpoint_manifest.json"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch()
    assert {run.Path(p).as_posix() for p in run.evidence(tmp_path)} == {
        "ckpt/half/events/rank-0.jsonl", "ckpt/checkpoint_manifest.json"}


def test_native_requires_extra_space_before_allocating(monkeypatch):
    monkeypatch.setattr(run, "smoke_check", lambda *a: None)
    monkeypatch.setattr(run, "source_identity", lambda: dict(dirty=False, commit="sha"))
    monkeypatch.setattr(run.shutil, "disk_usage", lambda p: SimpleNamespace(free=100 * 10**9))
    monkeypatch.setattr(run.sys, "argv", ["run", "ckpt", "pp-32b", "--output", "soft_supp_check",
                                          "--smoke", ".", "--inputs", ".", "--jobid", "1234"])
    with pytest.raises(ValueError, match="550 GB"):
        run.main()


def test_missing_recovery_credit_rejected():
    row = dict(g_rec=0, q0=12, q_post=10, r_wall_s=10, aftershock_s=[3, 4], load_s=4, prefix_s=1)
    with pytest.raises(ValueError, match="incomplete"):
        run.check_measurement(row, run.CASES["pp-8b"], "load_s")
