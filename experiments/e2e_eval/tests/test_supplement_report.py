"""Exercise the file boundary between paired launches and the blind summary."""
import csv

import pytest

from scripts import supplement_report as rep


def arms(tmp_path, key, *, slow=False):
    cfg = rep.contract(rep.CASES[key])
    gb, world = cfg["gbs"], cfg["world"]
    data = dict(q0=20, q_post=20, prefix_s=2, r_wall_s=40, g_rec=gb, aftershock_s=[gb/20]*2)
    sample = dict(data, save_s=5, load_s=15, hbm_complete=True, contaminated_nodes=[],
                  steps=[dict(iteration=i, batch_sha256=str(i)) for i in range(21, 27)])
    native = dict(initial_layout=cfg["source"], cache_sha256=cfg["cache_sha256"], fault_step=21,
                  victims=cfg["failed"], offset=cfg["offset"])
    plan = dict(case=key, world=world, gbs=gb, mtti=cfg["interval_s"], model=cfg["model"],
                safe_headroom=True, dp=2, Q0=20, source=cfg["source"],
                default=dict(Q=20, R=18, R_components=dict(transfer_s=3), dp=2, layout={}, idle=[]))
    soft, ckpt = (tmp_path / (key + "-" + arm) for arm in ("soft", "ckpt"))
    for arm, root in (("soft", soft), ("ckpt", ckpt)):
        meta = dict(arm=arm, contract=cfg, dry_run=False, digest=rep.digest(cfg), nodes=["n1"],
                    source=dict(commit="fresh", dirty=False))
        rep.write_json(root / "pairing.json", meta)
        rep.write_json(root / "completed.json", dict(status="ok", contract=meta["digest"]))
    rep.write_json(soft / "chain/soft.json", dict(data, case=key, transfer_s=3, gbs=gb,
                                                 q_post=5 if slow else data["q_post"]))
    rep.write_json(soft / "decision.json", plan)
    rep.write_json(soft / "chain/run/chain_summary.json", dict(
        status="ok", errors=[], initial_layout=cfg["source"], cache_sha256=cfg["cache_sha256"],
        steps=[dict(iteration=i, batch_sha256=str(i)) for i in range(1, 27)],
        faults=[dict(iteration=21, failed_ranks=cfg["failed"], layout={}, offset=cfg["offset"],
                     contaminated=False)]))
    rep.write_json(ckpt / "ckpt/plan.json", native)
    rep.write_json(ckpt / "ckpt/ckpt_pair.json", dict(
        status="ok", plan_sha256=rep.digest(native), gbs=gb, hot=sample, half=sample,
        prefix=dict(sample, steps=[dict(iteration=i, batch_sha256=str(i)) for i in range(1, 21)]),
        checkpoint_bytes=123))
    return soft, ckpt


def test_reject_contamination_and_sample_mismatch(tmp_path):
    roots = arms(tmp_path, "tp-8b")
    measure, plan = rep.pair(roots)
    assert measure["gbs"] == plan["gbs"] == 256
    file = roots[1] / "ckpt/ckpt_pair.json"
    data = rep.read_json(file)
    data["hot"]["contaminated_nodes"] = ["bad"]
    rep.write_json(file, data)
    with pytest.raises(ValueError, match="contaminated"):
        rep.pair(roots)
    data["hot"]["contaminated_nodes"] = []
    data["half"]["steps"][0]["batch_sha256"] = "wrong"
    rep.write_json(file, data)
    with pytest.raises(ValueError, match="different samples"):
        rep.pair(roots)


@pytest.mark.parametrize("slow", [False, True])
def test_freeze_reveal_and_fail_closed(tmp_path, monkeypatch, slow):
    anchors = []
    for key in ("tp-8b", "tp-14b", "pp-32b", "dp-14b"):
        anchors.extend(arms(tmp_path, key))
    holdout = arms(tmp_path, "pp-8b", slow=slow)
    with pytest.raises(ValueError, match="outside calibration"):
        rep.collect(anchors + list(holdout))
    for key in ("pp-8b", "tp-32b", "pp-14b", "dp-8b", "alt-32b-128-p16"):
        cfg = rep.contract(rep.CASES[key])
        plan = dict(case=key, model=cfg["model"], world=cfg["world"], dp=2, Q0=20,
                    safe_headroom=True, mtti=cfg["interval_s"], gbs=cfg["gbs"],
                    default=dict(dp=2, Q=20, R=18, R_components=dict(transfer_s=3), idle=[]))
        rep.write_json(tmp_path / "previews" / (key + ".json"), plan)
    lock, out = tmp_path / "lock", tmp_path / "output"
    monkeypatch.setattr(rep.sys, "argv", ["run", "freeze", *map(str, anchors),
                                         "--previews", str(tmp_path / "previews"), "--output", str(lock)])
    rep.main()
    assert "pp-8b" not in rep.read_json(lock / "details.json")
    monkeypatch.setattr(rep.sys, "argv", ["run", "reveal", *map(str, holdout),
                                         "--frozen", str(lock), "--output", str(out)])
    rep.main()
    assert rep.read_json(out / "validation.json")["passed"] == (not slow)
    with (out / "throughput.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 18
    assert len([r for r in rows if r["soft_over_ckpt"]]) == (10 if slow else 16)
    assert all(not r["soft_over_ckpt"] for r in rows if r["case"] == "alt-32b-128-p16")
    (lock / "frozen.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        rep.main()
