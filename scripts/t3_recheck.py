"""Compare two formal T3 exports, keeping the planner pinned to 092c56d."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

OLD = "75c136c733e0a659442d044837e0457e4e921e1e"
NEW = "092c56d21c08db338b9607d680b96c4caff980a3"
MATRIX = {(seq, mtti, cap) for seq in ("A-11", "A-22", "A-33", "B-11")
          for mtti in (300, 600, 1200, 1800, 3600) for cap in (30.6, 36)}


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _index(root: Path, commit: str) -> dict:
    if _read(root / "source.json")["source"] != dict(commit=commit, dirty=False):
        raise ValueError(f"{root}: expected clean {commit}")
    report = root / "t3-14b/report"
    summary = _read(report / "summary.json")
    paths = {(p["sequence_id"], p["mtti_s"], p["budget_gib"]): report / p["file"] for p in summary["paths"]}
    if (summary["model"] != "14b" or summary["event_count"] != 1140 or len(summary["paths"]) != 40
            or paths.keys() != MATRIX or not summary["node0_verified"]):
        raise ValueError(f"{root}: incomplete formal matrix or missing node 0 verification")
    return paths


def _delta(old, new):
    return new - old if old is not None and new is not None else None


def _compare_path(old: dict, new: dict, key: tuple) -> tuple[list, dict]:
    seq, mtti, cap = key
    ident = dict(sequence_id=seq, mtti_s=mtti, budget_gib=cap)
    fields = ("initial_layout", "calibration_digest", "sequence_sha256", "model_fingerprint", "param_schema_digest")
    if (any(not old[f] or old[f] != new[f] for f in fields)
            or any(p[k] != v for p in (old, new) for k, v in dict(ident, model="14b", pp=4, gbs=128).items())):
        raise ValueError(f"{key}: different workloads, sequence, or calibration")
    rows = []
    retired = [0, 0]
    same_input = True
    for i, (a, b) in enumerate(zip(old["events"], new["events"], strict=True), 1):
        if (a["fault_index"] != i or b["fault_index"] != i or a["failed_ranks"] != b["failed_ranks"]
                or a["offset"] != b["offset"]):
            raise ValueError(f"{key} event {i}: different fault")
        gap = b["optimality_gap"]
        if b["status"] == "selected":
            q, u = b["Q_star"], b["U"]
            if (not math.isclose(gap, max(0., (u - q) / q), abs_tol=1e-12)
                    or b["proven_optimal"] != (not b["truncated"] and gap == 0)):
                raise ValueError(f"{key} event {i}: inconsistent certificate")
        changed = (a["status"], a.get("layout")) != (b["status"], b.get("layout"))
        row = dict(ident, fault_index=i, failed_ranks=a["failed_ranks"], same_source=same_input,
                   decision_changed=changed)
        for idx, (name, e) in enumerate((("old", a), ("new", b))):
            drop = e.get("strategy") == "drop_replica"
            retired[idx] += int(drop)
            row.update({name + "_status": e["status"], name + "_strategy": e.get("strategy"),
                        name + "_active": len(e["active_ranks"]) if e["feasible"] else None,
                        name + "_retired_here": drop if e["feasible"] else None,
                        name + "_retirements": retired[idx], name + "_gap": e.get("optimality_gap")})
        row.update(delta_active=_delta(row["old_active"], row["new_active"]),
                   delta_retirements=retired[1] - retired[0], delta_gap=_delta(row["old_gap"], gap),
                   new_proven=b["proven_optimal"], new_stop=b.get("stop_reason"))
        rows.append(row)
        same_input = not changed and bool(a["feasible"])
    if len(rows) != (18 if seq == "B-11" else 32) or sum(len(r["failed_ranks"]) for r in rows) != 32:
        raise ValueError(f"{key}: incomplete events")
    forks = [r["fault_index"] for r in rows if r["decision_changed"]]
    last = rows[-1]
    totals = {k: last[k] for k in ("old_active", "new_active", "delta_active", "old_retirements",
                                   "new_retirements", "delta_retirements", "old_status", "new_status")}
    return rows, dict(ident, **totals, first_fork=next(iter(forks), None), changed_events=len(forks),
                      old_max_gap=None, new_max_gap=max((r["new_gap"] for r in rows if r["new_gap"] is not None),
                                                      default=None),
                      unproven=[r["fault_index"] for r in rows if r["new_proven"] is False])


def compare(old: Path, new: Path) -> None:
    """Align all physical events, including idle hits and unexecuted suffixes."""
    before, after = _index(old, OLD), _index(new, NEW)
    events, paths = [], []
    for key in sorted(MATRIX):
        rows, total = _compare_path(_read(before[key]), _read(after[key]), key)
        events.extend(rows)
        paths.append(total)
    dest = new / "t3-diff"
    dest.mkdir(exist_ok=False)
    for name, rows in (("events", events), ("paths", paths)):
        with (dest / f"{name}.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = dict(old=OLD, new=NEW, old_gap="unavailable", path_count=len(paths), event_count=len(events),
                   changed_paths=sum(bool(p["changed_events"]) for p in paths),
                   changed_events=sum(r["decision_changed"] for r in events),
                   new_gate_ok=_read(new / "t3-14b/report/summary.json")["gate_ok"])
    (dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary, flush=True)


def main(old: Path, new: Path) -> None:
    """Run the pinned controller from its clean worktree and compare even after a gate failure."""
    sys.path.insert(0, str(Path.cwd()))
    from scripts import batch4_cluster as cluster

    if cluster.source_identity() != dict(commit=NEW, dirty=False):
        raise ValueError("expected a clean 092c56d worktree")
    cluster.new_output(new, False)

    class T3Collection(cluster.Collection):
        def step(self, count, log, *command, env=None, timeout=3600):
            if (count != 1 or command[:2] != ("-m", "experiments.e2e_eval.chain_planner")
                    or not env or any(env.get(k) != "" for k in
                                      ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"))):
                raise ValueError("expected the CPU-only planner")
            # Only extend the external Slurm deadline. The planner's search cap stays unchanged.
            super().step(count, log, *command, env=env, timeout=10800)

    argv = [sys.argv[0], str(new), "--only", "t3-14b", "--calibration-root", str(old / "cal14/library"),
            "--node0-verified", str(old / "node0-check/verified.json"), "--checked-run"]
    with patch.object(cluster, "Collection", T3Collection), patch.object(sys, "argv", argv):
        try:
            cluster.main()
        finally:
            if (new / "t3-14b/report/summary.json").is_file():
                compare(old, new)
                cluster.archive(new, "t3-diff")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
