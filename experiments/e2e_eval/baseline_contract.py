"""Validate observed external faults and costs against one generated workload."""

from __future__ import annotations

import math

from config import SCHEMA_VERSION, digest
from evidence import (active_after, boolean, fields, net_pause, rank_list,
                      seconds, string, uint, workload_evidence)
from simulate import measured_intervals

STATUSES = {"ok", "oom", "aborted", "failed", "incomplete", "blocked", "unsupported", "estimated_infeasible"}


def validate_import(m: dict, spec: dict, reference_evidence: dict | None = None) -> None:
    fields(
        m,
        dict(
            method=string,
            status=string,
            contract=lambda x: isinstance(x, dict),
            parallel_identity=lambda x: isinstance(x, dict) and bool(x),
            repeat_id=uint,
        ),
    )
    if m.get("schema_version") != SCHEMA_VERSION or m.get("status") not in STATUSES:
        raise ValueError("invalid measurement schema/status")
    if m["method"] not in ("resihp", "chameleon"):
        raise ValueError("external method must be resihp or chameleon")
    if "config_id" in m:
        fields(m, dict(config_id=string))
    expected, actual = spec["contract"], m.get("contract", {})
    differences = [k for k in (set(expected) | set(actual)) - {"recompute"} if expected.get(k) != actual.get(k)]
    if differences:
        raise ValueError("incompatible workload fields: " + ", ".join(sorted(differences)))
    for k in ("world_size", "model_name", "case_id", "repeat_id", "mode"):
        if m.get(k) != spec[k]:
            raise ValueError(f"external {k} differs from spec")
    measured_intervals(m)
    if m["status"] == "oom" and not all(
        isinstance(m.get("error_evidence"), dict) and m["error_evidence"].get(k) is not None
        for k in ("device", "stage", "log")
    ):
        raise ValueError("measured OOM requires device, stage and log evidence")

    usable = m["status"] in ("ok", "aborted")
    if usable and (
        not reference_evidence
        or workload_evidence(m.get("evidence_identity")) != workload_evidence(reference_evidence)
    ):
        raise ValueError("external model/data evidence must match an actual reference run")
    recs, stages, trace = m.get("recoveries"), m.get("stages"), spec["faults"]
    if not all(isinstance(ls, list) and all(isinstance(r, dict) for r in ls) for ls in (recs, stages)):
        raise ValueError("stages and recoveries must be lists of observed records")
    if len(recs) > len(trace) or (m["status"] == "ok" and len(recs) != len(trace)):
        raise ValueError("recovery count differs from trace")
    if not uint(m.get("checkpoint_interval")) or not m["checkpoint_interval"]:
        raise ValueError("invalid checkpoint interval")

    alive = set(range(m["world_size"]))
    active = alive.copy()
    aborted = False
    for i, r in enumerate(recs):
        f = trace[i]
        if (
            aborted
            or not uint(r.get("event_id"))
            or r["event_id"] != f["event_id"]
            or not uint(r.get("iteration"))
            or r["iteration"] != f["iteration"]
            or not rank_list(r.get("failed_ranks"))
            or set(r["failed_ranks"]) != set(f["kill_ranks"])
        ):
            raise ValueError(f"observed physical fault differs from scheduled event {i}")
        killed = set(f["kill_ranks"])
        aborted, noop = r.get("aborted", False), r.get("no_active_target", False)
        if (
            not boolean(aborted)
            or not boolean(noop)
            or noop != active.isdisjoint(killed)
            or (noop and (aborted or not rank_list(r.get("active_ranks")) or set(r["active_ranks"]) != active))
        ):
            raise ValueError(f"invalid fault outcome at event {i}")
        alive -= killed
        if usable or i + 1 < len(recs) or "active_ranks" in r:
            active = active_after(alive, (), r.get("active_ranks"), aborted=aborted)
        if usable and not aborted:
            if (
                not all(seconds(r.get(k)) for k in ("wall_s", "rollback_s"))
                or not uint(r.get("recovery_credit_steps"))
                or r["recovery_credit_steps"] > 1
                or (noop and any(r[k] for k in ("wall_s", "rollback_s", "recovery_credit_steps")))
            ):
                raise ValueError(f"invalid recovery timing at event {i}")
    if (m["status"] == "aborted") != aborted:
        raise ValueError("inconsistent abort status")
    needed = len(recs) + int(not aborted)
    if len(stages) > needed or (usable and len(stages) != needed):
        raise ValueError("stage count differs from observed trace")
    for s in stages:
        t = s.get("t_s")
        if (usable or t is not None) and (not seconds(t) or not t):
            raise ValueError("invalid measured step time")
        if (usable and m["method"] == "resihp" or s.get("save_s") is not None) and not seconds(s.get("save_s")):
            raise ValueError("invalid checkpoint save cost")
        rate = s.get("effective_tokens_per_sample")
        if rate is not None and (not seconds(rate) or rate > actual["seq_length"]):
            raise ValueError("invalid loss-mask count")
    if usable:
        for i, r in enumerate(recs[: needed - 1]):
            derived = net_pause(r["wall_s"], r["recovery_credit_steps"], stages[i + 1]["t_s"])
            if "net_s" in r and (not seconds(r["net_s"]) or not math.isclose(r["net_s"], derived, abs_tol=1e-9)):
                raise ValueError(f"net_s contradicts measured recovery at event {i}")
            r["net_s"] = derived
    m.setdefault("config_id", digest([actual, m["parallel_identity"], m["method"], m.get("applicable_intervals_s")]))
