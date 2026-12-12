"""Validate observed external faults and costs against one generated workload."""

from __future__ import annotations

import math
import statistics

from config import ATOMIC, atomic_window, digest
from evidence import (active_after, boolean, fields, formal_window, net_pause,
                      rank_list, seconds, string, uint,
                      validate_continuous_policies, workload_evidence)
from simulate import measured_intervals

STATUSES = {"ok", "oom", "aborted", "failed", "incomplete", "blocked", "unsupported", "estimated_infeasible"}


def validate_progress(m, spec):
    """Verify terminal progress and reproduce each reported mean from executed commits."""
    recs = m["recoveries"]
    bounds = [0, *(r["iteration"] for r in recs)]
    if m["status"] == "ok":
        bounds.append(spec["train_iters"])
    end = bounds[-1]
    steps = m.get("steps")
    if spec["mode"] == ATOMIC and isinstance(steps, list):
        unique = []
        for step in steps:
            if not isinstance(step, dict):
                raise ValueError("invalid committed step")
            if step.get("replay"):
                n = step.get("iteration")
                if (not uint(n) or not 0 < n <= len(unique) or not step.get("batch_verified")
                        or not step.get("gbs_consistent") or not uint(step.get("attempt"))
                        or step["attempt"] <= unique[n-1].get("attempt", 0)):
                    raise ValueError("unverified replay of a previously committed step")
            else:
                unique.append(step)
        steps = unique
    if (not uint(m.get("progress_highwater")) or m["progress_highwater"] != end
            or not isinstance(steps, list) or len(steps) != end):
        raise ValueError("committed progress must reach the verified terminal iteration")
    for i, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        ordinary = []
        for n, step in enumerate(steps[lo:hi], lo + 1):
            fields(step, {"iteration": uint, "commit_interval_s": lambda t: seconds(t) and t > 0})
            if step["iteration"] != n or "compute_s" not in step:
                raise ValueError(f"missing or out-of-order step evidence at iteration {n}")
            if spec["mode"] == ATOMIC:
                loss = step.get("loss")
                if (not step.get("batch_verified") or not step.get("gbs_consistent")
                        or loss is None and not step.get("loss_missing_reason")
                        or loss is not None and (type(loss) not in (int,float) or not math.isfinite(loss))):
                    raise ValueError("invalid step loss or batch evidence")
            crossed = i > 0 and n == lo + 1 and (m["method"] == "resihp" or not recs[i-1].get("no_active_target"))
            if spec["mode"] == ATOMIC and i > 0:
                crossed = n == lo + 1 and recs[i-1].get("recovery_credit_steps") == 1
            t = step["compute_s"]
            if crossed:
                if t is not None:
                    raise ValueError(f"transition counted as an ordinary step at iteration {n}")
            elif not seconds(t) or not 0 < t <= step["commit_interval_s"]:
                raise ValueError(f"invalid ordinary step time at iteration {n}")
            else:
                ordinary.append(step)
        if i and ordinary and recs[i - 1].get("recovery_credit_steps") == 1:
            first = ordinary[0]["commit_interval_s"]
            if recs[i - 1].get("first_ordinary_step_s", first) != first:
                raise ValueError("first ordinary step duration contradicts commit evidence")
            recs[i - 1]["first_ordinary_step_s"] = first
        if m["mode"] == ATOMIC:
            wanted = atomic_window(spec["case_id"], i)
            window = [s for s in ordinary if s["iteration"] in wanted]
            if [s["iteration"] for s in window] != wanted:
                raise ValueError("missing required atomic window")
            if not wanted:
                stage = m["stages"][i]
                if stage.get("t_s") is not None or stage.get("window_iterations") != [] or stage.get("valid_steps") != len(ordinary):
                    raise ValueError("prefault warmup cannot supply a steady estimate")
                continue
        elif m["mode"] == "formal":
            window = formal_window(ordinary, spec["contract"]["steady_window"])
        else:
            window = ordinary[5:10] if len(ordinary) >= 10 else ordinary
        stage = m["stages"][i]
        ids = stage.get("window_iterations")
        if (not window or not uint(stage.get("valid_steps")) or stage["valid_steps"] != len(ordinary)
                or not rank_list(ids) or ids != [s["iteration"] for s in window]
                or not math.isclose(stage["t_s"], statistics.mean(s["compute_s"] for s in window), rel_tol=1e-9)):
            raise ValueError(f"steady window or mean contradicts observed steps in stage {i}")


def initial_layout_issue(m, spec):
    if "initial_layer_ranges" not in m:
        return "initial_layout_undeclared"
    if m["initial_layer_ranges"] != spec["initial_layer_ranges"]:
        return "initial_layout_mismatch"
    return None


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
    if m.get("schema_version") != spec.get("schema_version", 3) or m.get("status") not in STATUSES:
        raise ValueError("invalid measurement schema/status")
    if m["method"] == "ckpt_restart" and m.get("producer") != "resihp":
        raise ValueError("ckpt_restart requires producer=resihp")
    if m["method"] not in ("resihp", "chameleon", "ckpt_restart"):
        raise ValueError("unknown external method")
    if "config_id" in m:
        fields(m, dict(config_id=string))
    expected, actual = spec["contract"], m.get("contract", {})
    differences = expected.keys() ^ actual.keys() | {k for k in expected.keys() & actual.keys() if expected[k] != actual[k]}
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
    if spec["mode"] == ATOMIC:
        if (m.get("workload_id") != digest(expected)
                or m.get("fault_steps") != [f["inject_step"] for f in spec["faults"]]
                or m.get("kind") != ("validation" if spec["case_id"] == "continuous4" else "atomic")):
            raise ValueError("invalid atomic measurement identity")
        parallel = m["parallel_identity"]
        if not all(uint(parallel.get(k)) and parallel[k] for k in ("tp", "pp", "dp")) or (
                parallel["tp"] * parallel["pp"] * parallel["dp"] != spec["world_size"]):
            raise ValueError("invalid observed parallel topology")
        if m.get("checkpoint_interval") != 20:
            raise ValueError("atomic projection checkpoint interval must be 20")
        if not isinstance(m.get("lifecycle"), dict) or not isinstance(m.get("steps"), list):
            raise ValueError("missing v4 lifecycle or step evidence")
        if usable and (not seconds(m.get("lifecycle", {}).get("init_s")) or
                       m["status"] == "ok" and not seconds(m["lifecycle"].get("teardown_s"))):
            raise ValueError("missing lifecycle timing")
    if usable and (
        not reference_evidence
        or workload_evidence(m.get("evidence_identity")) != workload_evidence(reference_evidence)
    ):
        raise ValueError("external model/data evidence must match an actual reference run")
    recs, stages, trace = m.get("recoveries"), m.get("stages"), spec["faults"]
    if not all(isinstance(ls, list) and all(isinstance(r, dict) for r in ls) for ls in (recs, stages)):
        raise ValueError("stages and recoveries must be lists of observed records")
    if m["status"] == "blocked" and (recs or stages or m.get("steps") != [] or m.get("progress_highwater") != 0):
        raise ValueError("blocked launch cannot contain training observations")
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
        for name in ("detection_s", "decision_s", "comm_rebuild_s", "state_transfer_s", "restart_init_s",
                     "wall_s", "net_s", "rollback_s", "rollback_loss_s"):
            if r.get(name) is not None and not seconds(r[name]):
                raise ValueError(f"invalid timing {name} at event {i}")
        if r.get("rollback_loss_s") is not None and r["rollback_loss_s"] != r.get("rollback_s"):
            raise ValueError(f"inconsistent replay duration at event {i}")
        if "phases_disjoint" in r and not boolean(r["phases_disjoint"]):
            raise ValueError(f"invalid phase declaration at event {i}")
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
    if spec["mode"] == ATOMIC:
        validate_continuous_policies(m)
    elif (usable and m["case_id"] == "single_gpu" and m.get("continuous_policy", {}).get("rule") == "all_survivors"
          and active != alive):
        raise ValueError("single fault contradicts all-survivors rule")
    needed = len(recs) + int(not aborted)
    if len(stages) > needed or (usable and len(stages) != needed):
        raise ValueError("stage count differs from observed trace")
    alive = set(range(m["world_size"]))
    for i, s in enumerate(stages):
        if i:
            alive.difference_update(trace[i-1]["kill_ranks"])
        if usable:
            counts = dict(initial_gpus=m["world_size"], alive_gpus=len(alive),
                          active_gpus=len(recs[i-1]["active_ranks"]) if i else m["world_size"], gbs=actual["gbs"])
            if any(not uint(s.get(k)) or s[k] != n for k, n in counts.items()):
                raise ValueError(f"resource or batch count contradicts measured stage {i}")
            if s.get("gbs_consistent") is not True:
                raise ValueError(f"GBS evidence contradicts usable stage {i}")
            for key, denominator in (("gpu_retention_ratio", len(alive)), ("active_fraction_of_initial", m["world_size"])):
                ratio = counts["active_gpus"] / denominator
                if not seconds(s.get(key)) or not math.isclose(s[key], ratio):
                    raise ValueError(f"{key} contradicts measured stage {i}")
        t = s.get("t_s")
        required_time = usable and (spec["mode"] != ATOMIC or atomic_window(spec["case_id"], i))
        if (required_time or t is not None) and (not seconds(t) or not t):
            raise ValueError("invalid measured step time")
        if (usable and m["method"] == "resihp" and (spec["mode"] != ATOMIC or spec["case_id"] == "no_fault") or s.get("save_s") is not None) and not seconds(s.get("save_s")):
            raise ValueError("invalid checkpoint save cost")
        rate = s.get("effective_tokens_per_sample")
        if rate is not None and (not seconds(rate) or rate > actual["seq_length"]):
            raise ValueError("invalid loss-mask count")
    if usable:
        validate_progress(m, spec)
        for i, r in enumerate(recs[: needed - 1]):
            derived = net_pause(r["wall_s"], r["recovery_credit_steps"], stages[i + 1]["t_s"])
            if "net_s" in r and (not seconds(r["net_s"]) or not math.isclose(r["net_s"], derived, abs_tol=1e-9)):
                raise ValueError(f"net_s contradicts measured recovery at event {i}")
            r["net_s"] = derived
    m.setdefault("config_id", digest([actual, m["parallel_identity"], m["method"], m.get("applicable_intervals_s")]))
