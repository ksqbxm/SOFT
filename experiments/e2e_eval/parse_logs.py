"""Normalize experiment evidence; missing observations never become zero costs."""

from __future__ import annotations

import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from config import (ATOMIC, CHAIN_NO_FAULT, PAPER_CKPT_INTERVAL, atomic_window,
                    digest, parallel_identity, parse_json, read_json,
                    surviving_ranks, validate_spec, write_json)
from evidence import (active_after, boolean, fields, formal_window, net_pause,
                      rank_list, seconds, string, uint, validate_event,
                      workload_evidence)

ITERATION = re.compile(r"iteration\s+(\d+)/\s*\d+.*?elapsed time per iteration \(ms\):\s*(\d+(?:\.\d+)?)")


LOSS = re.compile(r"\blm loss\s*:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)", re.I)


def lines(path: Path):
    with path.open(encoding="utf-8", errors="replace") as stream:
        yield from stream


def committed_batches(events, gbs, issues, expected_batches=None, layout=None):
    """One complete, unique batch per attempt/step. Replays must match the first commit."""
    by_step = defaultdict(list)
    for e in events:
        if e["event"] == "commit":
            by_step[e["attempt"], e["iteration"]].append(e)
    commits, original, anchors = [], {}, {}
    for (attempt, iteration), group in sorted(by_step.items()):
        e = group[0]
        prior_issues = len(issues)
        if len({r["rank"] for r in group}) != len(group) or any(
            r["consumed_samples"] != iteration * gbs
            or r["skipped"]
            or r["recovery"] != e["recovery"]
            or not 0 < r["duration_s"] <= r["commit_interval_s"]
            for r in group
        ):
            issues.append(f"invalid optimizer commit at attempt {attempt}, step {iteration}")
        if layout is not None:
            from shared_samples import committed_rows, verify_batch

            batch = []
            try:
                batch = committed_rows(group, layout)
                verify_batch(batch, iteration, gbs, expected_batches or [])
                # Keep the full-precision last-stage loss rather than the rounded training log.
                loss = next((r["loss"] for r in group if r.get("loss") is not None), None)
                if loss is not None:
                    e = dict(e, loss=loss)
            except ValueError as exc:
                issues.append(f"attempt {attempt}, step {iteration}: {exc}")
        else:
            if any([s[0] for s in r["samples"]] != sorted(s[0] for s in r["samples"]) for r in group):
                issues.append(f"out-of-order samples at attempt {attempt}, step {iteration}")
            batch = sorted(sample for r in group for sample in r["samples"])
            start = (iteration - 1) * gbs
            if [s[0] for s in batch] != list(range(start, start + gbs)):
                issues.append(f"consumed batch IDs differ at attempt {attempt}, step {iteration}")
            if expected_batches is not None and (
                    not 1 <= iteration <= len(expected_batches) or digest(batch) != expected_batches[iteration - 1]):
                issues.append(f"shared cache content differs at attempt {attempt}, step {iteration}")
        replay = iteration in original
        if replay and batch != original[iteration]:
            issues.append(f"replay batch content differs at attempt {attempt}, step {iteration}")
        verified = len(issues) == prior_issues
        if not replay:
            original[iteration] = batch if verified else None
            if verified:
                anchors.update({str(i): h for i, _, h in batch if i < 8})
        commits.append(dict(e, replay=replay, batch_verified=verified,
                            gbs_consistent=(len(batch)==gbs and all(r["consumed_samples"]==iteration*gbs for r in group)),
                            effective_tokens=sum(s[1] for s in batch)))
    return by_step, commits, anchors


def read_events(run: Path) -> tuple[list[dict], list[str]]:
    """Read all ranks, deduplicate exact events, report truncated/corrupt evidence."""
    events, errors, seen = [], [], {}
    for path in sorted(run.glob("attempts/*/events/rank-*.jsonl")):
        last = None
        for line_no, line in enumerate(lines(path), 1):
            try:
                row = parse_json(line)
                validate_event(row, int(path.parents[1].name), int(path.stem[5:]))
                key = (row["attempt"], row["rank"], row["sequence"])
                if key in seen:
                    if seen[key] != row:
                        errors.append(f"conflicting event: {path}:{line_no}")
                    continue
                if last and (
                    row["clock_id"] != last["clock_id"]
                    or row["sequence"] <= last["sequence"]
                    or row["monotonic_ns"] < last["monotonic_ns"]
                ):
                    raise ValueError("inconsistent process clock or sequence")
                seen[key] = row
                last = row
                events.append(row)
            except ValueError as exc:
                errors.append(f"{path}:{line_no}: {exc}")
    return sorted(events, key=lambda r: (r["attempt"], r["rank"], r["sequence"])), errors


def execution_evidence(run, issues):
    path = run / "execution.json"
    try:
        data = read_json(path)
        fields(data, {})
        if "controller_error" in data:
            fields(data, dict(controller_error=string))
            issues.append(data["controller_error"])
            return {"controller_error": data["controller_error"]}
        fields(
            data,
            dict(
                attempt=uint,
                exit_code=lambda x: type(x) is int,
                exhausted=boolean,
                history=lambda x: isinstance(x, list),
            ),
        )
        for h in data["history"]:
            fields(
                h,
                dict(
                    event_id=uint,
                    iteration=uint,
                    checkpoint_iteration=uint,
                    restart_attempt=uint,
                    active_ranks=rank_list,
                    failed_ranks=rank_list,
                    timing_source=string,
                ),
            )
            if "launch_to_ready_s" in h:
                fields(h, dict(launch_to_ready_s=seconds))
            if "loaded_iteration" in h:
                fields(h, dict(loaded_iteration=uint, recovery_wall_s=seconds))
        if len({h["event_id"] for h in data["history"]}) != len(data["history"]):
            raise ValueError("duplicate restart history")
        return data
    except (FileNotFoundError, ValueError) as error:
        issues.append(f"{path}: {error}")
        return {}


NATIVE = {
    "recovery_decision_timing": {"iteration": uint, "decide_ms": seconds},
    "scheduled_fault_idle_ranks": {"iteration": uint, "idle_ranks": rank_list, "active_victims": rank_list},
    "recovery_decision": {"active_ranks": rank_list, "failed_ranks": rank_list},
    "recovery_memory_rank": {"rank": uint, "iteration": uint, "allocated": uint,
                             "reserved": uint, "peak_allocated": uint, "peak_reserved": uint},
    "recovery_peak_memory": {"iteration": uint, "max_allocated_bytes": uint},
}


def native_evidence(run: Path, issues: list[str]) -> dict:
    """Retain native timings, peaks and old iteration logs as supplemental evidence."""
    result = dict(events=[], iterations=[], errors=[])
    for path in sorted(run.glob("attempts/*/ranks/*.log")):
        iteration = None
        for number, line in enumerate(lines(path), 1):
            match = ITERATION.search(line)
            if match:
                result["iterations"].append(
                    dict(iteration=int(match[1]), attempt=int(path.parents[1].name),
                         loss=float(loss[1]) if (loss := LOSS.search(line)) else None,
                         duration_s=float(match[2]) / 1000, source=f"{path}:{number}")
                )
            start = line.find("{")
            if start >= 0:
                try:
                    row = parse_json(line[start:])
                    if isinstance(row, dict) and "event" in row:
                        fields(row, NATIVE.get(row["event"], {}))
                        if row["event"] == "recovery_memory_rank":
                            row["attempt"] = int(path.parents[1].name)
                            if row["rank"] != int(path.stem.split("-")[-1]):
                                raise ValueError("memory diagnostic rank differs from log path")
                        if row["event"] == "recovery_decision_timing":
                            if "abort_ms" in row:
                                fields(row, dict(abort_ms=seconds))
                            if "world_rebuild_ms" in row:
                                fields(row, dict(world_rebuild_ms=seconds))
                            if "decision_transport" in row:
                                fields(row, dict(decision_start_ns=uint, decision_end_ns=uint,
                                                 world_start_ns=uint, world_end_ns=uint))
                            iteration = row["iteration"]
                        if row["event"] in ("fault_detected", "recovery_step_done"):
                            iteration = row.get("iteration", iteration)
                        if row["event"] == "recovery_metrics" and iteration is not None:
                            row.setdefault("iteration", iteration)
                        result["events"].append(dict(row, observer_rank=int(path.stem.split("-")[-1]), source=f"{path}:{number}"))
                except json.JSONDecodeError:
                    if '"event"' in line[start:]:
                        issues.append(f"{path}:{number}: invalid native event JSON")
                except (TypeError, ValueError) as exc:
                    issues.append(f"{path}:{number}: invalid native event: {exc}")
            complete = re.search(r"elastic recovery complete at iteration (\d+): (.+)", line)
            if complete:
                result["events"].append(
                    dict(
                        event="native_complete",
                        iteration=int(complete[1]),
                        detail=complete[2],
                        source=f"{path}:{number}",
                    )
                )
            exit_line = re.search(r"fault injection exiting rank (\d+) at iteration (\d+)", line)
            if exit_line:
                result["events"].append(
                    dict(
                        event="native_victim_exit",
                        physical_rank=int(exit_line[1]),
                        iteration=int(exit_line[2]),
                        source=f"{path}:{number}",
                    )
                )
            if "out of memory" in line.lower() or re.search(r"lm loss\s*:\s*[+-]?(?:nan|inf)", line, re.I):
                result["errors"].append(dict(message=line, source=f"{path}:{number}"))
    return result


def read_identity(run, anchors, issues):
    path = run / "evidence.json"
    try:
        identity = read_json(path)
        fields(identity, {})
        identity["sample_anchors"] = anchors
        workload_evidence(identity)
        return identity
    except (FileNotFoundError, ValueError) as error:
        issues.append(f"{path}: missing or invalid actual data/model fingerprint: {error}")
        return None


def measured_stages(spec, commits, events, primary):
    stages = []
    bounds = [0] + [e["iteration"] for e in spec["faults"]] + [spec["train_iters"]]
    for k in range(len(bounds) - 1):
        rows = [
            e
            for e in commits
            if bounds[k] < e["iteration"] <= bounds[k + 1]
            and e["batch_verified"]
            and not e["replay"]
            and not e["recovery"]
        ]
        costs = [
            e["duration_s"]
            for e in primary
            if e["event"] == "checkpoint_end" and bounds[k] < e.get("iteration", -1) <= bounds[k + 1]
        ]
        window = (formal_window(rows, spec["contract"]["steady_window"]) if spec["mode"] == "formal"
                  else rows[5:10] if len(rows) >= 10 else [])
        if spec["mode"] in CHAIN_NO_FAULT:
            window = rows if [e["iteration"] for e in rows] == list(range(1, spec["train_iters"] + 1)) else []
        if spec["mode"] == ATOMIC:
            wanted = atomic_window(spec["case_id"], k)
            window = [e for e in rows if e["iteration"] in wanted]
            if [e["iteration"] for e in window] != wanted:
                window = []
        tokens = statistics.mean(e["effective_tokens"] for e in window) / spec["gbs"] if window else None
        peaks = [
            e["peak_allocated_bytes"]
            for e in events
            if e["event"] == "commit" and "peak_allocated_bytes" in e and bounds[k] < e["iteration"] <= bounds[k + 1]
        ]
        stages.append(
            dict(
                stage=k,
                t_s=(statistics.median(e["commit_interval_s"] for e in window)
                     if spec["mode"] in CHAIN_NO_FAULT and window else
                     statistics.mean(e["duration_s"] for e in window) if window else None),
                valid_steps=len(rows),
                effective_tokens_per_sample=tokens,
                peak_allocated_bytes=max(peaks, default=None),
                window_iterations=[e["iteration"] for e in window],
                save_s=statistics.mean(costs) if costs else None,
            )
        )
    return stages


def measure_soft_recovery(starts, events, by_step, step_time, issues):
    """Measure injection through the credited optimizer commit on one survivor clock."""
    ends = {
        (e["attempt"], e["rank"], e["iteration"]): e for e in events if e["event"] == "recovery_commit" and e["valid"]
    }
    for start in starts:
        iteration = start["iteration"] + 1
        end = ends.get((start["attempt"], start["rank"], iteration))
        if end is None:
            continue
        if (
            end["clock_id"] != start["clock_id"]
            or end["monotonic_ns"] <= start["monotonic_ns"]
            or not any(
                e["rank"] == start["rank"]
                and e["recovery"]
                and not e["skipped"]
                and start["sequence"] < e["sequence"] < end["sequence"]
                for e in by_step.get((start["attempt"], iteration), [])
            )
        ):
            issues.append(f"invalid recovery commit or clock for event {start['event_id']}")
            return {}
        wall = (end["monotonic_ns"] - start["monotonic_ns"]) / 1e9
        return dict(
            wall_s=wall,
            net_s=net_pause(wall, 1, step_time) if step_time else None,
            rollback_s=0.0,
            rollback_steps=0,
            recovery_credit_steps=1,
            timing_rank=start["rank"],
        )
    return {}


def soft_phase_account(rec, start, events, planner, decisions):
    """Place native pre-group durations and timestamped worker spans on the fault clock."""
    trace = [e for e in events if e["attempt"] == start["attempt"] and e["rank"] == start["rank"]
             and e["clock_id"] == start["clock_id"]]
    iteration = start["iteration"]
    origin = start["monotonic_ns"]
    wall = rec["wall_s"]
    spans = []

    def at(e):
        return (e["monotonic_ns"] - origin) / 1e9

    setup = [e for e in trace if e["event"] == "recovery_setup_start" and e.get("iteration") == iteration]
    if len(setup) == 1:
        rec["detection_s"] = at(setup[0])
        spans.append((0, rec["detection_s"]))
    if any(e["clock_id"] != start["clock_id"] for e in events
           if e["attempt"] == start["attempt"] and e["rank"] == start["rank"] and e.get("iteration") == iteration
           and e["event"] in ("recovery_setup_start", "training_groups_end", "transfer_end")):
        return False
    for event in ("training_groups_end", "transfer_end"):
        for e in trace:
            if e["event"] == event and e.get("iteration") == iteration and e.get("local_work", True):
                spans.append((at(e) - e["duration_s"], at(e)))
    steps = [e for e in trace if e["event"] == "step_start" and e.get("iteration") == iteration + 1]
    ends = [e for e in trace if e["event"] == "step_end" and e.get("iteration") == iteration + 1]
    if len(steps) == len(ends) == 1:
        left, right = at(steps[0]), at(ends[0])
        rec["recovery_step_s"] = right - left
        spans.append((left, right))
    # The historical planner's first survivor-world collective was lazy. Its outer
    # duration includes schema exchange. Only the inner search is timed separately.
    search = next((re.search(r"\bdecide_ms=(\d+(?:\.\d+)?)\b", d.get("reason", ""))
                   for d in decisions if d["observer_rank"] == start["rank"]), None)
    outer = rec.get("decision_s")
    if search and "decision_transport" not in planner and outer is not None and rec.get("comm_rebuild_s") is not None:
        inner = min(float(search[1]) / 1000, outer)  # Legacy search clock rounded to milliseconds.
        rec["comm_rebuild_s"] += outer - inner
        rec["decision_s"] = inner
        rec["phase_sources"]["decision_s"] = "rank-local planner search (rounded ms)"
        rec["phase_sources"]["comm_rebuild_s"] = "world and training groups plus non-search portion of legacy decide (includes schema exchange)"
    if "decision_transport" in planner:
        rec["phase_sources"]["decision_s"] = f"{planner['decision_transport']} decision including control exchange"
        for prefix in ("decision", "world"):
            spans.append(((planner[f"{prefix}_start_ns"] - origin) / 1e9,
                          (planner[f"{prefix}_end_ns"] - origin) / 1e9))
    elif outer is not None:
        # Native world rebuild and decide run sequentially inside setup before training groups.
        if len(setup) != 1 or "world_rebuild_ms" not in planner:
            return False
        left = at(setup[0])
        spans.append((left, left + outer + planner["world_rebuild_ms"] / 1000))
    ordered = sorted(spans)
    return bool(ordered) and all(0 <= a <= b <= wall for a, b in ordered) and all(
        left[1] <= right[0] for left, right in zip(ordered, ordered[1:])
    )


def add_step_metrics(m, commits):
    initial = m["world_size"]
    alive, active = set(range(initial)), initial
    losses = {(r["attempt"], r["iteration"]): r for r in m["native"]["iterations"] if r["loss"] is not None}
    for i, stage in enumerate(m["stages"]):
        if i:
            rec = m["recoveries"][i - 1]
            alive.difference_update(rec["failed_ranks"])
            active = len(rec["active_ranks"]) if rec["active_ranks"] is not None else None
        stage.update(
            initial_gpus=initial,
            alive_gpus=len(alive),
            active_gpus=active,
            gpu_retention_ratio=active / len(alive) if active is not None and alive else None,
            active_fraction_of_initial=active / initial if active is not None else None,
            gbs=m["contract"]["gbs"],
        )
    boundaries = [r["iteration"] for r in m["recoveries"]]
    for e in commits:
        idx = sum(e["iteration"] > b for b in boundaries)
        # Ckpt replay belongs to the restored layout, even before the old high-water mark.
        if e["replay"]:
            idx = next((j + 1 for j, r in enumerate(m["recoveries"]) if r.get("restart_attempt") == e["attempt"]), idx)
        loss = losses.get((e["attempt"], e["iteration"]))
        if m.get("mode") in CHAIN_NO_FAULT and e.get("loss") is not None:
            loss = dict(loss=e["loss"], source="last_stage_commit")
        if e["recovery"] and loss and loss["loss"] == 0:
            loss = None
        alive_count = m["stages"][idx]["alive_gpus"] if idx < len(m["stages"]) else None
        duration = e["commit_interval_s"]
        rate = e["effective_tokens"] / duration if e["batch_verified"] and duration > 0 else None
        e["loss_missing_reason"] = (
            None if loss else ("recovery step without reported loss" if e["recovery"] else "no native lm loss record")
        )
        e.update(
            stage=idx,
            compute_s=None if e["recovery"] else e["duration_s"],
            loss=loss["loss"] if loss else None,
            loss_source=loss["source"] if loss else None,
            tokens_per_s=m["contract"]["seq_length"] * m["contract"]["gbs"] / duration if rate is not None else None,
            effective_tokens_per_s=rate,
            effective_tokens_per_s_alive_gpu=rate / alive_count if rate is not None and alive_count else None,
        )
    keys = (
        "attempt",
        "iteration",
        "stage",
        "replay",
        "recovery",
        "loss",
        "loss_source",
        "loss_missing_reason",
        "commit_interval_s",
        "compute_s",
        "tokens_per_s",
        "effective_tokens_per_s",
        "effective_tokens_per_s_alive_gpu",
        "batch_verified",
        "gbs_consistent",
    )
    m["steps"] = [{k: e[k] for k in keys} for e in commits]
    for i, stage in enumerate(m["stages"]):
        rows = [e for e in commits if e["stage"] == i]
        stage["gbs_consistent"] = all(e["gbs_consistent"] for e in rows) if rows else None


def planner_observations(search, commits, events, start, end, active):
    """Bind a coordinator prediction to this fault's observed steady steps and rank peaks."""
    selected = search["selected"]
    ranks = {r for rep in selected["target"]["replicas"] for s in rep["stages"] for r in s["ranks"]}
    if ranks != set(active):
        raise ValueError("controller prediction differs from the installed active ranks")
    peaks = {}
    for row in events:
        if (row["event"] == "commit" and row["rank"] in ranks and start < row["iteration"] <= end):
            rank = row["rank"]
            peaks[rank] = max(peaks.get(rank, 0), row["peak_allocated_bytes"])
    if set(peaks) != ranks:
        raise ValueError("missing per-rank peak after recovery")
    peak_rank = min(peaks, key=lambda r: (-peaks[r], r))
    # Recovery is start+1. Exclude both aftermath commits, retain the raw window.
    window = [c["commit_interval_s"] for c in commits if start + 3 < c["iteration"] <= end
              and c["batch_verified"] and not c["recovery"] and not c["replay"]]
    observed = statistics.median(window) if 5 <= len(window) <= 10 else None
    predicted = selected["predicted_step_s"]
    proof = {key: search.get(key) for key in (
        "Q_star", "U", "remaining_upper_j", "optimality_gap", "proof_scope", "proven_optimal",
        "stop_reason", "generated", "evaluated", "truncated",
    )}
    return dict(**proof, predicted_step_s=predicted, predicted_peak_bytes=selected["predicted_peak_bytes"],
                observed_step_s=observed, step_relative_error=predicted / observed - 1 if observed else None,
                peak_allocated_bytes_by_rank=peaks, peak_rank=peak_rank,
                headroom_30_6_gib=30.6 - peaks[peak_rank] / 2**30, headroom_36_gib=36 - peaks[peak_rank] / 2**30)


def parse_attempts(run: Path, spec: dict):
    """Reconstruct training only after a run passed preflight."""
    events, issues = read_events(run)
    native = native_evidence(run, issues)
    status = execution_evidence(run, issues)
    history = {e["event_id"]: e for e in status.get("history", [])}
    primary = [e for e in events if e["rank"] == 0]
    receipt = run / "shared_samples.json"
    expected = read_json(receipt)["batch_sha256"] if receipt.is_file() else None
    layout = spec["contract"].get("initial_layout") if spec.get("mode") in CHAIN_NO_FAULT else None
    by_step, commits, anchors = committed_batches(events, spec["gbs"], issues, expected, layout)
    highwater = 0
    for commit in commits:
        if not commit["batch_verified"] or commit["iteration"] > highwater + 1:
            break
        highwater = max(highwater, commit["iteration"])
    stages = measured_stages(spec, commits, events, primary)
    recoveries = []
    active = set(range(spec["world_size"]))
    placement = sorted(active)
    attempt_id, begin = 0, 0

    expected_steps = set()

    def check_steps(end):
        expected_steps.update((attempt_id, n) for n in range(begin + 1, end + 1))
        expected_ranks = {i for i, physical in enumerate(placement) if physical in active}
        for iteration in range(begin + 1, end + 1):
            ranks = {r["rank"] for r in by_step.get((attempt_id, iteration), [])}
            if ranks != expected_ranks:
                issues.append(f"missing or unexpected committing ranks at attempt {attempt_id}, step {iteration}")
                break

    def check_ready(loaded):
        path = run / "attempts" / str(attempt_id) / "attempt.json"
        try:
            plan = read_json(path)
            fields(plan, dict(attempt=uint, physical_ranks=rank_list))
            if plan["attempt"] != attempt_id or plan["physical_ranks"] != placement:
                raise ValueError("physical placement differs from restart history")
        except (FileNotFoundError, ValueError) as error:
            issues.append(f"{path}: {error}")
        ready = [e for e in events if e["event"] == "train_ready" and e["attempt"] == attempt_id]
        if sorted(e["rank"] for e in ready) != list(range(len(placement))) or any(
            e["iteration"] != loaded or e["consumed_samples"] != loaded * spec["gbs"] for e in ready
        ):
            issues.append(f"missing or inconsistent train-ready evidence for attempt {attempt_id}")

    check_ready(0)
    for f in spec["faults"]:
        k = f["event_id"]
        evidence = history.get(k)
        loaded = None
        check_steps(f["iteration"])
        begin = f["iteration"]
        previous = active.copy()
        targets = previous.intersection(f["kill_ranks"])
        rec = dict(
            event_id=k,
            iteration=f["iteration"],
            failed_ranks=f["kill_ranks"],
            wall_s=None,
            net_s=None,
            rollback_s=None,
            rollback_steps=None,
            active_ranks=None,
            recovery_credit_steps=0,
        )
        starts = [
            e
            for e in events
            if e["event"] == "fault_start"
            and e["attempt"] == attempt_id
            and e.get("event_id") == k
            and e.get("iteration") == f["iteration"]
        ]
        noop = not targets and any(
            e["event"] == "no_active_target" and e["attempt"] == attempt_id
            and e["iteration"] == f["iteration"] and e["event_id"] == k for e in primary
        )
        if spec["method"] == "soft" and not targets:
            noop = any(
                e["event"] == "scheduled_fault_idle_ranks" and e["iteration"] == f["iteration"]
                and set(e["idle_ranks"]) == set(f["kill_ranks"]) and not e["active_victims"]
                for e in native["events"]
            )
        if not (starts or evidence or noop):
            issues.append(f"scheduled fault {k} was not observed")
            break
        if spec["method"] == "soft" and starts:
            rec.update(measure_soft_recovery(starts, events, by_step, stages[k + 1]["t_s"], issues))
        elif spec["method"] == "ckpt_restart" and evidence:
            if (
                evidence["failed_ranks"] != f["kill_ranks"]
                or evidence["iteration"] != f["iteration"]
                or evidence["restart_attempt"] != attempt_id + 1
                or (spec["mode"] == ATOMIC and evidence["checkpoint_iteration"] != 2)
                or not starts
                or not targets
            ):
                issues.append(f"checkpoint fault evidence differs from trace at event {k}")
            if spec["mode"] == ATOMIC:
                from atomic_checkpoint import check_receipt
                try:
                    check_receipt(spec, run, attempt_id)
                except (ValueError, OSError, KeyError) as error:
                    issues.append(f"invalid shared snapshot: {error}")
            elif not any(
                e["event"] == "checkpoint_end"
                and e["attempt"] == attempt_id
                and e["iteration"] == evidence["checkpoint_iteration"]
                for e in primary
            ):
                issues.append(f"missing source checkpoint for event {k}")
            # The supervisor selects physical replicas before any worker loads the checkpoint.
            if evidence["active_ranks"] == surviving_ranks(spec, sorted(previous), f["kill_ranks"]):
                rec["active_ranks"] = evidence["active_ranks"]
            loaded = evidence.get("loaded_iteration")
            if loaded is not None:
                replay = [
                    e
                    for e in commits
                    if e["attempt"] == evidence["restart_attempt"] and loaded < e["iteration"] <= f["iteration"]
                ]
                lost = f["iteration"] - loaded
                rec.update(
                    wall_s=evidence.get("recovery_wall_s"),
                    net_s=evidence.get("recovery_wall_s"),
                    rollback_steps=lost,
                    restart_attempt=evidence["restart_attempt"],
                )
                if loaded != evidence.get("checkpoint_iteration") or lost < 0:
                    issues.append(f"invalid loaded checkpoint evidence for event {k}")
                expected_ranks = set(range(len(evidence["active_ranks"])))
                if (
                    lost >= 0
                    and len(replay) == lost
                    and all(
                        e["replay"]
                        and e["batch_verified"]
                        and {r["rank"] for r in by_step[e["attempt"], e["iteration"]]} == expected_ranks
                        for e in replay
                    )
                ):
                    rec["rollback_s"] = sum(e["duration_s"] for e in replay)
                rec["timing_source"] = evidence["timing_source"]
            elif rec["active_ranks"] == []:
                rec["aborted"] = True
        elif noop:
            rec.update(wall_s=0.0, net_s=0.0, rollback_s=0.0, rollback_steps=0, no_active_target=True)
        if not rec.get("no_active_target") and (starts or evidence):
            victims = {
                e["physical_rank"]
                for e in events
                if e["event"] == "victim_exit"
                and e["event_id"] == k
                and e["attempt"] == attempt_id
                and e["rank"] < len(placement)
                and placement[e["rank"]] == e["physical_rank"]
            }
            if victims != targets:
                issues.append(f"victim set differs from physical trace for event {k}")
        recoveries.append(rec)
        rec["document_rollback_estimate_s"] = (
            0.0 if rec.get("no_active_target") and spec["method"] == "ckpt_restart" else
            PAPER_CKPT_INTERVAL / 2 * stages[0]["t_s"]
            if loaded is not None and rec["rollback_s"] is not None and stages[0]["t_s"] is not None else None
        )
        decisions = [
            e
            for e in native["events"]
            if spec["method"] == "soft"
            and e["event"] == "recovery_decision"
            and e.get("iteration", f["iteration"]) == f["iteration"]
            and set(e["failed_ranks"]) == targets
        ]
        if decisions:
            rec["active_ranks"] = decisions[0]["active_ranks"]
            rec["idle_ranks"] = sorted(previous - set(f["kill_ranks"]) - set(rec["active_ranks"]))
            if any("idle_ranks" in d and (not rank_list(d["idle_ranks"]) or set(d["idle_ranks"]) != set(rec["idle_ranks"]))
                   for d in decisions):
                issues.append(f"idle ranks contradict active or failed ranks for event {k}")
            if any(e["active_ranks"] != rec["active_ranks"] for e in decisions):
                issues.append(f"inconsistent active ranks for event {k}")
            searches = [e for e in native["events"] if e["event"] == "recovery_search"
                        and set(e.get("failed_ranks", ())) == targets]
            if searches and spec["model_name"] == "14b":
                try:
                    search, = searches
                    stop = (spec["faults"][k + 1]["iteration"] if k + 1 < len(spec["faults"])
                            else spec["train_iters"])
                    rec.update(planner_observations(search, commits, events, f["iteration"], stop,
                                                    rec["active_ranks"]))
                except (KeyError, ValueError, TypeError) as error:
                    issues.append(f"invalid planner evidence at event {k}: {error}")
        start_seq = {e["rank"]: e["sequence"] for e in starts}
        explicit_abort = highwater == f["iteration"] and any(
            e["event"] == "error"
            and e["attempt"] == attempt_id
            and e["rank"] in start_seq
            and e["sequence"] > start_seq[e["rank"]]
            and "COVERAGE_GAP: failed ranks" in e["message"]
            for e in events
        )
        if spec["method"] == "soft" and explicit_abort:
            rec.update(aborted=True, active_ranks=[], reason="native planner: COVERAGE_GAP")
        if spec["method"] == "soft" and starts and rec["active_ranks"] is None:
            issues.append(f"missing native recovery decision for event {k}")
        if spec["method"] == "soft" and starts:
            native_exits = {
                e["physical_rank"]
                for e in native["events"]
                if e["event"] == "native_victim_exit" and e["iteration"] == f["iteration"]
            }
            if targets != native_exits:
                issues.append(f"native victim exits differ from physical trace for event {k}")
        for s in (e for e in events if e["event"] == "victim_exit" and e.get("event_id") == k):
            if any(
                e["attempt"] == s["attempt"]
                and e["rank"] == s["rank"]
                and e["sequence"] > s["sequence"]
                and e["event"] in ("step_end", "commit", "process_complete")
                for e in events
            ):
                issues.append(f"target worker continued after event {k}")
        timings = [
            e
            for e in native["events"]
            if e["event"] == "recovery_decision_timing" and e.get("iteration") == f["iteration"]
        ]
        if timings:
            rec["decision_timing_s"] = {
                key[:-3] + "_s": v / 1000
                for key, v in timings[0].items()
                if key.endswith("_ms") and isinstance(v, (int, float))
            }
        peaks = [
            e["max_allocated_bytes"]
            for e in native["events"]
            if e["event"] == "recovery_peak_memory"
            and e.get("iteration") == f["iteration"] + 2
            and "max_allocated_bytes" in e
        ]
        rec["recovery_peak_bytes"] = max(peaks, default=None)
        memory_phases = {"before_fault": 0, "after_commit": 1, "first_ordinary_step": 2}
        memory_rows = [e for e in native["events"] if e["event"] == "recovery_memory_rank"
                       and e["attempt"] == attempt_id and e.get("phase") in memory_phases
                       and e["iteration"] == f["iteration"] + memory_phases[e["phase"]]]
        if memory_rows:
            rec["recovery_memory_by_rank"] = sorted(memory_rows, key=lambda e: (e["rank"], e["iteration"]))

        if spec["method"] == "soft" and rec.get("recovery_credit_steps") and (not timings or not peaks):
            issues.append(f"missing recovery decision timing or peak memory for event {k}")
        if spec["mode"] == ATOMIC and loaded is not None:
            ready_peaks = [e.get("peak_allocated_bytes") for e in events if e["event"] == "train_ready"
                           and e["attempt"] == evidence["restart_attempt"]]
            if ready_peaks and all(uint(p) for p in ready_peaks):
                rec["recovery_peak_bytes"] = max(ready_peaks)
            else:
                issues.append(f"missing restart peak memory at event {k}")
        rec["load_s"] = next(
            (
                e["duration_s"]
                for e in primary
                if e["event"] == "load_end" and evidence and e["attempt"] == evidence["restart_attempt"]
            ),
            None,
        )
        if evidence and evidence.get("loaded_iteration") is not None and rec["load_s"] is None:
            issues.append(f"missing native checkpoint load evidence for event {k}")
        # Native planner fields are rank-local. Only the same survivor clock can
        # contribute components to its measured recovery wall.
        clock_rank = rec.get("timing_rank")
        planner = next((e for e in timings if e["observer_rank"] == clock_rank), {})
        phases = defaultdict(list)
        for e in events:
            if (e["event"] in ("training_groups_end", "transfer_end") and e["attempt"] == attempt_id
                    and e["iteration"] == f["iteration"] and e["rank"] == clock_rank):
                phases[e["event"]].append(e["duration_s"] if e.get("local_work", True) else 0.0)
        groups, transfers = phases["training_groups_end"], phases["transfer_end"]
        if clock_rank is not None and (len(groups) != 1 or "world_rebuild_ms" not in planner):
            issues.append(f"missing or ambiguous communication rebuild timing for event {k}")
        launch_ready = evidence.get("launch_to_ready_s") if evidence else None
        load = rec["load_s"]
        rec.update(
            detection_s=None,
            decision_s=planner["decide_ms"] / 1000 if planner else None,
            comm_rebuild_s=(planner["world_rebuild_ms"] + planner.get("abort_ms", 0)) / 1000 + groups[0]
            if "world_rebuild_ms" in planner and len(groups) == 1 else None,
            state_transfer_s=load if load is not None else sum(transfers) if transfers else None,
            restart_init_s=launch_ready - load
            if load is not None and launch_ready is not None and launch_ready >= load
            else None,
            rollback_loss_s=rec["rollback_s"],
        )
        # Restart init is measured on the supervisor clock and explicitly excludes load.
        rec["phases_disjoint"] = bool(launch_ready is not None and load is not None and launch_ready >= load)
        rec["phase_sources"] = dict(
            detection_s="injected fault to recovery setup on the same survivor clock",
            decision_s="native decide_ms",
            comm_rebuild_s="timing rank retirement, world rebuild, training and active group installation",
            state_transfer_s="checkpoint load"
            if spec["method"] == "ckpt_restart"
            else "timing rank launch through wait",
            restart_init_s="supervisor launch-to-ready minus load, includes polling",
            rollback_loss_s="verified replay commits",
        )
        if spec["method"] == "soft" and rec.get("wall_s") is not None and clock_rank is not None:
            start = next(e for e in starts if e["rank"] == clock_rank)
            rec["phases_disjoint"] = soft_phase_account(rec, start, events, planner, decisions)
            rec["phase_sources"]["recovery_step_s"] = "step_start to step_end on the timing rank"
            following = [e for e in by_step.get((attempt_id, f["iteration"] + 2), []) if e["rank"] == clock_rank]
            if len(following) == 1 and not following[0]["skipped"]:
                rec["first_ordinary_step_s"] = following[0]["commit_interval_s"]
        if rec.get("no_active_target"):
            rec["active_ranks"] = sorted(previous)
        try:
            active = active_after(previous, f["kill_ranks"], rec["active_ranks"], aborted=bool(rec.get("aborted")))
        except ValueError as error:
            issues.append(f"event {k}: {error}")
            rec["active_ranks"] = None
            break
        if rec.get("aborted"):
            if highwater != begin:
                issues.append("abort does not match last committed iteration")
            break
        if spec["method"] == "ckpt_restart" and evidence:
            attempt_id += 1
            placement = sorted(active)
            begin = evidence["checkpoint_iteration"]
            check_ready(begin)
            if loaded is None:
                issues.append(f"missing supervisor loaded_iteration for restart attempt {attempt_id}")
                break
    stopped = {h["restart_attempt"] - 1 for h in history.values()}
    covered_abort = any(r.get("reason") == "native planner: COVERAGE_GAP" for r in recoveries)
    invalid = any(
        e["event"] == "error"
        and not (
            e["attempt"] in stopped
            and any(
                s in e.get("message", "").lower()
                for s in ("connection closed", "peer", "collective", "communicator", "connection reset")
            )
        )
        and not (covered_abort and "COVERAGE_GAP: failed ranks" in e["message"])
        for e in events
    ) or bool(native["errors"])
    oom = any(e.get("status") == "oom" for e in events) or any(
        "out of memory" in e["message"].lower() for e in native["errors"]
    )
    capacity_estimate = any(
        e["event"] == "error" and "recovery HBM budget; no recovery candidate can fit" in e.get("message", "")
        for e in events
    )
    aborted_at = next((r["event_id"] for r in recoveries if r.get("aborted")), None)
    needed_stages = stages if aborted_at is None else stages[: aborted_at + 1]
    needed_recoveries = recoveries if aborted_at is None else recoveries[:aborted_at]
    formal = spec["mode"] == "formal"
    if aborted_at is None:
        check_steps(spec["train_iters"])
        terminal = by_step.get((attempt_id, spec["train_iters"]), [])
        ended = {(e["attempt"], e["rank"]): e["sequence"] for e in events if e["event"] == "process_complete"}
        if (
            not terminal
            or highwater != spec["train_iters"]
            or status.get("attempt") != attempt_id
            or any(ended.get((attempt_id, r["rank"]), -1) <= r["sequence"] for r in terminal)
        ):
            issues.append("missing final commit or worker completion in the terminal attempt")
    if set(by_step) - expected_steps:
        issues.append("commits outside the executed attempt/step ranges")
    if set(history) - {r["event_id"] for r in recoveries} or (history and spec["method"] != "ckpt_restart"):
        issues.append("unexpected restart history")
    if status.get("exhausted", False) != (spec["method"] == "ckpt_restart" and aborted_at is not None):
        issues.append("exhaustion differs from verified checkpoint abort")
    if aborted_at is not None and status.get("attempt") != attempt_id:
        issues.append("abort does not match terminal attempt")
    if spec["mode"] == ATOMIC:
        for i, stage in enumerate(needed_stages):
            if stage["window_iterations"] != atomic_window(spec["case_id"], i):
                issues.append(f"missing required atomic window at stage {i}")
        if spec["method"] == "ckpt_restart":
            saves = [e["iteration"] for e in primary if e["event"] == "checkpoint_end"]
            if spec["case_id"] == "no_fault":
                per_rank = [e["rank"] for e in events if e["event"] == "checkpoint_end" and e["iteration"] == 2]
                if sorted(per_rank) != list(range(spec["world_size"])):
                    issues.append("incomplete checkpoint save evidence across ranks")
            if saves != ([2] if spec["case_id"] == "no_fault" else []):
                issues.append("incorrect atomic checkpoint save schedule")
    if formal and any(s["t_s"] is None for s in needed_stages):
        issues.append("insufficient ordinary steps after warmup in a required stage")
    if any(
        r["wall_s"] is None or r["rollback_s"] is None or (formal and r["net_s"] is None) for r in needed_recoveries
    ):
        issues.append("missing complete recovery/replay timing")
    if formal and spec["method"] == "ckpt_restart" and any(s["save_s"] is None for s in needed_stages):
        issues.append("missing checkpoint save measurement for a required stage")
    identity = read_identity(run, anchors, issues)
    if oom:
        final = "oom"
    elif capacity_estimate:
        final = "estimated_infeasible"
    elif invalid or (status and status.get("exit_code") != 0 and not (covered_abort or status.get("exhausted"))):
        final = "failed"
    elif issues:
        final = "incomplete"
    else:
        final = "aborted" if aborted_at is not None else "ok"
    return dict(
        status=final,
        issues=issues,
        stages=needed_stages[: 1 + sum(highwater > r["iteration"] for r in recoveries)] if commits else [],
        recoveries=recoveries,
        native=native,
        evidence_identity=identity,
        progress_highwater=highwater,
        error_evidence=[e for e in events if e["event"] == "error"] + native["errors"],
    ), events, commits


def atomic_evidence(spec, run, result):
    lifecycle_path = run / "lifecycle.json"
    lifecycle = read_json(lifecycle_path) if lifecycle_path.exists() else {}
    usable = result["status"] in ("ok", "aborted")
    issues = result["issues"]
    result["lifecycle"] = {k: lifecycle.get(k) for k in ("init_s", "teardown_s", "source")}
    if usable and (not seconds(lifecycle.get("init_s")) or
                   result["status"] == "ok" and not seconds(lifecycle.get("teardown_s"))):
        issues.append("missing supervisor lifecycle timing")
    result["fault_steps"] = [f["inject_step"] for f in spec["faults"]]
    result["workload_id"] = digest(spec["contract"])
    result["kind"] = "validation" if spec["case_id"] == "continuous4" else "atomic"
    if "comparison_overlap" in spec:
        result.update(kind="resihp_comparison", pin_resihp=spec.get("pin_resihp"),
                      comparison_overlap=spec["comparison_overlap"])
    if spec["method"] == "soft" and spec["faults"]:
        observed, split = set(), set()
        rebuilt = defaultdict(set)
        for path in (run / "attempts/0/ranks").glob("rank-*.log"):
            rank = int(path.stem.split("-")[-1])
            event_id = None
            for line in lines(path):
                lower = line.lower()
                marker = re.fullmatch(r"atomic256 recovery event (\d+)", line.strip())
                if marker:
                    event_id = int(marker[1])
                if "init complete" in lower and ("nccl info" in lower or "rccl info" in lower):
                    if event_id is None:
                        observed.add(rank)
                    else:
                        rebuilt[event_id].add(rank)
                if "nocolor split" in lower or "split from parent comm" in lower:
                    split.add(rank)
        result["split_gate"] = dict(observed_ranks=sorted(observed), split_ranks=sorted(split),
                                    ranks_with_split=len(split),
                                    rebuilt_ranks={str(i): sorted(v) for i,v in rebuilt.items()})
        missing = any(not set(rec["active_ranks"] or []) <= rebuilt[rec["event_id"]]
                      for rec in result["recoveries"] if not rec.get("no_active_target"))
        if usable and (missing or split or observed != set(range(spec["world_size"]))):
            issues.append("split detected or incomplete per-rank RCCL INIT diagnostic coverage")
    if usable and any(step["loss"] is None for step in result["steps"]
                      if not step["recovery"] and not step["replay"]):
        issues.append("missing native loss for ordinary commit")
    for rec in result["recoveries"]:
        rec["inject_step"] = rec["iteration"] + 1
        rec["missing_phase_reasons"] = {k: "no independent same-clock measurement" for k in
            ("detection_s", "decision_s", "comm_rebuild_s", "state_transfer_s", "restart_init_s", "load_s")
            if rec.get(k) is None}
    if spec["method"] == "ckpt_restart" and spec["faults"] and result.get("recoveries"):
        file = run / "attempts/0/snapshot.json"
        if file.exists():
            result["snapshot"] = read_json(file)
    if usable and issues:
        result["status"] = "incomplete"


def parse_run(run: Path) -> dict:
    """Export the observed outcome, including runs stopped before any training."""
    spec = read_json(run / "spec.json")
    validate_spec(spec, historical=True)
    probe = run / "preflight/result.json"
    if probe.exists() and (preflight := read_json(probe))["status"] == "blocked":
        result = dict(status="blocked", issues=preflight["issues"], stages=[], recoveries=[], progress_highwater=0,
                      evidence_identity=None, native=dict(events=[], iterations=[], errors=[]), error_evidence=[])
        events, commits = [], []
    else:
        result, events, commits = parse_attempts(run, spec)
    result.update({k: spec[k] for k in ("schema_version", "run_id", "method", "model_name", "world_size",
                                        "case_id", "repeat_id", "config_id", "mode", "contract", "checkpoint_interval")})
    for key in ("initial_layer_ranges", "reference_mtti_s", "recovery_mtti_seconds"):
        if key in spec:
            result[key] = spec[key]
    result.update(source_run=str(run), parallel_identity=parallel_identity(spec))
    if "overlap_grad_reduce" in spec:
        result["overlap_grad_reduce"] = (result["evidence_identity"] or {}).get("overlap_grad_reduce")
    add_step_metrics(result, commits)
    if spec["mode"] == ATOMIC:
        atomic_evidence(spec, run, result)
        if result["status"] == "ok" and spec["method"] == "ckpt_restart" and spec["case_id"] == "no_fault":
            from atomic_checkpoint import publish_snapshot
            try:
                result["snapshot"] = publish_snapshot(spec, result, events)
            except (OSError, ValueError) as error:
                result["status"] = "incomplete"
                result["issues"].append(f"invalid checkpoint: {error}")
    combined = run / "measurements" / "events.jsonl"
    combined.parent.mkdir(parents=True, exist_ok=True)
    with combined.open("w", encoding="utf-8") as stream:
        for e in events:
            stream.write(json.dumps(dict(run_id=spec["run_id"], **e)) + "\n")
    write_json(run / "measurements" / "measurements.json", result)
    csv_path = run / "measurements" / "steps.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        columns = [
            "attempt",
            "rank",
            "iteration",
            "compute_s",
            "commit_interval_s",
            "consumed_samples",
            "recovery",
            "skipped",
            "replay",
            "batch_verified", "gbs_consistent", "stage", "loss", "loss_source", "loss_missing_reason", "effective_tokens",
            "tokens_per_s", "effective_tokens_per_s", "effective_tokens_per_s_alive_gpu",
        ]
        if spec["mode"] in CHAIN_NO_FAULT:
            columns += ["interval_start_s", "interval_end_s", "learning_rate"]
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(commits)
    return result
