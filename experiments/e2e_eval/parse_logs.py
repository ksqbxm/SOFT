"""Normalize experiment evidence; missing observations never become zero costs."""

from __future__ import annotations

import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from config import (SCHEMA_VERSION, parallel_identity, parse_json, read_json,
                    surviving_ranks, validate_spec, write_json)
from evidence import (active_after, boolean, fields, net_pause, rank_list,
                      seconds, string, uint, validate_event, workload_evidence)

ITERATION = re.compile(r"iteration\s+(\d+)/\s*\d+.*?elapsed time per iteration \(ms\):\s*(\d+(?:\.\d+)?)")


def lines(path: Path):
    with path.open(encoding="utf-8", errors="replace") as stream:
        yield from stream


def committed_batches(events, gbs, issues):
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
            or r["duration_s"] <= 0
            for r in group
        ):
            issues.append(f"invalid optimizer commit at attempt {attempt}, step {iteration}")
        if any([s[0] for s in r["samples"]] != sorted(s[0] for s in r["samples"]) for r in group):
            issues.append(f"out-of-order samples at attempt {attempt}, step {iteration}")
        batch = sorted(sample for r in group for sample in r["samples"])
        start = (iteration - 1) * gbs
        if [s[0] for s in batch] != list(range(start, start + gbs)):
            issues.append(f"consumed batch IDs differ at attempt {attempt}, step {iteration}")
        replay = iteration in original
        if replay and batch != original[iteration]:
            issues.append(f"replay batch content differs at attempt {attempt}, step {iteration}")
        verified = len(issues) == prior_issues
        if not replay:
            original[iteration] = batch if verified else None
            if verified:
                anchors.update({str(i): h for i, _, h in batch if i < 8})
        commits.append(dict(e, replay=replay, batch_verified=verified, effective_tokens=sum(s[1] for s in batch)))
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
    "recovery_decision": {"active_ranks": rank_list, "failed_ranks": rank_list},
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
                    dict(iteration=int(match[1]), duration_s=float(match[2]) / 1000, source=f"{path}:{number}")
                )
            start = line.find("{")
            if start >= 0:
                try:
                    row = parse_json(line[start:])
                    if isinstance(row, dict) and "event" in row:
                        fields(row, NATIVE.get(row["event"], {}))
                        if row["event"] == "recovery_decision_timing":
                            iteration = row["iteration"]
                        if row["event"] in ("fault_detected", "recovery_step_done"):
                            iteration = row.get("iteration", iteration)
                        if row["event"] == "recovery_metrics" and iteration is not None:
                            row.setdefault("iteration", iteration)
                        result["events"].append(dict(row, source=f"{path}:{number}"))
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


def mean_window(rows: list[dict]) -> float | None:
    """The last five of the first ten valid ordinary steps."""
    if len(rows) < 10:
        return None
    return statistics.mean(r["duration_s"] for r in rows[5:10])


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
        tokens = statistics.mean(e["effective_tokens"] for e in rows[5:10]) / spec["gbs"] if len(rows) >= 10 else None
        peaks = [
            e["peak_allocated_bytes"]
            for e in events
            if e["event"] == "commit" and "peak_allocated_bytes" in e and bounds[k] < e["iteration"] <= bounds[k + 1]
        ]
        stages.append(
            dict(
                stage=k,
                t_s=mean_window(rows),
                valid_steps=len(rows),
                effective_tokens_per_sample=tokens,
                peak_allocated_bytes=max(peaks, default=None),
                window_iterations=[e["iteration"] for e in rows[:10]],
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


def parse_run(run: Path) -> dict:
    """Produce measured stages and separate raw/native evidence."""
    spec = read_json(run / "spec.json")
    validate_spec(spec)
    events, issues = read_events(run)
    native = native_evidence(run, issues)
    status = execution_evidence(run, issues)
    history = {e["event_id"]: e for e in status.get("history", [])}
    primary = [e for e in events if e["rank"] == 0]
    by_step, commits, anchors = committed_batches(events, spec["gbs"], issues)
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
        if spec["method"] == "soft" and starts:
            rec.update(measure_soft_recovery(starts, events, by_step, stages[k + 1]["t_s"], issues))
        elif spec["method"] == "ckpt_restart" and evidence:
            if (
                evidence["failed_ranks"] != f["kill_ranks"]
                or evidence["iteration"] != f["iteration"]
                or evidence["restart_attempt"] != attempt_id + 1
                or not starts
                or not targets
                or evidence["active_ranks"] != surviving_ranks(spec, sorted(previous), f["kill_ranks"])
            ):
                issues.append(f"checkpoint fault evidence differs from trace at event {k}")
            if not any(
                e["event"] == "checkpoint_end"
                and e["attempt"] == attempt_id
                and e["iteration"] == evidence["checkpoint_iteration"]
                for e in primary
            ):
                issues.append(f"missing source checkpoint for event {k}")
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
                    active_ranks=evidence["active_ranks"],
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
            elif not evidence["active_ranks"]:
                rec.update(aborted=True, active_ranks=[])
        elif not targets and any(
            e["event"] == "no_active_target"
            and e["attempt"] == attempt_id
            and e["iteration"] == f["iteration"]
            and e["event_id"] == k
            for e in primary
        ):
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
            spec["checkpoint_interval"] / 2 * stages[0]["t_s"]
            if spec["method"] == "ckpt_restart" and stages[0]["t_s"] is not None
            else None
        )
        decisions = [
            e
            for e in native["events"]
            if spec["method"] == "soft"
            and e["event"] == "recovery_decision"
            and e.get("iteration", f["iteration"]) == f["iteration"]
            and set(e["failed_ranks"]) == set(f["kill_ranks"])
        ]
        if decisions:
            rec["active_ranks"] = decisions[0]["active_ranks"]
            if any(e["active_ranks"] != rec["active_ranks"] for e in decisions):
                issues.append(f"inconsistent active ranks for event {k}")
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
            and f["iteration"] < e.get("iteration", -1) <= f["iteration"] + 2
            and "max_allocated_bytes" in e
        ]
        rec["recovery_peak_bytes"] = max(peaks, default=None)
        if spec["method"] == "soft" and rec.get("recovery_credit_steps") and (not timings or not peaks):
            issues.append(f"missing recovery decision timing or peak memory for event {k}")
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
        if evidence and loaded is not None:
            attempt_id += 1
            placement = sorted(active)
            begin = loaded
            check_ready(loaded)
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
    if formal and any(s["t_s"] is None for s in needed_stages):
        issues.append("fewer than ten valid ordinary steps in a required stage")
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
    result = dict(
        schema_version=SCHEMA_VERSION,
        run_id=spec["run_id"],
        method=spec["method"],
        model_name=spec["model_name"],
        world_size=spec["world_size"],
        case_id=spec["case_id"],
        repeat_id=spec["repeat_id"],
        config_id=spec["config_id"],
        mode=spec["mode"],
        contract=spec["contract"],
        status=final,
        issues=issues,
        stages=needed_stages[: len(recoveries) + 1],
        recoveries=recoveries,
        checkpoint_interval=spec["checkpoint_interval"],
        native=native,
        source_run=str(run),
        evidence_identity=identity,
        progress_highwater=highwater,
    )
    result["parallel_identity"] = parallel_identity(spec)
    result["error_evidence"] = [e for e in events if e["event"] == "error"] + native["errors"]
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
            "duration_s",
            "consumed_samples",
            "recovery",
            "skipped",
            "replay",
            "batch_verified",
        ]
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(commits)
    return result
