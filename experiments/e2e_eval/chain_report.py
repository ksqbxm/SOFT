"""CPU evidence reduction and independent verification of a segmented failure chain."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path

if __package__:
    from .config import (
        DENSE_GPT,
        digest,
        parse_json,
        rank_mapping,
        read_json,
        vocabulary,
        write_json,
    )
    from .dp_exposure import exposure
    from .faults.gen_sequences import V2, read_sequence, registered_burst, resolve_event
    from .shared_samples import COUNT, GBS, VOCAB, committed_rows, verify_batch
else:
    from config import (
        DENSE_GPT,
        digest,
        parse_json,
        rank_mapping,
        read_json,
        vocabulary,
        write_json,
    )
    from dp_exposure import exposure
    from faults.gen_sequences import V2, read_sequence, registered_burst, resolve_event
    from shared_samples import COUNT, GBS, VOCAB, committed_rows, verify_batch


PHASES = ("detect_s", "abort_s", "decide_s", "world_rebuild_s", "group_build_s",
          "state_transfer_s", "barrier_s", "recovery_step_wall_s")
T0 = 20


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _stats(times, gbs):
    median = statistics.median(times)
    return dict(n=len(times), median_s=median, cv=statistics.pstdev(times) / statistics.mean(times),
                samples_per_s=gbs / median)


def _windows(steps, gbs):
    times = [step["duration_s"] for step in steps]
    return dict(raw_steps_s=times, all=_stats(times, gbs), from_2=_stats(times[1:], gbs),
                from_4=_stats(times[3:], gbs))


def _ranks(layout, gbs, layers):
    ranks = []
    replicas = layout["replicas"]
    _check(len({r["replica_id"] for r in replicas}) == len(replicas)
           and sum(r["num_microbatches"] for r in replicas) == gbs, "invalid replica assignment")
    for replica in replicas:
        start = 0
        for stage in replica["stages"]:
            lo, hi = stage["layers"]
            _check(start == lo < hi and len(stage["ranks"]) == stage["tp_size"] > 0, "invalid layout stage")
            ranks.extend(stage["ranks"])
            start = hi
        _check(start == layers and replica["num_microbatches"] > 0, "invalid replica size")
    _check(len(set(ranks)) == len(ranks), "rank in more than one stage")
    return set(ranks)


def _peaks(rows):
    """Reduce rank-local allocator counters within a single window, never across phases."""
    by_rank = {}
    for row in rows:
        r = str(row["rank"])
        peak = by_rank.setdefault(r, dict(allocated_bytes=0, reserved_bytes=0))
        for k in peak:
            peak[k] = max(peak[k], row["peak_" + k])
    return _maxima(by_rank)


def _maxima(by_rank):
    _check(all(0 < v["allocated_bytes"] <= v["reserved_bytes"] for v in by_rank.values()), "invalid memory peak")
    result = dict(by_rank=by_rank)
    for field in ("allocated", "reserved"):
        key = field + "_bytes"
        rank = max(sorted(by_rank, key=int), key=lambda r: by_rank[r][key])
        result["max_" + key] = by_rank[rank][key]
        result[field + "_rank"] = int(rank)
    return result


def _cost(steps, wall, gbs, idle, *, timed=False, kill_ack=None):
    # A long T5 interval continues ordinary training after the same CV cut as a short chain.
    # GBS128 recordings predate the shorter 3..6 steady window.
    minimum, maximum = (8, 13) if gbs == GBS else (6, 9)
    _check(len(steps) >= minimum, f"expected 1 event step, 2 aftershocks and {minimum-3}..{maximum-3} steady steps")
    if kill_ack is not None:
        maximum = minimum  # Three steady commits per registered kill, even at high CV.
    stop = minimum
    while stop < maximum and _stats([s["duration_s"] for s in steps[3:stop]], gbs)["cv"] > .03:
        stop += 1
        _check(stop <= len(steps), "missing CV extension")
    _check(timed or stop == len(steps), "unnecessary CV extension")
    windows = _windows(steps[:stop], gbs)
    tk = windows["from_4"]["median_s"]
    first = steps[0]
    raw = windows["raw_steps_s"]
    cv = windows["from_4"]["cv"]
    credit = 0 if idle else first["samples"]
    q_post = gbs / tk
    base = max(0., wall - credit / q_post)
    excess = [max(0., t - tk) for t in raw[1:3]]
    result = dict(windows=windows, t_k=raw[3:], observed_step_s=tk, cv_extended=len(raw) > minimum, high_cv=cv > .03,
                  **({"extra_steps": len(steps) - stop} if timed else {}),
                  G_rec=credit, Q_post=q_post, R_wall_s=wall, R_eq_base_s=base, aftershock_s=raw[1:3],
                  aftershock_excess_s=excess, R_eq_s=0. if idle else base + sum(excess))
    if kill_ack is not None:
        # A target supervisor and the surviving clock rank have different clock origins.
        # Notification follows kill(2). The last receipt follows the clock rank's commit.
        result.update(R_wall_s=None, R_eq_base_s=None, R_eq_s=None,
                      R_wall_bounds_s=[wall, kill_ack],
                      R_eq_bounds_s=[base + sum(excess), max(0., kill_ack - credit / q_post) + sum(excess)])
    return result


def _read(path, clock, errors, gbs, external_budget, drains, prefix=T0):
    hbm, hosts = defaultdict(list), {}
    commits, marks, phases, waits = defaultdict(dict), {}, {}, defaultdict(dict)
    capacity, clocks, t0_ready = {}, {}, False
    for line in _lines(path):
        row = parse_json(line)
        rank, event = row["rank"], row["event"]
        _check(row["attempt"] == 0 and clocks.setdefault(rank, row["clock_id"]) == row["clock_id"],
               "attempt or rank clock changed during chain")
        if event == "commit":
            group = commits[row["iteration"]]
            _check(rank not in group, "duplicate commit")
            group[rank] = row
        elif event == "chain_t0_verified" and rank == clock:
            t0_ready = row["steps"] == prefix and row["samples"] == prefix * gbs
        elif event == "runtime":
            capacity[str(rank)] = row["memory_bytes"]
            if row.get("hostname"):
                hosts.setdefault(rank, row["hostname"])
        elif event == "hbm_preflight":
            hosts[rank] = row["hostname"]
        elif event == "recovery_hbm":
            outside = row["outside_allocator_bytes"]
            # Only training_ready and groups_ready carry the explicit warning bit.
            limit = row.get("external_budget_bytes", external_budget)
            exceeded = row.get("external_budget_exceeded", limit is not None and outside > limit)
            hbm[row["iteration"]].append((rank, outside, exceeded))
        elif event == "chain_fault":
            index = row["fault_index"]
            if "kill_drain" in row:
                _check(str(rank) not in drains[index], "duplicate drain")
                drains[index][str(rank)] = row["kill_drain"]
            if rank == clock:
                _check(index not in marks, "duplicate fault")
                marks[index] = row
        elif event == "chain_recovery" and rank == clock:
            _check(row["fault_index"] not in phases, "duplicate recovery timing")
            phases[row["fault_index"]] = row
        elif event == "recovery_diagnostic_span" and row["name"] == "donor_grad_sync":
            _check(rank not in waits[row["iteration"]], "duplicate donor wait")
            waits[row["iteration"]][rank] = row["gpu_wait_ms"] / 1000
        elif event == "error":
            errors.append(row)
    return commits, marks, phases, waits, capacity, clocks, t0_ready, hbm, hosts


def _lines(path):
    with path.open(encoding="utf-8") as stream:
        yield from stream


def _step(i, rows, active, gbs, expected, clock, layout, vocab=VOCAB):
    _check(set(rows) == active, f"missing or unexpected ranks at step {i}")
    samples = []
    losses = {}
    for rank, row in rows.items():
        _check(row["consumed_samples"] == i * gbs and not row["skipped"], f"invalid commit at step {i}")
        if gbs == GBS:
            _check(row["samples"] == sorted(row["samples"]), f"sample order changed at step {i}, rank {rank}")
            samples.extend(row["samples"])
        if row["loss"] is not None:
            losses[str(rank)] = row["loss"]
    if gbs == GBS:
        samples.sort()
    else:
        samples = committed_rows(rows.values(), layout, vocab)
    start = (i - 1) * gbs
    checksum = verify_batch(samples, i, gbs, expected)
    primary = rows[clock]
    _check(losses, f"no loss at step {i}")
    loss_rank = min(map(int, losses))
    return dict(iteration=i, start_s=primary["interval_start_s"], end_s=primary["interval_end_s"],
                duration_s=primary["commit_interval_s"], samples=len(samples), sample_start=start,
                **({"cache_start": start % COUNT} if gbs != GBS else {}),
                **({"learning_rate": primary["learning_rate"], "commit_wall_ns": primary["wall_ns"]}
                   if "learning_rate" in primary else {}),
                batch_sha256=checksum, batch_verified=True, loss=losses[str(loss_rank)], loss_rank=loss_rank,
                loss_by_rank=losses, loss_agrees=len(set(losses.values())) == 1)


def _kill_receipts(folder, plans, clocks):
    """Verify every training PID against its direct supervisor, including retiring ranks."""
    decision = read_json(folder / "decision.json")
    _check(decision["status"] == "passed" and decision["index"] == len(plans)
           and decision["all_exits_verified"] and not any(folder.glob("failure-*.json")),
           "incomplete kill supervision")
    workers = {}
    for r, clock in clocks.items():
        child = read_json(folder / f"supervisor-{r}.json")
        stop = next((p for p in plans if r not in p["active_ranks"]), None)
        killed = bool(stop and r in stop["active_victims"])
        last = T0 + 6 * (stop["fault_index"] - 1 if stop else len(plans))
        _check(child["rank"] == r and clock == f"{child['hostname']}:{child['pid']}"
               and child["pid"] != child["supervisor_pid"] and child["start_ticks"] > 0
               and child["exit_kind"] == ("target" if killed else "controlled")
               and child["returncode"] == (-9 if killed else 0) and child["last_commit"] == last
               and child["index"] == (stop["fault_index"] if stop else len(plans)),
               f"identity, exit or commit mismatch on rank {r}")
        workers[str(r)] = child
    _check(len({c["run_id"] for c in workers.values()}) == 1, "mixed supervision attempts")
    return workers


def _check_kill(report, event, active, window):
    k, i = event["fault_index"], event["iteration"]
    _check(i == T0 + 1 + 6*(k-1) and len(window) == 6, f"wrong kill schedule for fault {k}")
    workers, detail = report["training_processes"], event["kill"]
    domain = ("tp", "pp", "dp")[k-1]
    sup, drains = detail["supervisor"], detail["drain_by_rank"]
    target, = event["active_victims"]
    peers = active - {target}
    _check(sup["status"] == "hit" and sup["domain"] == domain and sup["index"] == k and sup["step"] == i
           and sup["target"] == target != 0 and sup["survivors"] == event["active_ranks"]
           and sup["returncode"] == -9 and sup["pid"] == workers[str(target)]["pid"]
           and set(drains) == set(map(str, peers)), f"wrong kill target or incomplete evidence at fault {k}")
    op, proof = sup["operation"], sup["witness"]
    _check(op["index"] == k and op["op"] == ("recv_send" if domain == "pp" else "all_reduce")
           and op["ordinal"] == 1 and op["nbytes"] >= sup.get("min_nbytes", 1) and target in op["members"]
           and len(op["members"]) == len(set(op["members"])) > 1 and set(op["members"]) <= active
           and (domain != "pp" or len(op["members"]) == 2)
           and sup["pending_s"] <= sup["signal_s"] <= sup["after_signal_s"] <= sup["reaped_s"]
           <= sup["recovery_ack_s"] <= sup["steady_ack_s"] and proof, f"bad kill evidence at fault {k}")
    version = sup.get("witness_version", 1)
    _check(version in (1, 2), "unknown kill witness protocol")
    if version == 2:
        raw = sup["peer_evidence"]
        _check(set(raw) == {str(r) for r in op["members"] if r != target}, "missing peer receipts")
        for r, receipt in raw.items():
            notified = drains[r]["notified_s"]
            _check(receipt["pid"] == workers[r]["pid"] and receipt["notification_s"] == notified,
                   "wrong peer identity or notification")
            for entry in receipt["entries"]:
                if entry.get("work_status") in ("completed", "pending", "query_error"):
                    _check(entry["entry_s"] <= entry["submitted_s"] <= notified <= entry["query_start_s"]
                           <= entry["query_end_s"] <= drains[r]["abort_start_s"],
                           "peer Work observation outside pre-abort window")
    if proof["kind"] in ("target_work_incomplete", "target_pending_at_trigger"):
        query = proof["before_query_s"]
        _check(query == sup["last_pending_start_s"], "unsubstantiated target query")
        if proof["kind"] == "target_work_incomplete":
            _check(sup["after_signal_s"] < query <= sup["reaped_s"], "missing post-return proof")
        else:
            _check(version == 2 and sup["signal_s"] < query <= sup["after_signal_s"],
                   "missing target proof at the kill trigger")
    else:
        rank = proof["rank"]
        same = rank // 8 == target // 8
        _check(proof["kind"] == "late_peer" and proof["operation"] == op and rank != target
               and rank in op["members"] and proof["same_host"] == same
               and proof["notification_s"] == drains[str(rank)]["notified_s"]
               and proof["entry_s"] > (sup["after_signal_s"] if same else proof["notification_s"]),
               "peer did not witness outstanding operation")
        if version == 2:
            _check(any(entry["operation"] == op and entry["entry_s"] == proof["entry_s"]
                       for entry in raw[str(rank)]["entries"]), "unsubstantiated peer entry")
    for r, d in drains.items():
        _check(d["domain"] == domain and d["pid"] == workers[r]["pid"]
               and d["start_ticks"] == workers[r]["start_ticks"] and d["state_verified"] is True
               and d["pre_step"] == i - 1 and d["consumed_samples"] == (i-1)*report["gbs"]
               and d["planned_microbatches"] > 0
               and 0 < d["notified_s"] <= d["abort_start_s"] <= d["abort_end_s"]
               <= d["shutdown_start_s"] <= d["shutdown_end_s"] <= d["drained_s"],
               f"invalid RCCL drain or rollback for rank {r} at fault {k}")
    local = drains[str(report["clock_rank"])]
    _check(event["injection_s"] == local["notified_s"] and local["drained_s"] <= event["exit_ready_s"],
           "incorrect notification timestamp")
    split = detail["receipt_phases_s"]
    _check(all(t >= -1e-6 for t in split.values()) and math.isclose(
        sum(split.values()), sum(event["phases"].values()), abs_tol=1e-6), "overlapping drain phases")
    for stage, offset, limit in (("recovery", 0, 120), ("steady", 3, 180)):
        elapsed = sup[f"{stage}_elapsed_s"]
        _check(elapsed == sup[f"{stage}_ack_s"] - sup["signal_s"] and 0 < elapsed <= limit
               and 0 < window[offset]["end_s"] - local["notified_s"] <= elapsed + 1e-6,
               f"{stage} deadline or receipt mismatch at fault {k}")


def _measure(summary, run, table, errors):
    prefix = 6 if table.get("model") in DENSE_GPT else T0
    meta = run / "measurements"
    receipt = read_json(meta / "shared_samples.json")
    clock = min(table["events"][-1]["active_ranks"])
    gbs = table["gbs"]
    kill = table.get("kill_windows", False)
    drains = defaultdict(dict)
    commits, marks, phases, waits, capacity, clocks, t0_ready, hbm, hosts = _read(
        meta / "events.jsonl", clock, errors, gbs, table.get("recovery_external_bytes"), drains, prefix)
    if kill:
        summary["training_processes"] = _kill_receipts(meta / "kill", table["events"], clocks)
    summary.update(clock_rank=clock, clock_id=clocks.get(clock), capacity_bytes=capacity,
                   cache_sha256=receipt["cache_sha256"], table_sha256=digest(table))

    def collect(begin, end, ranks, layout, lost=0):
        window = []
        for i in range(begin, end):
            step = _step(i, commits[i], ranks, gbs, receipt["batch_sha256"], clock, layout, table.get("padded_vocab_size", VOCAB))
            if table.get("fault_stream_version") in (2, 3, 5):
                step.update(active_count=len(ranks), idle_count=summary["world_size"]-lost-len(ranks))
            summary["steps"].append(step)
            window.append(step)
        return window

    def contamination(begin, end):
        # Include the last t0 snapshot only when the first fault immediately follows it.
        start = prefix if begin == prefix + 1 else begin
        readings = [row for i in range(start, end) for row in hbm.get(i, ())]
        nodes = summary.get("placement", {}).get("nodes", [])
        affected = {nodes[r // 8] if r // 8 < len(nodes) else hosts.get(r, f"node-{r // 8}")
                    for r, _, exceeded in readings if exceeded}
        return dict(contaminated=bool(affected), contaminated_nodes=sorted(affected),
                    max_outside_allocator_bytes=max((b for _, b, _ in readings), default=None))

    def memory(begin, end):
        return _peaks(row for i in range(begin, end) for row in commits[i].values())

    active = set(range(summary["world_size"]))
    first = collect(1, prefix + 1, active, table["initial_layout"])
    _check(t0_ready, "missing live t0 sample verification")
    summary["t0"] = dict(batch_verified=t0_ready, windows=_windows(first, gbs), peak=memory(1, prefix + 1))
    if gbs != GBS and table["sequence_id"].startswith("T4-"):
        summary["t0"]["dp_sync"] = exposure(commits, summary["world_size"],
                                            bandwidth=table["dp_sync"]["bandwidth_bytes_per_s"])
    timed = "interval_s" in table
    if timed:
        summary["failed_fault_index"] = 1
        before = marks[1]["iteration"] if 1 in marks else max(commits) + 1
        collect(prefix + 1, before, active, table["initial_layout"])
        _check(not any(r["recovery"] for i in range(prefix + 1, before) for r in commits[i].values()),
               "unexpected recovery before first fault")
        previous_signal = first[-1]["end_s"]
    for plan in table["events"]:
        k = plan["fault_index"]
        summary["failed_fault_index"] = k
        _check(k in marks, f"missing chain_fault event at fault {k} on clock rank {clock}")
        mark = marks[k]
        begin = mark["iteration"]
        end = marks[k + 1]["iteration"] if k + 1 in marks else max(commits) + 1
        _check(begin == len(summary["steps"]) + 1, f"unexpected boundary at fault {k}")
        active = set(plan["active_ranks"])
        steps = collect(begin, end, active, plan["layout"], plan["cumulative_lost"])
        _check(steps, f"no committed step at fault {k}")
        idle = plan["status"] == "idle_only"
        _check(mark["requested_offset"] == (None if kill else plan["offset"]) and (k in phases) != idle,
               f"wrong frozen offset or missing recovery timing at fault {k}")
        _check(all(r["recovery"] == (i == begin and not idle) for i in range(begin, end)
                   for r in commits[i].values()), f"unexpected recovery step at fault {k}")
        spans = {p: 0. if idle else phases[k][p] for p in PHASES}
        donors = {r for r, row in commits[begin].items() if row.get("donor")}
        _check(set(waits[begin]) == donors, f"missing or unexpected donor timing at fault {k}")
        observed = {str(r): v for r, v in waits[begin].items()}
        wall = 0. if idle else steps[0]["end_s"] - mark["injection_s"]
        timing = {}
        if timed:
            online = match = None
            timing = dict(scheduled_injection_s=mark["scheduled_injection_s"],
                          actual_interval_s=mark["injection_s"] - previous_signal,
                          injection_error_s=mark["injection_s"] - mark["scheduled_injection_s"])
            previous_signal = mark["injection_s"]
        else:
            online = read_json(meta / "online" / f"{k}.json")
            match = online["online_match"]
        ack = None
        if kill:
            sup = read_json(meta / "kill" / f"event-{k}.json")
            ack = sup["recovery_elapsed_s"]
            local = drains[k][str(clock)]
            # Split the original detect_s span. The later abort_s is registry retirement.
            split = dict(spans)
            split.pop("detect_s")
            split.update(notify_to_abort_s=local["abort_start_s"]-local["notified_s"],
                         rccl_abort_s=local["abort_end_s"]-local["abort_start_s"],
                         abort_to_shutdown_s=local["shutdown_start_s"]-local["abort_end_s"],
                         shutdown_s=local["shutdown_end_s"]-local["shutdown_start_s"],
                         device_drain_s=local["drained_s"]-local["shutdown_end_s"],
                         drain_to_decision_s=phases[k]["timings_ns"]["decision_start_ns"]/1e9-local["drained_s"])
            # Per-host monotonic clocks are shared by the local supervisor and workers.
            delays = {r: d["notified_s"]-sup["signal_s"] for r, d in drains[k].items()
                      if int(r) // 8 == sup["target"] // 8}
            _check(all(t >= 0 for t in delays.values()), "notification predates signal on target host")
            timing["kill"] = dict(supervisor=sup, drain_by_rank=drains[k], timings_ns=phases[k]["timings_ns"],
                                  signal_to_notification_local_s=delays,
                                  receipt_phases_s=split, receipt_to_commit_s=wall,
                                  signal_to_reaped_s=sup["reaped_s"]-sup["signal_s"],
                                  notification_plus_ack_s=ack-wall,
                                  receipt_to_first_steady_s=steps[3]["end_s"]-local["notified_s"])
        summary["faults"].append(dict(
            plan, iteration=begin, injection_s=mark["injection_s"], reference_step_s=mark["reference_step_s"],
            actual_offset_s=mark["actual_offset_s"], prefix_microbatches=mark["prefix_microbatches"],
            exit_ready_s=mark["exit_ready_s"], online=online, online_match=match, **timing,
            mtti_s=table["mtti_s"], phases=spans, wall_minus_phase_sum_s=wall - sum(spans.values()),
            donor_ranks=sorted(donors), donor_wait_by_rank_s=observed,
            donor_grad_wait_s=max(observed.values(), default=None), recovery_peak=memory(begin, begin+1),
            aftershock_peak=memory(begin+1, begin+3), steady_peak=memory(begin+3, end),
            **contamination(begin, end), **_cost(steps, wall, gbs, idle, timed=timed, kill_ack=ack)))
    _check(len(commits) == len(summary["steps"]) and len(marks) == len(table["events"]), "unexpected commits or faults")
    if table.get("allow_node0_idle") and 0 not in active:
        control = read_json(meta / "control_plane.json")
        parked = next(e["fault_index"] for e in table["events"] if 0 in e["idle_ranks"])
        _check(control["status"] == "ok" and control["rank"] == 0 and control["pid"] > 0
               and control["parked_after_fault"] == parked and control["coordinator"] == clock
               and control["completed_faults"] == len(table["events"]), "rank 0 control plane did not survive")
        summary["control_plane"] = control
    summary["failed_fault_index"] = None

def validate(report: dict) -> None:
    prefix = 6 if report.get("model") in DENSE_GPT else T0
    """Raise on an incomplete chain or an inconsistent physical layout, timing, loss or sample credit."""
    _check(report["status"] == "ok" and report["failed_fault_index"] is None,
           f"chain stopped at {report.get('failed_fault_index')}: {report.get('failure_reason')}")
    gbs, steps, faults = report["gbs"], report["steps"], report["faults"]
    capacity = report["capacity_bytes"]
    active = set(range(report["world_size"]))
    layout = report["initial_layout"]
    layers = layout["replicas"][0]["stages"][-1]["layers"][1]
    _check(report["schema_version"] == 1 and report["clock_id"] and report["clock_rank"] in active
           and report["sequence_id"] and report["mtti_s"] > 0 and report["budget_gib"] > 0
           and len(faults) == report["planned_faults"] > 0 and len(report["cache_sha256"]) == 64
           and _ranks(layout, gbs, layers) == active and set(capacity) == set(map(str, active)), "bad chain identity")
    if gbs != GBS:
        _check(report["padded_vocab_size"] == vocabulary(report["model"]) and report["sample_cycle"] == COUNT
               and report["rank_mapping"] == rank_mapping(layout, report["world_size"]),
               "invalid initial placement or sample contract")
    _check(report["total_samples"] == gbs * len(steps) and
           report["total_wall_s"] == steps[-1]["end_s"] - steps[0]["start_s"], "invalid totals")
    for i, step in enumerate(steps, 1):
        losses = step["loss_by_rank"]
        _check(step["iteration"] == i and step["sample_start"] == (i - 1) * gbs and step["samples"] == gbs
               and (gbs == GBS or step["cache_start"] == step["sample_start"] % COUNT)
               and step["batch_verified"] and len(step["batch_sha256"]) == 64
               and step["loss"] == losses[str(step["loss_rank"])] and all(map(math.isfinite, losses.values()))
               and step["loss_agrees"] == (len(set(losses.values())) == 1)
               and (i == 1 or steps[i-2]["end_s"] == step["start_s"]) and step["duration_s"] > 0
               and math.isclose(step["end_s"] - step["start_s"], step["duration_s"], abs_tol=1e-6),
               f"bad clock, samples or loss at step {i}")

    def check_peak(peak):
        by_rank = peak["by_rank"]
        _check(set(by_rank) == set(map(str, active)) and _maxima(by_rank) == peak
               and all(v["reserved_bytes"] <= capacity[r] for r, v in by_rank.items()), "missing or bad rank peak")

    timed = "interval_s" in report
    _check(report["t0"]["batch_verified"] and report["t0"]["windows"] == _windows(steps[:prefix], gbs)
           and (faults[0]["iteration"] > prefix if timed else faults[0]["iteration"] == prefix+1), "invalid t0")
    check_peak(report["t0"]["peak"])
    alive = active.copy()
    stream = None
    kill = report.get("fault_injection", {}).get("mid_collective_kill", False)
    if kill:
        _check(not timed and report.get("fault_stream_version") == 2
               and (report["world_size"], report["sequence_id"], len(faults))
               in ((16, "smoke", 1), (64, "A-11-w64", 3)), "summary differs from the registered kill stream")
    burst = report.get("fault_stream_version") in (3, 5)
    if burst:
        stream = registered_burst(report)["events"]
        _check(not timed and len(faults) == 1, "wrong burst contract")
    elif report.get("fault_stream_version") == 2:
        path = V2 / (report["sequence_id"] + ".json")
        stream = read_sequence(path)["events"]
        if kill:
            stream = stream[:len(faults)]
        _check(len(stream) == len(faults) and hashlib.sha256(path.read_bytes()).hexdigest() == report["sequence_sha256"],
               "wrong frozen stream")
    for k, event in enumerate(faults, 1):
        if stream:
            resolved = resolve_event(stream[k-1], active, alive, report["world_size"], burst=burst)
            _check(all(event[key] == value for key, value in resolved.items())
                   and event["dp"] == len(event["layout"]["replicas"])
                   and not event["zero_copies"] and event["min_copies"] >= 1,
                   f"bad stream mapping or state coverage at fault {k}")
        failed = set(event["failed_ranks"])
        victims = failed & active
        idle = not victims
        _check(event["fault_index"] == k and failed and failed <= alive and len(failed) == len(event["failed_ranks"])
               and event["positions"] == [dict(node_index=r//8, local_gpu=r%8) for r in event["failed_ranks"]]
               and event["status"] == ("idle_only" if idle else "selected")
               and event["active_victims"] == sorted(victims) and event["idle_victims"] == sorted(failed - victims),
               f"invalid physical victims at fault {k}")
        alive -= failed
        target = _ranks(event["layout"], gbs, layers)
        if gbs != GBS:
            _check(event["rank_mapping"] == rank_mapping(event["layout"], report["world_size"]),
                   f"invalid rank mapping at fault {k}")
        margin = report.get("recovery_margin_bytes", 0)
        external = report.get("recovery_external_bytes", 0)
        _check(margin >= 0 and external >= 0
               and 0 < event["predicted_recovery_peak_bytes"] <= min(capacity.values()) - margin - external
               and event["headroom_gib"] >= 1,
               f"failure of launch memory gate at fault {k}")
        _check(target <= active & alive and event["active_ranks"] == sorted(target)
               and event["idle_ranks"] == sorted(alive - target) and event["strategy"]
               and event["cumulative_lost"] == report["world_size"] - len(alive)
               and math.isclose(event["lost_fraction"], event["cumulative_lost"]/report["world_size"])
               and report["clock_rank"] in target and event["mtti_s"] == report["mtti_s"]
               and event["predicted_step_s"] > 0 and math.isclose(event["Q"]*event["predicted_step_s"], gbs),
               f"bad T3 path at fault {k}")
        previous_active, active = active, target
        online = event["online"]
        if timed:
            origin = steps[prefix-1]["end_s"]
            previous_signal = origin if k == 1 else faults[k-2]["injection_s"]
            signal, due = event["injection_s"], event["scheduled_injection_s"]
            _check(report["interval_s"] == 600 and online is None and event["online_match"] is None
                   and math.isclose(due, origin + k * report["interval_s"], abs_tol=1e-6, rel_tol=0)
                   and signal >= due - 1e-6 and event["actual_interval_s"] == signal - previous_signal
                   and event["injection_error_s"] == signal - due and (k < len(faults) or event["extra_steps"] == 0),
                   f"invalid timed schedule at fault {k}")
        else:
            _check(online["executed_layout"] == event["layout"] and online["status"]
                   and online["online_match"] == event["online_match"] == (online["online_layout"] == event["layout"])
                   and online["online_elapsed_s"] >= 0, f"invalid online comparison at fault {k}")
        for name in ("recovery_peak", "aftershock_peak", "steady_peak"):
            check_peak(event[name])
        start = event["iteration"] - 1
        end = faults[k]["iteration"] - 1 if k < len(faults) else len(steps)
        window = steps[start:end]
        first = window[0]
        previous = report["t0"]["windows"]["from_4"]["median_s"] if k == 1 else faults[k-2]["observed_step_s"]
        _check(math.isclose(event["reference_step_s"], previous, abs_tol=1e-6)
               and first["start_s"] <= event["injection_s"] <= first["end_s"] and 0 <= event["offset"] < 1
               and event["actual_offset_s"] >= 0 and event["reference_step_s"] > 0
               and (event["prefix_microbatches"] == 0 if idle or kill else event["prefix_microbatches"] > 0)
               and event["exit_ready_s"] >= event["injection_s"],
               f"invalid injection timestamp at fault {k}")
        wall = 0. if idle else first["end_s"] - event["injection_s"]
        if kill:
            _check(not idle, "cannot kill idle rank")
            _check_kill(report, event, previous_active, window)
        ack = event["kill"]["supervisor"]["recovery_elapsed_s"] if kill else None
        derived = _cost(window, wall, gbs, idle, timed=timed, kill_ack=ack)
        _check(all(event[key] == value for key, value in derived.items()), f"bad recovery loss or windows at fault {k}")
        phases, waits = event["phases"], event["donor_wait_by_rank_s"]
        _check(all(0 <= phases[p] <= wall + 1e-6 for p in PHASES)
               and event["wall_minus_phase_sum_s"] == wall - sum(phases.values())
               and set(map(int, waits)) == set(event["donor_ranks"]) <= active
               and all(t >= 0 for t in waits.values()) and event["donor_grad_wait_s"] == max(waits.values(), default=None),
               f"bad recovery spans at fault {k}")


def _build(run, table, failure=None):
    initial = table["initial_layout"]
    world = sum(len(s["ranks"]) for r in initial["replicas"] for s in r["stages"])
    report = dict(schema_version=1, system="soft", world_size=world, initial_layout=initial, gbs=table["gbs"],
                  model=table["model"], sequence_id=table["sequence_id"], budget_gib=table["budget_gib"],
                  fault_injection=dict(active="timer_signal_then_communication_safe_point_exit",
                                       idle_only="timer_signal_only", mid_collective_kill=False,
                                       synthetic=table["model"] == "synthetic"),
                  mtti_s=table["mtti_s"], calibration_digest=table.get("calibration_digest"),
                  sequence_sha256=table.get("sequence_sha256"), planned_faults=len(table["events"]),
                  status="ok", failed_fault_index=None, errors=[], steps=[], faults=[])
    if table.get("kill_windows"):
        report["fault_injection"] = dict(active="supervised_sigkill", mid_collective_kill=True,
                                         synthetic=False, backend="torchrun", supervision="one_child_per_rank",
                                         injection_clock="survivor_notification", deadlines_clock="target_supervisor",
                                         offset_used=False, prefix_microbatches_known=False)
    provenance = run / "provenance.json"
    if provenance.is_file():
        location = read_json(provenance).get("placement")
        if location:
            report["placement"] = location
    if table.get("fault_stream_version") in (2, 3, 5):
        report["fault_stream_version"] = table["fault_stream_version"]
    if table.get("memory_feasible_events"):
        report.update(memory_feasible=True, memory_feasible_events=table["memory_feasible_events"],
                      original_table_digest=table["original_table_digest"])
    if table["gbs"] != GBS:
        report.update(padded_vocab_size=table.get("padded_vocab_size"), rank_mapping=table.get("rank_mapping"),
                      sample_cycle=COUNT)
    if "recovery_margin_bytes" in table:
        report["recovery_margin_bytes"] = table["recovery_margin_bytes"]
        if "recovery_external_bytes" in table:
            report["recovery_profile"] = table.get("recovery_profile")
            report["recovery_external_bytes"] = table["recovery_external_bytes"]
            report["recovery_limit_bytes"] = table["recovery_limit_bytes"]
    if "interval_s" in table:
        report["interval_s"] = table["interval_s"]
    try:
        _measure(report, run, table, report["errors"])
    except (OSError, ValueError, ArithmeticError, TypeError, KeyError, IndexError) as error:
        failure = f"{failure or ''} {type(error).__name__}: {error}".strip()
    if report["errors"]:
        causes = defaultdict(list)
        for row in report["errors"]:
            cause = f"{row.get('error_type', 'error')}: {row.get('message', '')}"
            causes[cause].append(row["rank"])
        details = [f"ranks {','.join(map(str, sorted(ranks)))} {cause}" for cause, ranks in causes.items()]
        if failure:
            details.append(str(failure))
        failure = " | ".join(details)
    steps = report["steps"]
    report.update(total_samples=sum(s["samples"] for s in steps),
                  total_wall_s=steps[-1]["end_s"] - steps[0]["start_s"] if steps else None)
    if not failure:
        try:
            validate(report)
        except (ValueError, ArithmeticError, TypeError, KeyError, IndexError) as error:
            failure = f"{type(error).__name__}: {error}"
    if failure:
        oom = "out of memory" in str(failure).lower() or any(e.get("status") == "oom" for e in report["errors"])
        report.update(status="oom" if oom else "failed", failure_reason=str(failure))
    return report


def aggregate(run: Path, table: dict, failure: str | None = None) -> dict:
    """Preserve the raw evidence and publish a failure summary even after a partial launch."""
    run = Path(run)
    meta = run / "measurements"
    meta.mkdir(exist_ok=True, parents=True)
    write_json(meta / "decision_table.json", table)
    try:
        with (meta / "events.jsonl").open("wb") as dst:
            for path in sorted(run.glob("attempts/*/events/rank-*.jsonl")):
                with path.open("rb") as src:
                    shutil.copyfileobj(src, dst)
        for path in [run / "shared_samples.json", *sorted(run.glob("online/*.json"))]:
            dest = meta / path.relative_to(run)
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(path, dest)
    except OSError as exc:
        failure = f"{failure or ''} {exc}".strip()
    report = _build(run, table, failure)
    write_json(run / "chain_summary.json", report, fsync=True)
    return report


def verify(run: Path) -> dict:
    """Verify portable numeric fields and recompute the SOFT report from per-rank records."""
    report = read_json(run / "chain_summary.json")
    validate(report)
    if report["system"] == "soft":
        table = read_json(run / "measurements/decision_table.json")
        rebuilt = _build(run, table)
        # Early v1 summaries used the same injection protocol but omitted its label.
        report.setdefault("fault_injection", rebuilt["fault_injection"])
        # Older archives have only the raw HBM samples. Enrich in memory without rewriting them.
        fields = ("contaminated", "contaminated_nodes", "max_outside_allocator_bytes")
        if not any(key in fault for fault in report["faults"] for key in fields):
            for fault, actual in zip(report["faults"], rebuilt["faults"]):
                fault.update({key: actual[key] for key in fields})
        _check(rebuilt == report, "summary differs from per-rank events")
    return report



def synthetic(run: Path, *, timed: bool = False) -> dict:
    """Exercise two consecutive reconfigurations with artificial timing and hash witnesses only."""
    run.mkdir(parents=True, exist_ok=False)
    records = run / "attempts/0/events"
    records.mkdir(parents=True)

    def layout(width):
        return dict(version=2, replicas=[
            dict(replica_id=d, num_microbatches=128, stages=[
                dict(layers=[4*p, 4*p+4], tp_size=n, ranks=list(range(8*d+4*p, 8*d+4*p+n)))
                for p, n in enumerate([4 if d == 0 else width, 4])]) for d in (0, 1)])

    table = dict(model="synthetic", initial_layout=layout(4), sequence_id="CPU-2", mtti_s=600, budget_gib=30.6,
                 gbs=256, events=[], padded_vocab_size=VOCAB, rank_mapping=rank_mapping(layout(4), 16))
    placement = table["rank_mapping"]
    rows, batches = defaultdict(list), []

    def emit(r, event, **fields):
        rows[r].append(dict(event=event, rank=r, clock_id=f"synthetic-{r}", attempt=0, **fields))

    alive = set(range(16))
    active = alive.copy()
    for r in active:
        emit(r, "runtime", memory_bytes=64*2**30)
    start = 10.
    emit(0, "chain_t0_verified", steps=T0, samples=T0 * 256)
    times = [6., 4., 3.] + [2.]*17 + [7., 2.5, 2.1] + [2.]*3 + [8., 2., 2., 2.16] + [2.]*5
    first, second = 21, 27
    if timed:
        table["interval_s"] = 600
        origin = start + sum(times[:T0])
        times[26:26] = [2.]*291 + [.5]
        times[20:20] = [2.]*299 + [1.625]
        first, second = first + 300, second + 300 + 292
    for i, duration in enumerate(times, 1):
        recovery = i in (first, second)
        if recovery:
            k, victim, new = (1, 11, layout(2)) if i == first else (2, 9, layout(1))
            alive.remove(victim)
            active = _ranks(new, 256, 8)
            placement = rank_mapping(new, 16)
            table["events"].append(dict(fault_index=k, offset=.25, kind="single_gpu", failed_ranks=[victim],
                positions=[dict(node_index=1, local_gpu=victim-8)], active_victims=[victim], idle_victims=[],
                cumulative_lost=k, lost_fraction=k/16, status="selected", active_ranks=sorted(active),
                idle_ranks=sorted(alive - active), predicted_recovery_peak_bytes=400, headroom_gib=15.,
                strategy="reconfigure", Q=128, predicted_step_s=2., layout=new, rank_mapping=placement))
            emit(0, "chain_fault", fault_index=k, iteration=i, injection_s=start+.5, requested_offset=.25,
                 reference_step_s=2.,
                 actual_offset_s=.5, prefix_microbatches=1, exit_ready_s=start+.55,
                 **({"scheduled_injection_s": origin + 600*k} if timed else {}))
            emit(0, "chain_recovery", fault_index=k, **dict.fromkeys(PHASES, .2))
            emit(1, "recovery_diagnostic_span", iteration=i, name="donor_grad_sync", gpu_wait_ms=100.)
            if not timed:
                write_json(run / f"online/{k}.json", dict(online_match=k == 1, executed_layout=new, status="selected",
                           online_layout=new if k == 1 else layout(2), online_elapsed_s=.01))
        batch = [[j, 2048, digest(j)] for j in range((i-1)*256, i*256)]
        batches.extend((digest(batch[:128]), digest(batch[128:])))
        for r in active:
            emit(r, "commit", iteration=i, loss=1/i if r in (4, 12) else None,
                 interval_start_s=start, interval_end_s=start+duration, commit_interval_s=duration,
                 peak_allocated_bytes=100+r+(50 if recovery else 0), peak_reserved_bytes=200+r,
                 skipped=False, recovery=recovery, consumed_samples=i*256, donor=recovery and r == 1,
                 padded_vocab_size=VOCAB, rank_location=placement[r],
                 samples=batch[:128] if r == 0 else batch[128:] if r == 8 else [])
        start += duration
    write_json(run / "shared_samples.json", dict(cache_sha256=digest("synthetic"), batch_sha256=batches))
    for r, events in rows.items():
        (records / f"rank-{r}.jsonl").write_text("".join(json.dumps(row)+"\n" for row in events), encoding="utf-8")
    aggregate(run, table)
    return verify(run)


def main() -> None:
    """Run the CPU-only smoke test or validate a returned chain directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("run", type=Path, nargs="?")
    args = parser.parse_args()
    if args.self_test:
        if args.run:
            report = synthetic(args.run)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                report = synthetic(Path(tmp) / "fixture")
    elif args.run:
        report = verify(args.run)
    else:
        parser.error("provide RUN or --self-test")
    if "fault_injection" in report:
        print("fault_injection", json.dumps(report["fault_injection"], sort_keys=True))
    print(report["sequence_id"], report["status"], "steps", len(report["steps"]), "faults",
          len(report["faults"]), "online mismatches",
          [e["fault_index"] for e in report["faults"] if e["online_match"] is False])


if __name__ == "__main__":
    main()
