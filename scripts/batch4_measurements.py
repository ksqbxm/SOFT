"""Validate the two ends of each preconnection and summarize per-worker diagnostics."""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def commit_breakdown(rows, iteration):
    """Partition step_end to commit per rank on one monotonic clock."""
    phases = defaultdict(dict)
    nested = defaultdict(list)
    for row in rows:
        if row.get("iteration") != iteration:
            continue
        rank, event = row["rank"], row["event"]
        if event in ("step_end", "commit"):
            phases[rank][event] = row["monotonic_ns"]
        if event == "recovery_diagnostic_span":
            name = row["name"]
            if name in ("restore_data_path", "training_log"):
                phases[rank][name] = (row["start_ns"], row["end_ns"])
            elif name.startswith("log."):
                nested[rank].append(row)
    out = {}
    for rank, values in phases.items():
        if not {"step_end", "training_log", "commit"} <= values.keys():
            continue
        start = values["step_end"]
        rs, re = values.get("restore_data_path", (start, start))
        ls, le = values["training_log"]
        end = values["commit"]
        if not start <= rs <= re <= ls <= le <= end:
            raise ValueError("non-monotonic restore/log/commit evidence")
        # Sum only the outermost measured calls. Keep inclusive child costs separate.
        covered = 0
        until = ls
        inclusive = defaultdict(float)
        for child in sorted(nested[rank], key=lambda r: r["start_ns"]):
            a, b = child["start_ns"], child["end_ns"]
            if not ls <= a <= b <= le:
                raise ValueError("diagnostic span outside training_log")
            inclusive[child["name"]] += (b - a) / 1e9
            covered += max(0, b - max(until, a))
            until = max(until, b)
        out[rank] = dict(total_s=(end-start)/1e9, before_restore_s=(rs-start)/1e9,
                         restore_s=(re-rs)/1e9, restore_end_to_log_s=(ls-re)/1e9,
                         training_log_s=(le-ls)/1e9, after_log_s=(end-le)/1e9,
                         log_children_inclusive_s=dict(inclusive), log_union_s=covered/1e9,
                         log_unattributed_s=(le-ls-covered)/1e9)
    return out


def summarize(rows, iteration):
    """Measure the cross-host envelope on wall clocks and local work on monotonic clocks."""
    step = iteration + 1
    groups, launches, finishes, faults = {}, {}, {}, {}
    memory = defaultdict(dict)
    expected, counts = {}, defaultdict(int)
    edges = defaultdict(dict)
    spans = defaultdict(dict)
    for r in rows:
        name, rank = r["event"], r["rank"]
        if r.get("iteration") == iteration:
            if name == "training_groups_end":
                groups[rank] = r["wall_ns"]
            if name == "fault_start":
                faults[rank] = r["wall_ns"]
            if name == "transfer_end" and r.get("local_work", True):
                start = r.get("launch_wall_ns", r["wall_ns"] - round(1e9 * r["duration_s"]))
                launches[rank] = min(start, launches.get(rank, start))
                finishes[rank] = min(r["wall_ns"], finishes.get(rank, r["wall_ns"]))
        if r.get("iteration") != step:
            continue
        if name == "recovery_ddp_memory":
            memory[rank][r["phase"]] = {k: r[k] for k in ("allocated", "reserved", "ddp1_grad_bytes", "ddp1_live_bytes")}
        if name == "recovery_diagnostic_span" and r["name"] in ("preconnect", "report", "coverage"):
            duration = (r["end_ns"] - r["start_ns"]) / 1e9
            spans[rank][r["name"]] = spans[rank].get(r["name"], 0.0) + duration
        if name == "preconnect_plan":
            expected[rank] = r["edge_count"]
        if name == "preconnect_edge":
            counts[rank] += 1
            edge = r["source"], r["target"]
            if rank not in edge or rank in edges[edge] or r["end_ns"] < r["start_ns"]:
                raise ValueError("invalid or duplicate edge observation")
            edges[edge][rank] = r

    if expected and (set(expected) != set(groups) or any(counts[k] != v for k, v in expected.items())):
        raise ValueError("preconnection plan incomplete")
    if not groups or not finishes or not set(finishes) <= groups.keys():
        raise ValueError("missing group or transfer timestamps")
    if set(groups) - faults.keys():
        raise ValueError("missing fault markers")
    last = max(groups, key=groups.get)
    first = min(finishes, key=finishes.get)
    start = min(launches, key=launches.get)
    busy = defaultdict(set)
    records = []
    by_round = defaultdict(list)
    for edge, ends in sorted(edges.items()):
        if set(ends) != set(edge) or len({r["round"] for r in ends.values()}) != 1:
            raise ValueError("preconnection endpoints disagree")
        number = ends[edge[0]]["round"]
        if busy[number].intersection(edge):
            raise ValueError("rank used twice in one round")
        busy[number].update(edge)
        by_round[number].extend(ends.values())
        records.append(dict(round=number, source=edge[0], target=edge[1], observations=ends))
    rounds = []
    for number, observations in sorted(by_round.items()):
        begin = min(item["start_wall_ns"] for item in observations)
        durations = [item["end_ns"] - item["start_ns"] for item in observations]
        end = max(item["start_wall_ns"] + dt for item, dt in zip(observations, durations))
        rounds.append(dict(round=number, pairs=len(observations) // 2, start_wall_ns=begin,
                           wall_span_s=(end - begin) / 1e9, slowest_endpoint_s=max(durations) / 1e9))
    times = [faults[r] for r in groups]
    return dict(fault_iteration=iteration, group_ranks=len(groups), last_group_rank=last,
                first_launch_rank=start, first_completion_rank=first,
                fault_start_spread_s=(max(times)-min(times))/1e9,
                groups_to_first_launch_s=(launches[start]-groups[last])/1e9,
                groups_to_first_completion_s=(finishes[first]-groups[last])/1e9,
                plan_verified=bool(expected), local_phase_s=spans, rounds=rounds,
                observed_edges=records, memory=memory, commit_breakdown=commit_breakdown(rows, step))


def from_run(run):
    rows = [json.loads(line) for line in (run / "measurements/events.jsonl").read_text().splitlines()]
    faults = {(r["attempt"], r["iteration"]) for r in rows if r["event"] == "fault_start"}
    if not faults:
        raise ValueError("expected a fault run")
    output = []
    for attempt, iteration in sorted(faults):
        report = summarize([r for r in rows if r["attempt"] == attempt], iteration)
        output.append(dict(attempt=attempt, **report))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(from_run(args.run), indent=2))
