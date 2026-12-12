"""Print per-rank, same-clock recovery intervals (seconds) for an evaluation run."""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean


def rank_path(records, iteration, steady):
    """Partition one active rank's fault-to-commit interval without counting overlap twice."""
    if len({r["clock_id"] for r in records}) != 1:
        raise ValueError("mixed rank-local clocks")

    def one(name, step):
        rows = [r for r in records if r["event"] == name and r.get("iteration") == step]
        if len(rows) != 1:
            raise ValueError(f"expected one {name} at {step}, found {len(rows)}")
        return rows[0]

    def time_of(name, step):
        return one(name, step)["monotonic_ns"]

    fault = time_of("fault_start", iteration)
    setup = time_of("recovery_setup_start", iteration)
    groups = time_of("training_groups_end", iteration)
    finish = time_of("recovery_setup_end", iteration)
    step = time_of("step_start", iteration + 1)
    end = time_of("step_end", iteration + 1)
    commit = one("commit", iteration + 1)
    if not fault <= setup <= groups <= finish <= step <= end <= commit["monotonic_ns"]:
        raise ValueError("unordered recovery boundaries")
    transfers = sorted(
        (r["monotonic_ns"] - round(r["duration_s"] * 1e9), r["monotonic_ns"])
        for r in records if r["event"] == "transfer_end" and r["iteration"] == iteration and r.get("local_work", True)
    )
    if any(start < groups or stop < start or finish < stop for start, stop in transfers):
        raise ValueError("transfer straddles setup phase boundaries")
    cursor = groups
    busy = 0
    for start, stop in transfers:
        busy += max(0, stop - max(start, cursor))
        cursor = max(cursor, stop)
    first = transfers[0][0] if transfers else None
    spans = dict(
        detect=setup - fault, setup_to_groups=groups - setup,
        before_transfer=first - groups if transfers else None,
        transfer=busy, between_transfers=cursor - first - busy if transfers else None,
        after_transfer=finish - cursor if transfers else None,
        no_transfer_setup=0 if transfers else finish - groups,
        setup_to_step=step - finish, step=end - step, post_step=commit["monotonic_ns"] - end,
    )
    wall = commit["monotonic_ns"] - fault
    if sum(x for x in spans.values() if x is not None) != wall:
        raise ValueError("local phases do not close")
    spans["wall"] = wall
    result = {key: None if value is None else value / 1e9 for key, value in spans.items()}
    valid_commits = [r for r in records if r["event"] == "recovery_commit" and r.get("iteration") == iteration + 1]
    if len(valid_commits) > 1:
        raise ValueError("ambiguous recovery_commit")
    if valid_commits:
        gap = valid_commits[0]["monotonic_ns"] - commit["monotonic_ns"]
        if gap < 0:
            raise ValueError("recovery_commit precedes commit")
        result["commit_validation"] = gap / 1e9
        result["fault_to_recovery_commit"] = (wall + gap) / 1e9
    else:
        result.update(commit_validation=None, fault_to_recovery_commit=None)
    post = [time_of("commit", i) - time_of("step_end", i) for i in steady]
    recovery_followup = [r for r in records if r["event"] == "commit" and r["iteration"] == iteration + 2]
    result.update(steady_post_step=mean(post) / 1e9, transfer_calls=len(transfers),
                  peak_recovery_commit=commit.get("peak_allocated_bytes"),
                  peak_next_commit=recovery_followup[0].get("peak_allocated_bytes") if recovery_followup else None)
    observed = [r for r in records if r["event"] == "recovery_diagnostic_span" and r["iteration"] == iteration + 1]
    def covered(names, begin, end_ns):
        intervals = sorted((max(begin, r["start_ns"]), min(end_ns, r["end_ns"])) for r in observed
                           if r["name"] in names and r["end_ns"] > begin and r["start_ns"] < end_ns)
        until = begin
        total = 0
        for lo, hi in intervals:
            total += max(0, hi - max(until, lo))
            until = max(until, hi)
        return total / 1e9 if intervals else None

    gap_end = first if first is not None else finish
    for name in ("report", "coverage", "preconnect"):
        result["observed_" + name] = covered([name], groups, gap_end)
    result["observed_prepare_components_union"] = covered(["report", "coverage", "preconnect"], groups, gap_end)
    result["observed_device_tail"] = covered(["device_tail_before_step_end"], step, end)
    for name in ("restore_data_path", "training_log"):
        result["observed_" + name] = covered([name], end, commit["monotonic_ns"])
    return result


def report(path, attempt, iteration, steady):
    ranks = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event["attempt"] == attempt:
            ranks[event["rank"]].append(event)
    roles = {}
    measured = path.with_name("measurements.json")
    if measured.exists():
        native = json.loads(measured.read_text(encoding="utf-8")).get("native", {}).get("events", [])
        for row in native:
            if row.get("iteration") == iteration and row["event"] == "recovery_step_done":
                roles[row["observer_rank"]] = row.get("role")
    out = csv.DictWriter(sys.stdout, fieldnames=[])
    for rank, events in sorted(ranks.items()):
        # Failed and inactive ranks have no recovery step commit. Report omissions to stderr.
        if not any(r["event"] == "commit" and r.get("iteration") == iteration + 1 for r in events):
            print(f"rank {rank}: no recovery-step commit", file=sys.stderr)
            continue
        try:
            row = dict(rank=rank, role=roles.get(rank), **rank_path(events, iteration, steady))
        except ValueError as exc:
            raise ValueError(f"rank {rank}: {exc}") from exc
        if not out.fieldnames:
            out.fieldnames = list(row)
            out.writeheader()
        out.writerow(row)
    if not out.fieldnames:
        raise ValueError("no active ranks at selected attempt and fault iteration")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path, help="measurements/events.jsonl for one run")
    parser.add_argument("--attempt", type=int, default=0)
    parser.add_argument("--fault-iteration", type=int, default=2)
    parser.add_argument("--steady", type=int, nargs="+", default=[5, 6, 7])
    options = parser.parse_args()
    report(options.events, options.attempt, options.fault_iteration, options.steady)
