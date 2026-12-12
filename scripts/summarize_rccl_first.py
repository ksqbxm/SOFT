"""Pair native RCCL intervals on one host with one diagnostic worker's step clock."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

OPS = {"ncclAllReduce", "ncclReduceScatter", "ncclAllGather", "ncclBroadcast", "ncclReduce", "ncclSend", "ncclRecv"}
INITS = {"ncclCommInitRank", "ncclCommInitRankConfig", "ncclCommInitRankScalable"}
GROUP_START, GROUP_END = "ncclGroupStart", "ncclGroupEnd"
API = OPS | INITS | {GROUP_START, GROUP_END}


def native_calls(lines, pid):
    # bpftrace merges per-CPU buffers; a thread may migrate between probes.
    records = []
    for line in lines:
        parts = line.split()
        if parts and parts[0] in ("begin", "end") and int(parts[2]) == pid:
            records.append(parts)
    stacks = defaultdict(list)
    calls = []
    for boundary, stamp, _, thread, name, *args in sorted(records, key=lambda row: int(row[1])):
        stack = stacks[thread]
        if boundary == "begin":
            parent = next((record for record in reversed(stack) if record["name"] in API), None)
            record = dict(start_ns=int(stamp), thread=thread, name=name, comm=args[0],
                          parent=parent, count=int(args[1]) if len(args) >= 3 else None,
                          dtype=int(args[2]) if len(args) >= 3 else None)
            stack.append(record)
            calls.append(record)
        else:
            if not stack or stack[-1]["name"] != name:
                raise ValueError(f"unpaired symbol on thread {thread}: {name}")
            record = stack.pop()
            record["end_ns"] = int(stamp)
            if name in INITS:
                record["comm"] = args[0] if len(args) == 2 and args[1] == "0" else "0"
    if any(stacks.values()):
        raise ValueError("incomplete native trace")
    return calls


def annotate(calls):
    # A public init wrapper can call another public init variant. Only the
    # outermost successful return publishes the pointer for this lifecycle.
    publications = defaultdict(list)
    for c in calls:
        parent = c["parent"]
        if c["name"] in INITS and int(c["comm"], 0) and (not parent or parent["name"] not in INITS):
            publications[c["comm"]].append(c["end_ns"])
    counts = defaultdict(int)
    signature_counts = defaultdict(int)
    queues = {}
    depth = defaultdict(int)
    for c in calls:
        name, tid = c["name"], c["thread"]
        if name == GROUP_START:
            if depth[tid] == 0:
                queues[tid] = []
            depth[tid] += 1
        elif name in OPS:
            comm = c["comm"]
            if int(comm, 0):
                epoch = max((end for end in publications[comm] if end <= c["start_ns"]), default=None)
                identity = (comm, epoch)
                counts[identity] += 1
                signature = (identity, name, c["dtype"], c["count"])
                signature_counts[signature] += 1
                c.update(init_return_ns=epoch, observed_ordinal=counts[identity],
                         same_operation_ordinal=(signature_counts[signature] if c["count"] is not None else None))
            if depth[tid]:
                queues[tid].append(c)
        elif name == GROUP_END:
            if depth[tid] == 0:
                raise ValueError(f"group end without start on thread {tid}")
            depth[tid] -= 1
            if depth[tid] == 0:
                c["queued"] = queues.pop(tid)
    if any(depth.values()):
        raise ValueError("incomplete native group")


def collective(c):
    return dict(op=c["name"], comm=c["comm"], thread=c["thread"], start_ns=c["start_ns"],
                end_ns=c["end_ns"], count=c["count"], dtype=c["dtype"],
                observed_ordinal=c.get("observed_ordinal"), init_return_ns=c.get("init_return_ns"),
                first_after_observed_init=(c["observed_ordinal"] == 1 if c.get("init_return_ns") is not None else None),
                same_operation_ordinal=c.get("same_operation_ordinal"))


def duration(intervals):
    total = 0
    last = -1
    for start, end in sorted(intervals):
        total += max(0, end - max(start, last))
        last = max(last, end)
    return total / 1e9


def summarize(events, native):
    pid, = {int(e["clock_id"].rsplit(":", 1)[1]) for e in events}
    calls = native_calls(native, pid)
    if not calls:
        raise ValueError("no matching native events for this worker PID")
    annotate(calls)
    output = []
    for start in (e for e in events if e["event"] == "step_start"):
        ends = [e for e in events if e["event"] == "step_end" and e["iteration"] == start["iteration"]]
        if not ends:
            continue
        end, = ends
        a, b = start["monotonic_ns"], end["monotonic_ns"]
        overlaps = [c for c in calls if c["start_ns"] < b and c["end_ns"] > a]
        nested, details, inits = [], [], []
        for c in overlaps:
            name, parent = c["name"], c["parent"]
            if name in INITS:
                inits.append(dict(name=name, comm=c["comm"], start_ns=c["start_ns"], end_ns=c["end_ns"],
                                  thread=c["thread"]))
            if name in OPS or name in (GROUP_START, GROUP_END):
                continue
            frames = []
            enclosing_init = parent if parent and parent["name"] in INITS else None
            while parent and parent["name"] in INITS:
                parent = parent["parent"]
            if parent and parent["name"] in OPS:
                frames = [parent]
            elif parent and parent["name"] == GROUP_END:
                frames = parent.get("queued", [])
            if frames:
                nested.append((max(a, c["start_ns"]), min(b, c["end_ns"])))
            details.append(dict(name=name, start_ns=c["start_ns"], end_ns=c["end_ns"], thread=c["thread"],
                                parent_collective=collective(frames[0]) if len(frames) == 1 else None,
                                enclosing_init_comm=enclosing_init["comm"] if enclosing_init else None,
                                queued_collectives=[collective(frame) for frame in frames] if len(frames) > 1 else []))
        output.append(dict(iteration=start["iteration"], step_s=(b-a)/1e9,
                           observed_nested_native_host_s=duration(nested) if nested else None,
                           native_intervals=details, communicator_inits=inits,
                           collective_calls=[collective(c) for c in overlaps if c["name"] in OPS]))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("native", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.events.read_text().splitlines()]
    print(json.dumps(summarize(rows, args.native.read_text().splitlines()), indent=2))
