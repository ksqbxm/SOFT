"""Isolated RCCL probe for retaining a subgroup and postponing old-group abort.

Launch via scripts/probe_recovery_groups.sh inside a cluster allocation.
Each mode runs in a fresh torchrun. The single removed worker exits after
warming the two old communicators. Every surviving rank joins a smaller WORLD.
"""
import argparse
import json
import math
import os
import socket
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.distributed as dist

MODES = ("control", "reuse", "defer-abort", "both", "parallel-abort", "parallel-defer-abort")
DEFERRED = ("defer-abort", "both", "parallel-defer-abort")
PARALLEL = ("parallel-abort", "parallel-defer-abort")


def old_specs(size):
    """Recreate the full initial 8b training communicator inventory by namespace."""
    from megatron.core.nonuniform_parallel_layout import \
        NonuniformParallelLayout

    from experiments.e2e_eval.config import MODELS, layout
    from multi.check_nodes.probe_group_construction import specs

    if size not in (32, 64):
        raise ValueError("full abort probe requires 32 or 64 ranks")
    source = NonuniformParallelLayout.from_dict(layout(MODELS["8b"], size))
    return tuple(specs(source, used_only=False, sequence_parallel=False))


def abort_all(detached, metadata, device, *, parallel):
    """Abort every detached handle once. Worker errors must fail the probe."""
    def finish(group):
        torch.cuda.set_device(device)
        namespace, members = metadata[group]
        start = time.perf_counter_ns()
        group.abort()
        return dict(namespace=namespace, members=members, start_ns=start, end_ns=time.perf_counter_ns())

    if parallel and detached:
        with ThreadPoolExecutor(max_workers=len(detached)) as pool:
            return list(pool.map(finish, detached))
    return [finish(group) for group in detached]



def memberships(size, victim):
    """Logical membership stays stable for one group while its backend ranks shift."""
    if size < 4 or victim not in range(1, size - 1):
        raise ValueError("need >= 4 ranks and a victim strictly between rank 0 and the last rank")
    survivors = tuple(rank for rank in range(size) if rank != victim)
    retained = (0, size - 1)
    obsolete = (0, victim, size - 1)
    changed = (0, 1 if victim != 1 else 2, size - 1)
    return survivors, retained, obsolete, changed


def gate(store, name, members, me):
    store.set(f"probe/{name}/{me}", "1")
    store.wait([f"probe/{name}/{r}" for r in members])


def timed(label, me, operation, call, **metadata):
    identity = dict(event="group_probe_span", label=label, logical_rank=me, host=socket.gethostname(),
                    pid=os.getpid(), clock="perf_counter_ns", operation=operation, **metadata)
    print(json.dumps(dict(identity, boundary="begin", anchor_wall_ns=time.time_ns(),
                          anchor_monotonic_ns=time.perf_counter_ns())), flush=True)
    start = time.perf_counter_ns()
    result = call()
    end = time.perf_counter_ns()
    span = dict(identity, start_ns=start, end_ns=end)
    print(json.dumps(dict(span, boundary="end", anchor_wall_ns=time.time_ns(),
                          anchor_monotonic_ns=time.perf_counter_ns())), flush=True)
    return result, span


def sample(store, label, group, members, me, *, repeats=6):
    if me not in members:
        return None
    expected = sum(r + 1 for r in members)
    payload = torch.empty(4096, device="cuda", dtype=torch.float32)
    times = []

    def reduce():
        dist.all_reduce(payload, group=group)
        torch.cuda.synchronize()

    for iteration in range(repeats):
        payload.fill_(me + 1)
        torch.cuda.synchronize()
        gate(store, f"{label}/{iteration}", members, me)
        if iteration == 0:
            _, first_span = timed(label, me, "all_reduce_sum", reduce, dtype=str(payload.dtype),
                                  bytes=payload.numel() * payload.element_size(), logical_members=members,
                                  pg_name=str((dist.group.WORLD if group is None else group).group_name))
            seconds = (first_span["end_ns"] - first_span["start_ns"]) * 1e-9
        else:
            start = time.perf_counter_ns()
            reduce()
            seconds = (time.perf_counter_ns() - start) * 1e-9
        times.append(seconds)
        if not torch.all(payload == expected).item():
            raise RuntimeError(f"{label} returned incorrect values for {members}")
    return dict(first_span=first_span, first_s=times[0], warm_s=times[1:], warm_median_s=statistics.median(times[1:]))


def register_retained(group, snapshot, mapped):
    """Restore c10d registry entries for the original live RCCL communicator."""
    from megatron.core.nonuniform_parallel import \
        register_retained_recovery_group

    register_retained_recovery_group(group, snapshot, mapped)


def verify_mapping(group, members, mapped, me):
    if me not in members:
        return
    if list(dist.get_process_group_ranks(group)) != list(mapped) or dist.get_rank(group) != members.index(me):
        raise RuntimeError("backend rank mapping differs from the survivor layout")
    source = mapped[-1]  # the last logical rank has shifted after the victim exited
    value = torch.tensor([me], device="cuda", dtype=torch.int64)
    dist.broadcast(value, src=source, group=group)
    if value.item() != members[-1]:
        raise RuntimeError("remapped source broadcast returned the wrong logical rank")


def run(output, mode):
    from megatron.core import nonuniform_parallel as nu

    me, size = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    victim = min(13, size - 2)
    survivors, retained, obsolete, changed = memberships(size, victim)
    reuse, defer = mode in ("reuse", "both"), mode in DEFERRED
    full_layout = os.getenv("PROBE_ABORT_LAYOUT") == "1"
    if full_layout and reuse:
        raise ValueError("retained-pair modes require the original pair probe")
    nu.initialize_nonuniform_distributed()
    if not nu.nonuniform_split_disabled():
        raise RuntimeError("probe requires the evaluation environment NU_DISABLE_SPLIT_GROUP=1")
    c10d = dist.distributed_c10d
    store = c10d._get_default_store()
    device = torch.device("cuda", torch.cuda.current_device())

    def create(label, ranks):
        def new_group():
            group = dist.new_group(ranks=list(ranks), use_local_synchronization=False, device_id=device)
            torch.cuda.synchronize()
            return group

        return timed(label, me, "new_group_eager", new_group, mapped_members=ranks)

    def emit(stage):
        print(json.dumps(dict(event="group_probe", mode=mode, rank=me, stage=stage)), flush=True)

    sample(store, "old-world", None, tuple(range(size)), me, repeats=2)
    inventory = old_specs(size) if full_layout else (("old-retained", retained), ("old-obsolete", obsolete))
    old = snapshot = None
    metadata = {}
    for index, (namespace, members) in enumerate(inventory):
        label = f"{namespace}/{index}"
        group, _ = create(label, members)
        sample(store, label, group, members, me, repeats=2)
        if me in members:
            metadata[group] = (namespace, members)
            if namespace == "old-retained":
                old = group
                snapshot = c10d._world.pg_map[group], c10d._world.pg_backend_config[group]
    # A survivor on the same host confirms that the victim process really
    # exited before anyone starts rebuilding. Its /proc entry may be a zombie
    # until torchrun reaps it.
    local_size = int(os.environ["LOCAL_WORLD_SIZE"])
    witness = (victim // local_size) * local_size
    if witness == victim:
        witness += 1
    if me == victim:
        store.set("probe/victim-pid", str(os.getpid()))
    if me == witness:
        stat = Path("/proc") / store.get("probe/victim-pid").decode() / "stat"
        if not stat.exists():
            raise RuntimeError("victim and witness must share the node's PID namespace")
    gate(store, "armed", tuple(range(size)), me)
    if me == victim:
        emit("victim_exit")
        os._exit(0)

    if me == witness:
        deadline = time.monotonic() + 30
        while True:
            try:
                state = stat.read_text().rsplit(")", 1)[1].split()[0]
            except FileNotFoundError:
                break
            if state == "Z":
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("victim did not exit before the world replacement")
            time.sleep(0.01)
        store.set("probe/victim-exited", "1")
    store.wait(["probe/victim-exited"])
    emit("replace_world")
    world_start = time.perf_counter()
    mapping = nu.reinitialize_nonuniform_distributed_world(survivors, rendezvous_id="probe", logical_rank=me)
    report = dict(host=socket.gethostname(), pid=os.getpid(), clock="perf_counter_ns",
                  world_replacement_s=time.perf_counter() - world_start, eager_child_device_id=True, mode=mode, logical_rank=me, mapped_rank=mapping.distributed_rank(me), victim=victim,
                  survivor_count=len(survivors), torch=str(torch.__version__), hip=torch.version.hip,
                  retained_logical=retained, retained_mapped=mapping.distributed_ranks(retained))
    # Inspect the real detached handles. Drive abort explicitly so that an
    # exception or timeout cannot be swallowed by the production cleanup worker.
    with nu._NONUNIFORM_PARALLEL_RETIRED_ABORT_LOCK:
        detached = list(nu._NONUNIFORM_PARALLEL_RETIRED_PROCESS_GROUPS)
        nu._NONUNIFORM_PARALLEL_RETIRED_PROCESS_GROUPS.clear()
    if set(detached) != set(metadata) or len(detached) != len(metadata):
        raise RuntimeError("detached handles differ from old communicator inventory")
    report["full_layout"] = full_layout
    report["parallel_abort"] = mode in PARALLEL
    if reuse and me in retained:
        detached.remove(old)

    def abort():
        emit("abort_after_commit" if defer else "abort_before_create")
        start = time.perf_counter()
        report["abort_start_monotonic_s"] = start
        report["abort_spans"] = abort_all(detached, metadata, device, parallel=mode in PARALLEL)
        report["abort_s"] = time.perf_counter() - start
        gate(store, "aborted", survivors, me)
        report["abort_with_peer_wait_s"] = time.perf_counter() - start

    report["replacement_world"] = sample(store, "replacement-world", None, survivors, me)
    if not defer:
        abort()
    emit("target_groups")
    mapped = mapping.distributed_ranks(retained)
    if reuse:
        _, retained_span = timed("target-stable", me, "reregister", lambda: register_retained(old, snapshot, mapped),
                                 mapped_members=mapped)
        target = old
    else:
        target, retained_span = create("target-stable", mapped)
    report["retained_create_or_register_s"] = (retained_span["end_ns"] - retained_span["start_ns"]) * 1e-9
    report["reused_original_handle"] = (target is old) if me in retained else None
    new, new_span = create("target-new", mapping.distributed_ranks(changed))
    report["changed_create_s"] = (new_span["end_ns"] - new_span["start_ns"]) * 1e-9
    # The first operation here is an all-reduce, including on the reused handle.
    report["retained_membership"] = sample(store, "target-stable", target, retained, me)
    report["changed_membership"] = sample(store, "target-new", new, changed, me)
    verify_mapping(target, retained, mapped, me)
    verify_mapping(new, changed, mapping.distributed_ranks(changed), me)
    gate(store, "simulated-commit", survivors, me)
    report["simulated_commit_monotonic_s"] = time.perf_counter()
    if defer:
        abort()
    verify_mapping(target, retained, mapped, me)
    verify_mapping(new, changed, mapping.distributed_ranks(changed), me)
    sample(store, "post-abort-world", None, survivors, me, repeats=2)
    emit("shutdown")
    dist.destroy_process_group()
    path = output / f"rank-{me}.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def check(output, mode, size):
    victim = min(13, size - 2)
    survivors, retained, _, changed = memberships(size, victim)
    expected = {f"rank-{r}.json" for r in survivors}
    full_layout = os.getenv("PROBE_ABORT_LAYOUT") == "1"
    inventory = old_specs(size) if full_layout else (("old-retained", retained), ("old-obsolete", (0, victim, size - 1)))
    abort_times = {}
    if {p.name for p in output.glob("rank-*.json")} != expected:
        raise ValueError("incomplete survivor evidence")
    for r in survivors:
        row = json.loads((output / f"rank-{r}.json").read_text(encoding="utf-8"))
        if (row["mode"] != mode or row["logical_rank"] != r or row["mapped_rank"] != survivors.index(r)
                or row["victim"] != victim or row["survivor_count"] != len(survivors)
                or row["retained_logical"] != list(retained)
                or row["retained_mapped"] != [survivors.index(rank) for rank in retained]):
            raise ValueError(f"inconsistent survivor record: rank {r}")
        reused = mode in ("reuse", "both") if r in retained else None
        if row["reused_original_handle"] is not reused:
            raise ValueError(f"wrong communicator identity: rank {r}")
        if (row["abort_start_monotonic_s"] > row["simulated_commit_monotonic_s"]) != (mode in DEFERRED):
            raise ValueError(f"incorrect abort ordering: rank {r}")
        if row.get("full_layout", False) != full_layout or row.get("parallel_abort", False) != (mode in PARALLEL):
            raise ValueError(f"wrong abort mode: rank {r}")
        if full_layout or mode in PARALLEL or "abort_spans" in row:
            expected_groups = sorted((ns, tuple(group)) for ns, group in inventory
                                     if r in group and not (reused and ns == "old-retained"))
            spans = row["abort_spans"]
            observed = sorted((span["namespace"], tuple(span["members"])) for span in spans)
            if expected_groups != observed or any(span["end_ns"] <= span["start_ns"] for span in spans):
                raise ValueError(f"incomplete abort evidence: rank {r}")
            if not 0 <= row["abort_s"] <= row["abort_with_peer_wait_s"] < math.inf:
                raise ValueError(f"invalid abort duration: rank {r}")
            abort_times[r] = row["abort_s"]
        for label, members in (("replacement_world", survivors), ("retained_membership", retained),
                               ("changed_membership", changed)):
            timing = row[label]
            if (r in members) != (timing is not None):
                raise ValueError(f"inconsistent subgroup observations: {r} {label}")
            if timing is not None:
                span = timing["first_span"]
                if (span["logical_rank"] != r or span["host"] != row["host"] or span["pid"] != row["pid"]
                        or span["clock"] != row["clock"] or span["operation"] != "all_reduce_sum"
                        or span["logical_members"] != list(members) or span["dtype"] != "torch.float32"
                        or span["bytes"] != 4096 * 4 or timing["first_s"] != (span["end_ns"] - span["start_ns"]) * 1e-9):
                    raise ValueError(f"inconsistent first-collective span: {r} {label}")
            if timing is not None and (
                len(timing["warm_s"]) != 5 or
                not all(math.isfinite(t) and t > 0 for t in (timing["first_s"], *timing["warm_s"])) or
                timing["warm_median_s"] != statistics.median(timing["warm_s"])
            ):
                raise ValueError(f"incomplete timings: {r} {label}")
    return dict(status="passed", mode=mode, size=size, victim=victim, survivors=len(survivors),
                max_local_abort_s=max(abort_times.values(), default=None),
                slowest_rank=max(abort_times, key=abort_times.get, default=None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=MODES, default="control")
    parser.add_argument("--check", type=int, metavar="SIZE")
    args = parser.parse_args()
    if args.check is None:
        run(args.output, args.mode)
    else:
        print(json.dumps(check(args.output, args.mode, args.check)))
