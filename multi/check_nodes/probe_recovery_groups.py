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
from pathlib import Path

import torch
import torch.distributed as dist

MODES = ("control", "reuse", "defer-abort", "both")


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
    c10d = dist.distributed_c10d
    # All survivors advance the same name counter, including nonmembers.
    name = c10d._process_group_name(list(mapped), False)
    if snapshot is None:
        return
    world = c10d._world
    if name in world.pg_names.values() or group in world.pg_map:
        raise RuntimeError(f"process group name collision on re-registration: {name}")
    backend_and_store, config = snapshot
    group._set_group_name(name)
    world.pg_map[group] = backend_and_store
    world.pg_backend_config[group] = config
    world.pg_group_ranks[group] = {rank: local for local, rank in enumerate(mapped)}
    world.pg_names[group] = name
    tag = f"ptd:{name}"
    world.pg_to_tag[group] = tag
    world.tags_to_pg.setdefault(tag, []).append(group)
    world.tags_to_pg.setdefault("", []).append(group)
    c10d._register_process_group(name, group)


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
    reuse, defer = mode in ("reuse", "both"), mode in ("defer-abort", "both")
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
    old, _ = create("old-retained", retained)
    retired, _ = create("old-obsolete", obsolete)
    sample(store, "old-retained", old, retained, me, repeats=2)
    sample(store, "old-obsolete", retired, obsolete, me, repeats=2)
    snapshot = (c10d._world.pg_map[old], c10d._world.pg_backend_config[old]) if me in retained else None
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
    for handle, members in ((old, retained), (retired, obsolete)):
        if me in members and not any(pg is handle for pg in detached):
            raise RuntimeError("expected old process group was not detached")
    if reuse and me in retained:
        detached.remove(old)

    def abort():
        emit("abort_after_commit" if defer else "abort_before_create")
        start = time.perf_counter()
        report["abort_start_monotonic_s"] = start
        for group in detached:
            group.abort()
        report["abort_s"] = time.perf_counter() - start
        gate(store, "aborted", survivors, me)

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
        if (row["abort_start_monotonic_s"] > row["simulated_commit_monotonic_s"]) != (mode in ("defer-abort", "both")):
            raise ValueError(f"incorrect abort ordering: rank {r}")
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
    return dict(status="passed", mode=mode, size=size, victim=victim, survivors=len(survivors))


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
