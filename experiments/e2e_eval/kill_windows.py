"""Observe native communication only during a pre-authorized, uncommitted forward/backward pass."""
from contextlib import contextmanager


def watch(event, rank):
    """Watch one scheduled fault. Import torch and the supervisor only on this opt-in path."""
    import kill_supervisor
    import torch.distributed as dist
    from megatron.core.nonuniform_parallel import (
        get_active_nonuniform_parallel_runtime,
        get_nonuniform_parallel_logical_rank)

    return _watch(event, rank, get_active_nonuniform_parallel_runtime(), dist,
                  get_nonuniform_parallel_logical_rank, kill_supervisor)


def _groups(runtime, domain, rank, target):
    # Members in the topology are stable physical ranks. The live c10d identifiers
    # are compacted whenever the WORLD is rebuilt and cannot identify the target.
    groups = runtime.process_groups
    if domain == "tp":
        pairs = [(runtime.metadata.tp_group, runtime.tp_group)]
    elif domain == "pp":
        pairs = groups.boundary_groups.items()
    elif domain == "dp":
        pairs = [(members, group)
                 for intervals, handles in zip(runtime.topology.sync_interval_rank_groups,
                                               groups.sync_interval_groups, strict=True)
                 for members, group in zip(intervals, handles, strict=True)]
    else:
        raise ValueError(f"unsupported communication domain {domain!r}")
    return {id(group): sorted(members) for members, group in pairs
            if group is not None and len(members) > 1 and rank in members and target in members}


@contextmanager
def _watch(event, rank, runtime, dist, logical, control):
    index, domain, target = event["index"], event["domain"], event["target"]
    if logical() != rank or target == 0:
        raise RuntimeError("invalid rank identity or protected target")
    groups = _groups(runtime, domain, rank, target)
    if not groups:
        if rank == target:
            raise RuntimeError(f"rank {rank} is not eligible for {domain} at event {index}")
        yield
        return

    # Match the first qualifying operation per group. For duplex PP only the
    # target's receive and the corresponding peer's send qualify, never vice versa.
    seen = set()
    name = "batch_isend_irecv" if domain == "pp" else "all_reduce"
    submit = getattr(dist, name)

    def observe(*args, **kwargs):
        group, slot = kwargs.get("group"), None
        if domain == "pp":
            ops = args[0]
            for i, op in enumerate(ops):
                members = groups.get(id(op.group))
                direction = dist.irecv if rank == target else dist.isend
                if (op.op is direction and members == sorted([rank, logical(op.peer)])
                        and op.tag == 0):
                    group, slot, tensor = op.group, i, op.tensor
                    break
            if slot is None:
                return submit(*args, **kwargs)
        else:
            if not kwargs.get("async_op") or id(group) not in groups:
                return submit(*args, **kwargs)
            tensor = args[0]
            # Both ends skip small gradients before claiming the first qualifying Work.
            if domain == "dp" and tensor.nbytes < event["min_nbytes"]:
                return submit(*args, **kwargs)
        if id(group) in seen or (rank == target and seen):
            return submit(*args, **kwargs)
        seen.add(id(group))
        key = (index, groups[id(group)], "recv_send" if domain == "pp" else "all_reduce",
               1, int(tensor.nbytes))
        if rank != target:
            entry = control.entered(*key)
        result = submit(*args, **kwargs)
        work = result
        if domain == "pp":
            # RCCL normally returns one Work for the whole coalesced exchange.
            # Other backends may expose a Work per operation instead.
            if len(result) not in (1, len(ops)):
                raise RuntimeError("cannot identify the native P2P Work")
            work = result[0 if len(result) == 1 else slot]
        if rank != target:
            control.submitted(entry, work, coalesced=domain == "pp" and len(result) == 1 and len(ops) > 1)
            return result
        if work.is_completed():
            size = f" (nbytes={tensor.nbytes})" if domain == "dp" else ""
            control.miss(index, f"{domain} already complete on first query{size}")
        else:
            control.pending(*key, work=work)
        return result

    setattr(dist, name, observe)
    try:
        yield
        if rank == target and not seen:
            limit = f" (min_nbytes={event['min_nbytes']})" if domain == "dp" else ""
            control.miss(index, f"no matching {domain} operation enqueued{limit}")
    finally:
        setattr(dist, name, submit)
