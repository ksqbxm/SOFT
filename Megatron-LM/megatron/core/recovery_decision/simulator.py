"""Scheduling simulator (design doc §3-1): the definition of T_compute.

Replicates, per microbatch, the schedule semantics of this fork's stock
non-interleaved 1F1B (``schedules.py`` ``forward_backward_pipelining_without_interleaving``):
warmup forwards ``min(P - s - 1, b)`` at stage ``s``, a steady state pairing
one forward with one backward, and a cooldown draining the warmup backwards.
Three op kinds per stage: recv-wait (dependency not yet met), local compute
tau, and the directional boundary delay. The caller supplies one delay for
each edge and direction, including the receiving TP group's broadcast when
the activation is replicated.

Ops run serially per stage in schedule order; dependencies are
``fwd(m, s) >= fwd(m, s-1) + link`` and ``bwd(m, s) >= bwd(m, s+1) + link``
with the last stage's backward following its own forward. The makespan over
all stages is the replica's compute time; the layout-level T_step is the
max over replicas plus the exposed sync and residual terms (qmodel).
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ReplicaSimSpec:
    """Per-replica simulator inputs."""

    per_stage_forward: tuple[float, ...]
    per_stage_backward: tuple[float, ...]
    num_microbatches: int
    link_latency: float | tuple[float, ...] = 0.0
    backward_link_latency: tuple[float, ...] | None = None


@dataclass(frozen=True)
class SimOp:
    stage: int
    kind: str  # "fwd" | "bwd"
    microbatch: int
    start: float
    end: float


@dataclass(frozen=True)
class ReplicaSimResult:
    ops: tuple[tuple[SimOp, ...], ...]
    makespan: float


def _stage_op_order(num_stages: int, stage: int, num_microbatches: int):
    """The engine's per-stage op sequence (warmup, steady 1F1B, cooldown)."""
    warmup = min(num_stages - stage - 1, num_microbatches)
    steady = num_microbatches - warmup
    order = [("fwd", m) for m in range(warmup)]
    for i in range(steady):
        order.append(("fwd", warmup + i))
        order.append(("bwd", i))
    for m in range(steady, num_microbatches):
        order.append(("bwd", m))
    return order


def simulate_replica(spec: ReplicaSimSpec) -> ReplicaSimResult:
    """Event simulation of one replica's 1F1B step; zero clock at step start."""
    num_stages = len(spec.per_stage_forward)
    if num_stages != len(spec.per_stage_backward):
        raise ValueError("forward/backward tau tuples must cover the same stages")
    links = spec.link_latency
    if isinstance(links, tuple):
        if len(links) != num_stages - 1:
            raise ValueError("one link latency required per pipeline boundary")
    else:
        links = (links,) * (num_stages - 1)
    backward_links = links if spec.backward_link_latency is None else spec.backward_link_latency
    if len(backward_links) != num_stages - 1:
        raise ValueError("one backward link latency required per pipeline boundary")
    b = spec.num_microbatches
    if b < 1:
        raise ValueError("num_microbatches must be >= 1")

    orders = [
        _stage_op_order(num_stages, stage, b) for stage in range(num_stages)
    ]
    completed: dict[tuple[int, str, int], float] = {}
    per_stage = tuple([] for _ in range(num_stages))
    pointers = [0] * num_stages
    clocks = [0.0] * num_stages

    def dependency(stage: int, kind: str) -> float | None:
        """Ready time of the op this stage waits on, or None if unscheduled.

        Cross-stage dependencies carry the link latency; stage 0's first
        forward and the last stage's own-forward backward carry none.
        """
        if kind == "fwd":
            if stage == 0:
                return 0.0
            upstream = completed.get((stage - 1, "fwd", _next_mb(stage, "fwd")))
            return None if upstream is None else upstream + links[stage - 1]
        if stage == num_stages - 1:
            own = completed.get((stage, "fwd", _next_mb(stage, "bwd")))
            return None if own is None else own
        downstream = completed.get((stage + 1, "bwd", _next_mb(stage, "bwd")))
        return None if downstream is None else downstream + backward_links[stage]

    def _next_mb(stage: int, kind: str) -> int:
        return orders[stage][pointers[stage]][1] if pointers[stage] < len(orders[stage]) else -1

    # ops[(stage, kind, microbatch)] pending; iterate to fixpoint: each pass
    # executes every stage's next op whose dependency is already scheduled.
    total_ops = sum(len(order) for order in orders)
    done = 0
    while done < total_ops:
        progressed = False
        for stage in range(num_stages):
            while pointers[stage] < len(orders[stage]):
                kind, microbatch = orders[stage][pointers[stage]]
                dep = dependency(stage, kind)
                if dep is None:
                    break  # upstream not scheduled yet
                tau = (
                    spec.per_stage_forward[stage]
                    if kind == "fwd"
                    else spec.per_stage_backward[stage]
                )
                start = max(clocks[stage], dep)
                end = start + tau
                per_stage[stage].append(
                    SimOp(stage=stage, kind=kind, microbatch=microbatch,
                          start=start, end=end)
                )
                completed[(stage, kind, microbatch)] = end
                clocks[stage] = end
                pointers[stage] += 1
                done += 1
                progressed = True
        assert progressed, "schedule deadlocked (dependency cycle)"

    makespan = max(op.end for ops in per_stage for op in ops)
    return ReplicaSimResult(ops=tuple(tuple(ops) for ops in per_stage),
                            makespan=makespan)
