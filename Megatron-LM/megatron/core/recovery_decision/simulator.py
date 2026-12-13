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

from dataclasses import dataclass


@dataclass(frozen=True)
class ReplicaSimSpec:
    """Per-replica simulator inputs."""

    per_stage_forward: tuple[float, ...]
    per_stage_backward: tuple[float, ...]
    num_microbatches: int
    link_latency: float | tuple[float, ...] = 0.0
    backward_link_latency: tuple[float, ...] | None = None
    # Sender can resume before receiver-local broadcast finishes.
    relay_latency: tuple[float, ...] | None = None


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

    relay = spec.relay_latency
    if relay is None:
        relay = tuple(min(fwd, bwd) for fwd, bwd in zip(links, backward_links))
    if len(relay) != num_stages - 1:
        raise ValueError("one relay latency required per pipeline boundary")

    per_stage = tuple([] for _ in range(num_stages))
    clocks = [0.0] * num_stages
    warmup = [min(num_stages - stage - 1, b) for stage in range(num_stages)]

    def compute(stage, kind, mb, tau):
        start = clocks[stage]
        clocks[stage] += tau
        per_stage[stage].append(SimOp(stage, kind, mb, start, clocks[stage]))

    # In warmup, send_forward waits for the matching recv_forward. Processing
    # this wavefront by microbatch preserves the order of every endpoint.
    for mb in range(warmup[0]):
        for stage in range(num_stages - 1):
            if mb >= warmup[stage]:
                break
            compute(stage, "fwd", mb, spec.per_stage_forward[stage])
            begin = max(clocks[stage], clocks[stage + 1])
            clocks[stage] = begin + relay[stage]
            clocks[stage + 1] = begin + links[stage]

    # On edge s -> s+1 the forward of mb + warmup[s] is paired with
    # the reverse transfer of mb. Both endpoints must post the exchange
    # before either receives data. Duplex sends share a start time, not
    # two serialized link delays. In cooldown only the gradient travels.
    for mb in range(b):
        for stage in reversed(range(num_stages)):
            forward = mb + warmup[stage]
            if forward < b:
                compute(stage, "fwd", forward, spec.per_stage_forward[stage])
            if stage + 1 < num_stages:
                begin = max(clocks[stage], clocks[stage + 1])
                clocks[stage] = begin + backward_links[stage]
                clocks[stage + 1] = begin + (links[stage] if forward < b else relay[stage])
            compute(stage, "bwd", mb, spec.per_stage_backward[stage])

    return ReplicaSimResult(ops=tuple(tuple(ops) for ops in per_stage), makespan=max(clocks))
