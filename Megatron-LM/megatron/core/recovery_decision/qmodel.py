"""Q model (design doc §3): one physical core, four outlets.

- Outlet 1 — ``stage_time_lb``: the per-stage decomposable physical lower
  bound ``FLOPs_s^min / (tp * Peak^ub)`` (inner DP deadline pruning and the
  outer m-floor relaxation feed on it; partial layouts keep it legal because
  a subset max never exceeds the full max).
- Outlet 2 — ``QModel.t_phys_lb``: ``b * max_s t_s^lb`` per replica, max
  over replicas (certified / calibrated pruning's physical track).
- Outlet 3 — ``QModel.t_hat``: tau model + 1F1B scheduling simulator +
  ``rho_sync * C_sync`` exposed-sync term + ``t_residual`` (candidate
  comparison and incumbent scoring).
- Outlet 4 — ``QModel.t_calibrated``: ``max(T_phys^lb, T_hat - Delta_T)``
  (the default calibrated-Q bound; Delta_T empirical in v1).

Units: seconds internally; tau parameters arrive in microseconds exactly as
the E1 fit emits them.
"""

from dataclasses import dataclass
from functools import lru_cache

from ..nonuniform_parallel_layout import NonuniformParallelLayout, ReplicaStage
from .model_shape import ModelShape, stage_param_count
from .simulator import ReplicaSimSpec, simulate_replica

# Existing cold-start link prior, kept separate from calibrated P2P traffic.
DEFAULT_GRADIENT_BYTES_PER_S = 25.6e9


@dataclass(frozen=True)
class WorkloadSpec:
    """Anchor workload for FLOPs accounting."""

    seq_length: int
    micro_batch_size: int
    model_shape: ModelShape
    activation_bytes_per_element: int = 2
    sequence_parallel: bool = False
    # At timer level 2 each backward-compute stop drains the device, including
    # gradient work enqueued by the last-microbatch hook before a PP send.
    synchronize_backward: bool = False


@dataclass(frozen=True)
class PhysicalCore:
    """Per-GPU peak throughput upper bound and its provenance.

    ``peak_source="measured-best"`` (the Step-0 fallback when no credible
    vendor spec exists) carries the design doc's ``no-floor`` label
    consequence: the physical track is not a certified spec bound.
    """

    peak_tflops: float
    peak_source: str  # "spec" | "measured-best"

    @property
    def mode_label(self) -> str:
        return "certified" if self.peak_source == "spec" else "no-floor"


@dataclass(frozen=True)
class StageTau:
    """Per-phase stage time model: tau = l * theta_tp + delta_tp + role bits."""

    theta_us_per_layer: dict
    delta_us: dict
    delta_F_us: dict[int, float] | float
    delta_L_us: dict[int, float] | float

    def for_stage(self, num_layers: int, tp: int, *, first: bool, last: bool) -> float:
        theta = self.theta_us_per_layer[tp]
        delta = self.delta_us[tp]
        tau = num_layers * theta + delta
        if first:
            tau += self.delta_F_us[tp] if isinstance(self.delta_F_us, dict) else self.delta_F_us
        if last:
            tau += self.delta_L_us[tp] if isinstance(self.delta_L_us, dict) else self.delta_L_us
        return tau


def stage_min_flops(
    num_layers: int, *, first: bool, last: bool, workload: WorkloadSpec
) -> float:
    """Dense-matmul lower FLOP count for one microbatch at one stage."""
    params = stage_param_count(
        num_layers, first=first, last=last, model=workload.model_shape
    )
    tokens = workload.seq_length * workload.micro_batch_size
    return 2.0 * params * tokens


def stage_time_lb(
    num_layers: int,
    tp: int,
    *,
    first: bool,
    last: bool,
    core: PhysicalCore,
    workload: WorkloadSpec,
) -> float:
    """Outlet 1: decomposable per-stage physical lower bound (seconds)."""
    flops = stage_min_flops(num_layers, first=first, last=last, workload=workload)
    return flops / (tp * core.peak_tflops * 1e12)


@dataclass(frozen=True)
class BoundaryTransport:
    """Serialized leader transfer and receiver-local fan-out, in microseconds."""

    intra_bytes_per_s: float
    inter_bytes_per_s: float
    broadcast_us: dict[int, float]
    broadcast_payload_bytes: int = 0

    def one_way_us(self, nbytes, src_tp, dst_tp, local, latency_us, intra_latency_us, sharded):
        bandwidth = self.intra_bytes_per_s if local else self.inter_bytes_per_s
        if sharded:
            # Concurrent slice transfers. The busiest endpoint owns a full
            # source or destination shard. No replicated-receiver broadcast.
            return latency_us + 1e6 * nbytes / (min(src_tp, dst_tp) * bandwidth)
        relay = latency_us + 1e6 * nbytes / bandwidth
        if dst_tp == 1:
            return relay
        if nbytes == self.broadcast_payload_bytes and dst_tp in self.broadcast_us:
            return relay + self.broadcast_us[dst_tp]
        # Tree prior for unmeasured node-local TP widths / activation sizes.
        hops = (dst_tp - 1).bit_length()
        return relay + hops * (intra_latency_us + 1e6 * nbytes / self.intra_bytes_per_s)


def gradient_finish(
    layout: NonuniformParallelLayout, ready: list[tuple[float, ...]], model: ModelShape, bandwidth: float | None,
    backward_hops: list[tuple[float, ...]] | None = None,
) -> list[list[float]]:
    """Approximate the cross-layout critical path of FP32 gradient reductions.

    Partition the decoder by the union of all stage boundaries. Only
    intervals with different TP widths require resharding. Equal widths
    use the ordinary DP term even when pipeline cuts differ. The narrowest
    TP owner has the largest local shard. Disjoint owners can overlap.
    """
    clocks = [list(row) for row in ready]
    replicas = layout.replicas
    if bandwidth is None or len(replicas) < 2:
        return clocks
    positions = [len(rep.stages) - 1 for rep in replicas]
    end = layout.num_layers
    ring_factor = 2 * (len(replicas) - 1) / len(replicas)
    while end:
        owners = [rep.stages[pos] for rep, pos in zip(replicas, positions)]
        start = max(stage.layer_start for stage in owners)
        if len({s.tp_size for s in owners}) > 1:
            count = stage_param_count(end - start, first=start == 0, last=end == layout.num_layers,
                                      model=model, tp=min(s.tp_size for s in owners))
            payload = 4 * count / min(stage.tp_size for stage in owners)
            arrive = max(row[pos] for row, pos in zip(clocks, positions))
            finish = arrive + ring_factor * payload / bandwidth
            for row, pos in zip(clocks, positions):
                row[pos] = finish
        for index, stage in enumerate(owners):
            if stage.layer_start == start:
                positions[index] -= 1
                prev = positions[index]
                if backward_hops is not None and prev >= 0:
                    # Retain existing slack. Do not add the complete local
                    # wait to an upstream stage which was still computing.
                    row = clocks[index]
                    row[prev] = max(row[prev], row[prev + 1] + backward_hops[index][prev])
        end = start
    return clocks

@lru_cache(maxsize=8192)
def _last_backward(spec):
    # The timing signature includes all link directions, service times and MB counts.
    return tuple(ops[-1].end for ops in simulate_replica(spec).ops)


@dataclass(frozen=True)
class DPSync:
    """FP32 gradients on TP shards, including replicated layer norms and Q/K norms."""

    bandwidth: float
    sharded_per_layer: int
    replicated_per_layer: int
    vocab_matrix: int
    final_norm: int
    position_table: int = 0

    @classmethod
    def from_args(cls, args, shape):
        bandwidth = args.dp_sync["bandwidth_bytes_per_s"]
        if not 0 < bandwidth < float("inf"):
            raise ValueError("invalid DP gradient bandwidth")
        h = args.hidden_size
        if shape.learned_positions:
            return cls(bandwidth, int(shape.decoder_params_per_layer) - 4*h, 4*h,
                       int(shape.embedding_params), 2*h, shape.learned_positions*h)
        return cls(bandwidth, int(shape.decoder_params_per_layer) - 2*h, 2*(h + (args.kv_channels if getattr(args, "qk_layernorm", True) else 0)),
                   int(shape.embedding_params), h)

    @lru_cache(maxsize=4096)
    def payload(self, layers, tp, first, last):
        weights = self.sharded_per_layer * layers + self.vocab_matrix * (int(first) + int(last))
        return 4 * (weights // tp + self.replicated_per_layer * layers + self.final_norm * int(last)
                    + self.position_table * int(first))

    def sizes(self, layout):
        return [(self.payload(stage.num_layers, stage.tp_size, i == 0, i == len(rep.stages)-1),
                 rep.replica_id, i, stage.tp_ranks)
                for rep in layout.replicas for i, stage in enumerate(rep.stages)]

    def describe(self, layout):
        sizes = self.sizes(layout)
        peak = max(v[0] for v in sizes)
        return dict(max_grad_bytes=peak, mean_grad_bytes=sum(b*len(rs) for b, _, _, rs in sizes) /
                    len(layout.active_ranks), max_grad_ranks=sorted(r for b, _, _, rs in sizes if b == peak for r in rs),
                    max_grad_stages=[[rid, i] for b, rid, i, _ in sizes if b == peak],
                    bandwidth_bytes_per_s=self.bandwidth, dp=len(layout.replicas),
                    exposed_s=self.seconds(len(layout.replicas), peak))

    def seconds(self, dp, peak):
        return peak * (2 * (dp - 1) / dp) / self.bandwidth


class QModel:
    """The four-outlet scorer over one fault context's candidate layouts."""

    def __init__(
        self,
        *,
        core: PhysicalCore,
        tau_fwd: StageTau,
        tau_bwd: StageTau,
        workload: WorkloadSpec,
        gbs: int,
        link_latency_us: float = 0.0,
        inter_node_link_latency_us: float | None = None,
        node_size: int = 8,
        boundary_transport: BoundaryTransport | None = None,
        delta_t_s: float = 0.0,
        rho_sync: float = 0.0,
        c_sync_s: float = 0.0,
        t_residual_s: float = 0.0,
        grad_bytes_per_s: float | None = None,
        dp_sync: DPSync | None = None,
    ):
        self.core = core
        self.tau_fwd = tau_fwd
        self.tau_bwd = tau_bwd
        self.workload = workload
        self.gbs = gbs
        self.link_latency_us = link_latency_us
        self.inter_node_link_latency_us = (
            link_latency_us if inter_node_link_latency_us is None else inter_node_link_latency_us
        )
        self.node_size = node_size
        self.boundary_transport = boundary_transport
        self.delta_t_s = delta_t_s
        self.rho_sync = rho_sync
        self.c_sync_s = c_sync_s
        self.t_residual_s = t_residual_s
        self.dp_sync = dp_sync
        self.grad_bytes_per_s = grad_bytes_per_s
        if grad_bytes_per_s is not None and not 0 < grad_bytes_per_s < float("inf"):
            raise ValueError("gradient bandwidth must be finite and positive")

    @staticmethod
    def stage_time_lb_of(
        stage: ReplicaStage, *, first: bool, last: bool, core: PhysicalCore, workload: WorkloadSpec
    ) -> float:
        """Outlet 1 on a live stage object with its replica-position roles."""
        return stage_time_lb(
            stage.num_layers,
            stage.tp_size,
            first=first,
            last=last,
            core=core,
            workload=workload,
        )

    def tau_of(
        self, stage: ReplicaStage, *, first: bool, last: bool
    ) -> tuple[float, float]:
        """(tau_fwd, tau_bwd) in seconds for one stage with its role bits."""
        tau_f_us = self.tau_fwd.for_stage(
            stage.num_layers, stage.tp_size, first=first, last=last
        )
        tau_b_us = self.tau_bwd.for_stage(
            stage.num_layers, stage.tp_size, first=first, last=last
        )
        return tau_f_us * 1e-6, tau_b_us * 1e-6

    def t_phys_lb(self, layout: NonuniformParallelLayout) -> float:
        """Outlet 2: b * max_s t_s^lb per replica, max over replicas."""
        worst = 0.0
        for replica in layout.replicas:
            stage_lb = max(
                stage_time_lb(
                    stage.num_layers,
                    stage.tp_size,
                    first=stage.local_stage_id == 0,
                    last=stage.local_stage_id == len(replica.stages) - 1,
                    core=self.core,
                    workload=self.workload,
                )
                for stage in replica.stages
            )
            worst = max(worst, replica.num_microbatches * stage_lb)
        return worst

    def boundary_s(self, sender: ReplicaStage, receiver: ReplicaStage, *, relay_only: bool = False) -> float:
        local = sender.leader_rank // self.node_size == receiver.leader_rank // self.node_size
        latency = self.link_latency_us if local else self.inter_node_link_latency_us
        if self.boundary_transport is None:
            return latency * 1e-6
        w = self.workload
        nbytes = w.seq_length * w.micro_batch_size * w.model_shape.hidden_size * w.activation_bytes_per_element
        return self.boundary_transport.one_way_us(
            nbytes, sender.tp_size, 1 if relay_only and not w.sequence_parallel else receiver.tp_size,
            local, latency, self.link_latency_us, w.sequence_parallel
        ) * 1e-6

    def _stage_ready(self, layout: NonuniformParallelLayout) -> list[tuple[float, ...]]:
        """Finish of each stage's last backward, before inter-replica sync."""
        clocks = []
        for replica in layout.replicas:
            first_last = [
                (stage.local_stage_id == 0, stage.local_stage_id == len(replica.stages) - 1)
                for stage in replica.stages
            ]
            taus_f = []
            taus_b = []
            for stage, (first, last) in zip(replica.stages, first_last):
                tau_f, tau_b = self.tau_of(stage, first=first, last=last)
                taus_f.append(tau_f)
                taus_b.append(tau_b)
            boundaries = tuple(zip(replica.stages, replica.stages[1:]))
            links = tuple(self.boundary_s(left, right) for left, right in boundaries)
            backward_links = tuple(self.boundary_s(right, left) for left, right in boundaries)
            # Healthy replicas frequently have identical service, allocation
            # and links. Their 1F1B makespans are exactly equal.
            spec = ReplicaSimSpec(
                per_stage_forward=tuple(taus_f), per_stage_backward=tuple(taus_b),
                num_microbatches=replica.num_microbatches, link_latency=links, backward_link_latency=backward_links,
                relay_latency=tuple(self.boundary_s(left, right, relay_only=True) for left, right in boundaries),
            )
            clocks.append(_last_backward(spec))
        return clocks

    def t_compute(self, layout: NonuniformParallelLayout) -> float:
        """Max 1F1B makespan before gradient synchronization."""
        return max(map(max, self._stage_ready(layout)))

    def synchronized_ready(self, layout, ready):
        """Propagate device-wide diagnostic waits through the last backward pass."""
        hops = None
        if self.workload.synchronize_backward:
            hops = [
                tuple(
                    self.boundary_s(downstream, stage)
                    + self.tau_of(stage, first=i == 0, last=False)[1]
                    for i, (stage, downstream) in enumerate(zip(rep.stages, rep.stages[1:]))
                )
                for rep in layout.replicas
            ]
        return gradient_finish(layout, ready, self.workload.model_shape, self.grad_bytes_per_s, hops)

    def baseline_sync_s(self, dp: int, *, spec=None, layout=None) -> float:
        """Use the identical peak shard in the admissible bound and the full score."""
        if self.dp_sync is None or dp == 1:
            return self.rho_sync * self.c_sync_s if dp > 1 else 0.0
        if spec is not None:
            peak = max(self.dp_sync.payload(hi-lo, tp, i == 0, i == len(stages)-1)
                       for _, _, stages in spec for i, (lo, hi, tp, _) in enumerate(stages))
        else:
            peak = max(entry[0] for entry in self.dp_sync.sizes(layout))
        return self.dp_sync.seconds(dp, peak)

    def step_components(self, layout: NonuniformParallelLayout) -> dict[str, float]:
        """Return additive seconds, exposing only sync beyond the slowest replica."""
        ready = self._stage_ready(layout)
        compute = max(map(max, ready))
        synced = self.synchronized_ready(layout, ready)
        finish = max(map(max, synced))
        return dict(compute_s=compute, cross_layout_sync_s=finish - compute,
                    baseline_sync_s=self.baseline_sync_s(len(layout.replicas), layout=layout), residual_s=self.t_residual_s)

    def t_hat(self, layout: NonuniformParallelLayout) -> float:
        """Outlet 3: full scorer T-hat (seconds)."""
        return sum(self.step_components(layout).values())

    def t_calibrated(self, layout: NonuniformParallelLayout) -> float:
        """Outlet 4: the default calibrated-Q lower bound on T_step."""
        return max(self.t_phys_lb(layout), self.t_hat(layout) - self.delta_t_s)

    def q_ub(self, layout: NonuniformParallelLayout) -> float:
        """Throughput upper bound Q^ub = GBS / T^lb (fact C: B fixed)."""
        return self.gbs / self.t_calibrated(layout)
