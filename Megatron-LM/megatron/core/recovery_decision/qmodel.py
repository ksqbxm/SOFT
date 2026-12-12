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

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout, ReplicaStage
from megatron.core.recovery_decision.model_shape import ModelShape, stage_param_count
from megatron.core.recovery_decision.simulator import ReplicaSimSpec, simulate_replica


@dataclass(frozen=True)
class WorkloadSpec:
    """Anchor workload for FLOPs accounting."""

    seq_length: int
    micro_batch_size: int
    model_shape: ModelShape
    activation_bytes_per_element: int = 2
    sequence_parallel: bool = False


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

    def boundary_s(self, sender: ReplicaStage, receiver: ReplicaStage) -> float:
        local = sender.leader_rank // self.node_size == receiver.leader_rank // self.node_size
        latency = self.link_latency_us if local else self.inter_node_link_latency_us
        if self.boundary_transport is None:
            return latency * 1e-6
        w = self.workload
        nbytes = w.seq_length * w.micro_batch_size * w.model_shape.hidden_size * w.activation_bytes_per_element
        return self.boundary_transport.one_way_us(
            nbytes, sender.tp_size, receiver.tp_size, local, latency, self.link_latency_us, w.sequence_parallel
        ) * 1e-6

    def t_compute(self, layout: NonuniformParallelLayout) -> float:
        """Simulator-defined compute time: max makespan over replicas."""
        distinct_specs = set()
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
            distinct_specs.add(ReplicaSimSpec(
                per_stage_forward=tuple(taus_f), per_stage_backward=tuple(taus_b),
                num_microbatches=replica.num_microbatches, link_latency=links, backward_link_latency=backward_links,
            ))
        return max(simulate_replica(spec).makespan for spec in distinct_specs)

    def t_hat(self, layout: NonuniformParallelLayout) -> float:
        """Outlet 3: full scorer T-hat (seconds)."""
        return (
            self.t_compute(layout)
            + self.rho_sync * self.c_sync_s
            + self.t_residual_s
        )

    def t_calibrated(self, layout: NonuniformParallelLayout) -> float:
        """Outlet 4: the default calibrated-Q lower bound on T_step."""
        return max(self.t_phys_lb(layout), self.t_hat(layout) - self.delta_t_s)

    def q_ub(self, layout: NonuniformParallelLayout) -> float:
        """Throughput upper bound Q^ub = GBS / T^lb (fact C: B fixed)."""
        return self.gbs / self.t_calibrated(layout)
