# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Rank-safe primitive GPU profiler for recovery performance models."""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any, Mapping

import torch
import torch.distributed as dist

from megatron.core.recovery_decision.physical_topology import LinkClass, PhysicalTopology

# One large reference GEMM of the floor probe: 2*N^3 FLOPs executed by every
# rank. The bound converts floor seconds to a per-layer stage floor through
# this constant (layer_flops * seconds / GEMM_FLOOR_REF_FLOPS).
GEMM_FLOOR_MATRIX_SIZE = 4096
GEMM_FLOOR_REF_FLOPS = 2.0 * GEMM_FLOOR_MATRIX_SIZE**3


def _default_compute() -> dict[int, float]:
    return {1: 1.0}


def _default_collective() -> dict[int, float]:
    return {1: 0.0}


def _default_p2p() -> dict[LinkClass, float]:
    # Nominal interconnect latencies used when a link class was never probed,
    # mirroring the migration-bandwidth defaults below: ordered by class so an
    # unmeasured profile still ranks cross-node and cross-rack placements
    # above node-pure ones in ``q_low_fidelity``. INTRA_NODE stays 0.0 — the
    # hop latency inside a node is negligible and single-node profiles must
    # stay bit-identical to the pre-default arithmetic.
    return {LinkClass.INTRA_NODE: 0.0, LinkClass.CROSS_NODE: 25.0e-6, LinkClass.CROSS_RACK: 50.0e-6}


def _default_bandwidth() -> dict[LinkClass, float]:
    return {
        LinkClass.INTRA_NODE: 300.0e9,
        LinkClass.CROSS_NODE: 50.0e9,
        LinkClass.CROSS_RACK: 25.0e9,
    }


CALIBRATION_DOCUMENT_KEYS = frozenset(
    {
        "source",
        "communicator_seconds",
        "restart_seconds",
        "warmup_seconds",
        "recovery_time_lb",
        "migration_bandwidth_by_link",
    }
)


def apply_fault_injection_calibration(
    profile: PrimitiveProfile, document: Mapping[str, Any]
) -> PrimitiveProfile:
    """Overlay measured fault-injection constants onto ``profile`` (pure).

    The probe-derived heuristics (``communicator = max(collective)``,
    ``restart = mean compute``, ``warmup = 2x mean compute``) price the fixed
    recovery costs from GEMM probes — microseconds against the seconds-scale
    world/PG rebuild a real recovery transition pays. A calibration document
    carries the measured replacement values for THIS box: fixed costs from
    fault-injection recovery runs (world reinit + process-group reconfigure
    under ``communicator_seconds``, the catch-up recovery step under
    ``warmup_seconds``) and the effective state-transfer bandwidth under
    ``migration_bandwidth_by_link``. The DCU executor's own costs —
    destroy-and-rebuild, split group creation, state transfer, the recovery
    step and background cleanup — are what these must capture; a shrunken
    communicator platform's constants do not transfer.

    ``recovery_time_lb`` is the BOUND-side floor, a different quantity from
    the scoring-side estimates above: the bound needs a value never above the
    real equivalent interruption. Ship the measured MINIMUM of the
    TRANSFER-FREE fixed parts there (world reinit + group rebuild + restart +
    warmup, EXCLUDING the state transfer) — the bound-side composition adds
    the transfer term (``bytes_lb / beta_ub``) itself, so a transfer-
    inclusive total would double-count it and could push the floor above the
    true equivalent interruption, which is an inadmissible bound. The floor
    also applies to the scoring side (``perf_models.r_hat`` is floored at
    it), keeping the two faces consistent. Leave it out to keep the 0.0
    default (sound, loose).

    The document requires its ``source`` provenance and rejects unknown keys;
    every override is optional. Unlisted bandwidth classes keep the profile's
    values, so a single-node box may calibrate INTRA_NODE alone.
    """

    unknown = set(document) - CALIBRATION_DOCUMENT_KEYS
    if unknown:
        raise ValueError(f"calibration document has unknown keys: {sorted(unknown)}")
    if "source" not in document or not str(document["source"]).strip():
        raise ValueError("calibration document requires non-empty 'source' provenance")
    times = {
        key: float(document[key])
        for key in ("communicator_seconds", "restart_seconds", "warmup_seconds", "recovery_time_lb")
        if key in document
    }
    if any(not math.isfinite(value) or value < 0.0 for value in times.values()):
        raise ValueError("calibration times must be finite and non-negative")
    merged_bandwidth = dict(profile.migration_bandwidth_by_link)
    for name, value in dict(document.get("migration_bandwidth_by_link") or {}).items():
        try:
            link = LinkClass[str(name)]
        except KeyError as error:
            raise ValueError(f"calibration bandwidth names unknown link class {name!r}") from error
        value = float(value)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"calibration bandwidth for {link.name} must be finite and positive")
        merged_bandwidth[link] = value
    return replace(
        profile,
        migration_bandwidth_by_link=merged_bandwidth,
        communicator_seconds=times.get("communicator_seconds", profile.communicator_seconds),
        restart_seconds=times.get("restart_seconds", profile.restart_seconds),
        warmup_seconds=times.get("warmup_seconds", profile.warmup_seconds),
        recovery_time_lb=times.get("recovery_time_lb", profile.recovery_time_lb),
    )


def merge_cell_measurements(local: dict, gathered: list[dict]) -> dict:
    """Merge per-rank local cell measurements into one table (per-key MAX).

    Each rank only probed the TP groups it belongs to, so the per-rank dicts
    are keyed DIFFERENTLY — a positional tensor reduction would misalign the
    keys across ranks (or crash on the length mismatch when a stage shape
    does not shard over some other rank's TP size). The merge is per key;
    keys no rank probed stay absent, so scoring falls back through
    ``resolve_stage_compute`` exactly as the totality posture requires.
    Module-level for the unit pin of the merge semantics.
    """

    merged: dict = dict(local)
    for rank_cells in gathered:
        for key, value in rank_cells.items():
            merged[key] = max(merged.get(key, 0.0), value)
    return merged


@dataclass(frozen=True)
class PrimitiveProfile:
    """Measured primitive timings and migration bandwidths.

    ``gemm_floor_seconds_by_tp`` (Tier-1, bound side) stores SECONDS for a
    fixed large reference GEMM per TP size, per rank shard — time semantics,
    so ``timing_for_tp``'s linear 1/tp extrapolation is the physical floor
    direction for per-rank-sharded GEMM work in both directions (storing an
    aggregate-FLOPS rate instead would invert the extrapolation and make the
    bound inadmissible at unprobed TP sizes). Empty in the synthetic profile:
    the bound then falls back to the compute table through the same resolver.

    ``stage_cell_seconds`` (Tier-1) stores per-stage-layer
    seconds for measured ``(tp_size, link_class)`` cells — compute at that TP
    with its TP-group communication pattern. Partial by construction (a
    single-node box only yields INTRA_NODE cells); the scoring side resolves
    it through ``perf_models.resolve_stage_compute``, never directly, and the
    bound side lifts ``stage_unit_lb`` by the min over reachable links
    (``BoundsTables.build`` — the cell is the exact per-layer cost, so its
    min is an admissible floor).
    """

    compute_seconds_by_tp: Mapping[int, float] = field(default_factory=_default_compute)
    collective_seconds_by_tp: Mapping[int, float] = field(default_factory=_default_collective)
    p2p_seconds_by_link: Mapping[LinkClass, float] = field(default_factory=_default_p2p)
    migration_bandwidth_by_link: Mapping[LinkClass, float] = field(
        default_factory=_default_bandwidth
    )
    gemm_floor_seconds_by_tp: Mapping[int, float] = field(default_factory=dict)
    stage_cell_seconds: Mapping[tuple[int, LinkClass], float] = field(default_factory=dict)
    communicator_seconds: float = 0.0
    restart_seconds: float = 0.0
    warmup_seconds: float = 0.0
    recovery_time_lb: float = 0.0
    synthetic: bool = False

    def __post_init__(self) -> None:
        compute = {int(size): float(value) for size, value in self.compute_seconds_by_tp.items()}
        collective = {
            int(size): float(value) for size, value in self.collective_seconds_by_tp.items()
        }
        p2p = {LinkClass(link): float(value) for link, value in self.p2p_seconds_by_link.items()}
        bandwidth = {
            LinkClass(link): float(value)
            for link, value in self.migration_bandwidth_by_link.items()
        }
        floor = {int(size): float(value) for size, value in self.gemm_floor_seconds_by_tp.items()}
        cells = {
            (int(size), LinkClass(link)): float(value)
            for (size, link), value in self.stage_cell_seconds.items()
        }
        if not compute or any(size <= 0 or value <= 0.0 for size, value in compute.items()):
            raise ValueError("compute timings must be positive and keyed by positive TP sizes")
        if any(size <= 0 or value < 0.0 for size, value in collective.items()):
            raise ValueError("collective timings must be non-negative")
        if set(bandwidth) != set(LinkClass) or any(value <= 0.0 for value in bandwidth.values()):
            raise ValueError("migration bandwidth must be positive for every link class")
        if any(size <= 0 or value <= 0.0 for size, value in floor.items()):
            raise ValueError("GEMM-floor timings must be positive and keyed by positive TP sizes")
        if any(size <= 0 or value <= 0.0 for (size, _), value in cells.items()):
            raise ValueError("stage-cell timings must be positive with positive TP sizes")
        timing_values = (
            *p2p.values(),
            self.communicator_seconds,
            self.restart_seconds,
            self.warmup_seconds,
            self.recovery_time_lb,
        )
        if any(not math.isfinite(value) or value < 0.0 for value in timing_values):
            raise ValueError("primitive timings must be finite and non-negative")
        object.__setattr__(self, "compute_seconds_by_tp", compute)
        object.__setattr__(self, "collective_seconds_by_tp", collective)
        object.__setattr__(self, "p2p_seconds_by_link", p2p)
        object.__setattr__(self, "migration_bandwidth_by_link", bandwidth)
        object.__setattr__(self, "gemm_floor_seconds_by_tp", floor)
        object.__setattr__(self, "stage_cell_seconds", cells)

    def bw_for_link(self, link: LinkClass) -> float:
        """Return measured effective migration bandwidth for ``link``."""

        return self.migration_bandwidth_by_link[LinkClass(link)]

    @classmethod
    def synthetic_default(cls, tp_sizes: tuple[int, ...] = (1,)) -> "PrimitiveProfile":
        """Return a deterministic no-GPU profile for disabled profiling."""

        sizes = tuple(sorted(set(tp_sizes))) or (1,)
        return cls(
            compute_seconds_by_tp={size: 1.0 / size for size in sizes},
            collective_seconds_by_tp={size: 0.01 * max(0, size - 1) for size in sizes},
            synthetic=True,
        )


class PrimitiveProfiler:
    """Measure compute and collectives in a rank-independent fixed order.

    Every rank derives the same sorted schedule from ``profile_groups`` and
    invokes the same collective sequence. Process groups are explicit inputs;
    this module never reads global groups from ``parallel_state``.
    """

    def __init__(
        self,
        topology: PhysicalTopology,
        *,
        profile_groups: Mapping[str, Any],
        rank: int,
        device: Any,
        iters: int = 5,
        enabled: bool = True,
        sync_group: Any | None = None,
        gemm_dtype: torch.dtype = torch.bfloat16,
        stage_shape: tuple[int, int, int] | None = None,
    ) -> None:
        if iters <= 0:
            raise ValueError("iters must be positive")
        self.topology = topology
        self.profile_groups = dict(profile_groups)
        self.rank = rank
        self.device = device
        self.iters = iters
        self.enabled = enabled
        self.sync_group = sync_group
        # C1': the GEMM probes (compute and floor) share ONE dtype — the
        # training recipe's — so ``timing_for_tp``'s nearest-size fallback
        # never interpolates across recipes.
        self.gemm_dtype = gemm_dtype
        self.stage_shape = stage_shape

    def _collective_schedule(self) -> tuple[tuple[str, Any], ...]:
        """Return the identical, deterministic collective schedule for every rank."""

        return tuple(sorted(self.profile_groups.items(), key=lambda item: item[0]))

    @staticmethod
    def _is_link_group(name: str) -> bool:
        return name.startswith("link-")

    @staticmethod
    def _tp_size_from_name(name: str) -> int:
        """Parse the TP size encoded in the group name — the only rank-independent source.

        A handle lookup (``dist.get_world_size(group)``) diverges across ranks
        whenever membership is partial: link-pair non-members receive
        ``GroupMember.NON_GROUP_MEMBER``, whose world size is -1, which would
        poison the cross-rank sync tensors in ``run``.
        """

        match = re.search(r"(?:tp[:_-]?)(\d+)", name.lower())
        if match:
            return int(match.group(1))
        raise ValueError(
            f"profile group name {name!r} must encode its TP size (e.g. 'tp-0002-0000') "
            "or start with 'link-' for p2p pair probes"
        )

    def _tp_sizes(self) -> tuple[int, ...]:
        return tuple(
            sorted(
                {
                    self._tp_size_from_name(name)
                    for name, _ in self._collective_schedule()
                    if not self._is_link_group(name)
                }
                or {1}
            )
        )

    def run(self) -> PrimitiveProfile:
        """Run primitive probes or return a deterministic synthetic profile."""

        tp_sizes = self._tp_sizes()
        if not self.enabled:
            return PrimitiveProfile.synthetic_default(tp_sizes)
        if not torch.cuda.is_available():
            raise RuntimeError("real recovery primitive profiling requires CUDA")

        compute: dict[int, float] = {}
        matrix_size = 512
        left = torch.randn((matrix_size, matrix_size), device=self.device, dtype=self.gemm_dtype)
        right = torch.randn_like(left)
        for tp_size in tp_sizes:
            torch.cuda.synchronize(self.device)
            start = time.perf_counter()
            for _ in range(self.iters):
                torch.matmul(left, right)
            torch.cuda.synchronize(self.device)
            compute[tp_size] = (time.perf_counter() - start) / self.iters / tp_size

        # Tier-1 GEMM floor probe (bound side): seconds for one LARGE
        # reference GEMM per rank shard, in the same dtype as the compute
        # probe. Time semantics: an unprobed TP size extrapolates through
        # timing_for_tp's linear 1/tp model, which is the physical floor for
        # sharded GEMM work — an aggregate-FLOPS encoding would extrapolate
        # the wrong way and overestimate stage times (inadmissible).
        floor: dict[int, float] = {}
        floor_size = 4096
        floor_left = torch.randn(
            (floor_size, floor_size), device=self.device, dtype=self.gemm_dtype
        )
        floor_right = torch.randn_like(floor_left)
        for tp_size in tp_sizes:
            torch.cuda.synchronize(self.device)
            start = time.perf_counter()
            for _ in range(self.iters):
                torch.matmul(floor_left, floor_right)
            torch.cuda.synchronize(self.device)
            floor[tp_size] = (time.perf_counter() - start) / self.iters / tp_size

        collective: dict[int, float] = {}
        tensor = torch.ones(1 << 18, device=self.device, dtype=torch.float32)
        # All ranks execute this exact sorted loop. A NON_GROUP_MEMBER sentinel
        # is intentionally skipped identically at the call site that supplied
        # it, and ``link-`` pairs are p2p probes rather than TP groups, so they
        # contribute no collective timing and no TP size.
        for name, group in self._collective_schedule():
            if self._is_link_group(name):
                continue
            tp_size = self._tp_size_from_name(name)
            if group is None or group == dist.GroupMember.NON_GROUP_MEMBER:
                collective.setdefault(tp_size, 0.0)
                continue
            torch.cuda.synchronize(self.device)
            start = time.perf_counter()
            for _ in range(self.iters):
                dist.all_reduce(tensor, group=group)
            torch.cuda.synchronize(self.device)
            elapsed = (time.perf_counter() - start) / self.iters
            collective[tp_size] = max(collective.get(tp_size, 0.0), elapsed)

        for tp_size in tp_sizes:
            collective.setdefault(tp_size, 0.0)

        # Tier-1 stage-cell probes (scoring only): per-stage-layer seconds for
        # every (tp_size, link_class) cell realizable from the TP groups —
        # compute at that TP with its group's communication pattern. Partial
        # by construction (a single-node box yields only INTRA_NODE cells);
        # consumers resolve through perf_models.resolve_stage_compute.
        cells: dict[tuple[int, LinkClass], float] = {}
        if self.stage_shape is not None:
            hidden, ffn, _layers = self.stage_shape
            for name, group in self._collective_schedule():
                if self._is_link_group(name):
                    continue
                if group is None or group == dist.GroupMember.NON_GROUP_MEMBER:
                    continue
                tp_size = self._tp_size_from_name(name)
                if ffn % tp_size:
                    continue  # the stage shape does not shard over this TP size
                members = tuple(dist.get_process_group_ranks(group))
                link = max(
                    (self.topology.link_class(a, b) for a in members for b in members if a < b),
                    default=LinkClass.INTRA_NODE,
                )
                weight_left = torch.randn(
                    (hidden, ffn // tp_size), device=self.device, dtype=self.gemm_dtype
                )
                weight_right = torch.randn(
                    (ffn // tp_size, hidden), device=self.device, dtype=self.gemm_dtype
                )
                activation = torch.randn(
                    (hidden, hidden), device=self.device, dtype=self.gemm_dtype
                )
                torch.cuda.synchronize(self.device)
                start = time.perf_counter()
                for _ in range(self.iters):
                    value = (activation @ weight_left) @ weight_right
                    dist.all_reduce(value, group=group)
                torch.cuda.synchronize(self.device)
                elapsed = (time.perf_counter() - start) / self.iters
                cells[(tp_size, link)] = max(cells.get((tp_size, link), 0.0), elapsed)

        p2p_seconds = {link: 0.0 for link in LinkClass}
        probed_links: set[LinkClass] = set()
        bandwidth = dict(_default_bandwidth())
        send_tensor = torch.ones(1 << 18, device=self.device, dtype=torch.float32)
        recv_tensor = torch.empty_like(send_tensor)
        # Tier-1 large-message round: migration moves whole shards, so the
        # bandwidth table carries the ~64 MiB rate; the 1 MiB round above
        # keeps owning the p2p latency.
        large_elements = (1 << 26) // 4
        large_send = torch.ones(large_elements, device=self.device, dtype=torch.float32)
        large_recv = torch.empty_like(large_send)
        for name, group in self._collective_schedule():
            if not name.startswith("link-"):
                continue
            if group is None or group == dist.GroupMember.NON_GROUP_MEMBER:
                continue
            members = tuple(dist.get_process_group_ranks(group))
            if len(members) != 2:
                continue
            left, right = members
            link = self.topology.link_class(left, right)
            dist.barrier(group=group)
            torch.cuda.synchronize(self.device)
            start = time.perf_counter()
            for _ in range(self.iters):
                if self.rank == left:
                    send_request = dist.isend(send_tensor, dst=right, group=group)
                    recv_request = dist.irecv(recv_tensor, src=right, group=group)
                else:
                    recv_request = dist.irecv(recv_tensor, src=left, group=group)
                    send_request = dist.isend(send_tensor, dst=left, group=group)
                send_request.wait()
                recv_request.wait()
            torch.cuda.synchronize(self.device)
            elapsed = (time.perf_counter() - start) / self.iters
            p2p_seconds[link] = max(p2p_seconds[link], elapsed)
            probed_links.add(link)
            dist.barrier(group=group)
            torch.cuda.synchronize(self.device)
            start = time.perf_counter()
            for _ in range(max(1, self.iters // 5)):
                if self.rank == left:
                    send_request = dist.isend(large_send, dst=right, group=group)
                    recv_request = dist.irecv(large_recv, src=right, group=group)
                else:
                    recv_request = dist.irecv(large_recv, src=left, group=group)
                    send_request = dist.isend(large_send, dst=left, group=group)
                send_request.wait()
                recv_request.wait()
            torch.cuda.synchronize(self.device)
            large_elapsed = (time.perf_counter() - start) / max(1, self.iters // 5)
            bandwidth[link] = large_send.numel() * large_send.element_size() / large_elapsed
        if self.sync_group is not None and dist.is_initialized():
            keys = tuple(sorted(tp_sizes))
            values = torch.tensor(
                [
                    *(compute[key] for key in keys),
                    *(collective[key] for key in keys),
                    *(floor[key] for key in keys),
                ],
                device=self.device,
                dtype=torch.float64,
            )
            dist.all_reduce(values, op=dist.ReduceOp.MAX, group=self.sync_group)
            compute = {key: values[index].item() for index, key in enumerate(keys)}
            collective = {key: values[len(keys) + index].item() for index, key in enumerate(keys)}
            floor = {key: values[2 * len(keys) + index].item() for index, key in enumerate(keys)}
            # Cells are probed per TP group, so every rank holds a different
            # key subset: gather the dicts and merge per key (see
            # ``merge_cell_measurements``) instead of a positional reduction.
            # No ``device=`` pin: this torch build's ``all_gather_object``
            # does not take one, and the object collective resolves the
            # current CUDA device, which torchrun has already set per rank.
            gathered_cells: list = [None] * dist.get_world_size(group=self.sync_group)
            dist.all_gather_object(gathered_cells, cells, group=self.sync_group)
            cells = merge_cell_measurements(cells, gathered_cells)
            # Unprobed entries join the reduction as latency 0.0 (loses every
            # MAX) and bandwidth +inf (loses every MIN), and the probed mask is
            # reduced with them: link pairs are held by two ranks only, so a
            # local mask would re-diverge the reduced values per rank below.
            link_values = torch.tensor(
                [
                    *(p2p_seconds[link] for link in LinkClass),
                    *(bandwidth[link] if link in probed_links else math.inf for link in LinkClass),
                    *(1.0 if link in probed_links else 0.0 for link in LinkClass),
                ],
                device=self.device,
                dtype=torch.float64,
            )
            dist.all_reduce(
                link_values[: len(LinkClass)], op=dist.ReduceOp.MAX, group=self.sync_group
            )
            dist.all_reduce(
                link_values[len(LinkClass) : 2 * len(LinkClass)],
                op=dist.ReduceOp.MIN,
                group=self.sync_group,
            )
            dist.all_reduce(
                link_values[2 * len(LinkClass) :], op=dist.ReduceOp.MAX, group=self.sync_group
            )
            p2p_seconds = {link: link_values[int(link)].item() for link in LinkClass}
            bandwidth = {link: link_values[len(LinkClass) + int(link)].item() for link in LinkClass}
            probed_links = {
                link
                for link in LinkClass
                if link_values[2 * len(LinkClass) + int(link)].item() > 0.5
            }
        # Link classes no ``link-`` group probed anywhere keep the nominal
        # defaults instead of a silently link-blind 0.0 latency / infinite
        # bandwidth; the mask is global, so every rank substitutes identically.
        default_p2p = _default_p2p()
        default_bandwidth = _default_bandwidth()
        p2p_seconds = {
            link: value if link in probed_links else default_p2p[link]
            for link, value in p2p_seconds.items()
        }
        bandwidth = {
            link: value if link in probed_links else default_bandwidth[link]
            for link, value in bandwidth.items()
        }
        return PrimitiveProfile(
            compute_seconds_by_tp=compute,
            collective_seconds_by_tp=collective,
            p2p_seconds_by_link=p2p_seconds,
            migration_bandwidth_by_link=bandwidth,
            gemm_floor_seconds_by_tp=floor,
            stage_cell_seconds=cells,
            communicator_seconds=max(collective.values(), default=0.0),
            restart_seconds=sum(compute.values()) / max(1, len(compute)),
            warmup_seconds=2.0 * sum(compute.values()) / max(1, len(compute)),
        )


__all__ = [
    "GEMM_FLOOR_REF_FLOPS",
    "PrimitiveProfile",
    "PrimitiveProfiler",
    "apply_fault_injection_calibration",
    "merge_cell_measurements",
]
