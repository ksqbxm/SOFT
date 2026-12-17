"""Budgeted recovery search over legal local surgeries.

Search orders distinct template placements by an admissible objective bound.
An explicitly supplied universe supports exhaustive CPU replay.
The cap-check allocator determines microbatches for every evaluated structure.
"""

import itertools
import math
import time
from dataclasses import dataclass, field, replace

from ..nonuniform_parallel_layout import (
    NonuniformParallelLayout,
    rank_ownership_index,
    rebuild_target_replica_ids,
)
from ..nonuniform_parallel_migration import (
    MigrationPlan,
    _alive_old_owners,
    _plan_segments,
)
from .capcheck import ReplicaTimeModel, allocate_microbatches
from .layout_gen import layout_from_spec
from .objective import ExponentialHazard
from .rmodel import (
    BwTrack,
    replica_time_linear,
    segment_bytes,
    t_rec_capcheck,
    t_tr_cut,
)
from .templates import (
    canonical_spec,
    cost_repartitions,
    drop_damaged,
    global_uniform_repairs,
    proportional_shrink_idle,
    shrink_idle,
    surgical_candidates,
)


@dataclass
class SearchConfig:
    budget_ms: float = 500.0
    ladder_rungs: int = 6  # retained for compatibility with offline replay configurations
    near_tie_sigma: float = 0.0  # residual sigma; 0 disables the near-tie stop
    max_evaluations: int | None = None
    calibration: str = "unavailable"
    recovery_limit_bytes: float | None = None
    global_uniform: bool = False
    initial_pp: int = 8
    allow_node0_idle: bool = False
    force_uniform_pp: int | None = None
    bounded_wave_bytes: int = 0


@dataclass(frozen=True)
class CandidateEval:
    spec: tuple
    layout: NonuniformParallelLayout
    q: float
    r: float
    j: float
    t_rec: float
    t_tr: float
    microbatches: tuple
    healthy_ids: frozenset
    recovery_microbatches: tuple
    # Search-internal plan over the layer-folded schema (segments only);
    # compiler.decide builds the full MigrationPlan for the winner.
    migration_plan: object = None
    q_components: dict | None = None
    r_components: dict | None = None

    @property
    def key(self) -> tuple:
        return self.spec


@dataclass
class SearchOutcome:
    best: CandidateEval | None
    evaluated: int
    skipped_by_pruning: int
    rungs_pruned: int
    warm_start_incumbent_j: float | None
    elapsed_ms: float
    near_tie_stopped: bool = False
    truncated: bool = False
    remaining_classes: tuple = ()
    counts_by_class: dict = field(default_factory=dict)
    candidates: list = field(default_factory=list)
    generated: int = 0
    remaining_upper_j: float = 0.0
    stop_reason: str = ""
    recovery_filtered: int = 0
    min_rejected_recovery_peak_bytes: int | None = None
    directed_smoke: bool = False

    def certificate(self, horizon):
        """Normalize J and U by the same H(0) to express both in samples/s."""
        value = self.best.j if self.best else None
        gap = None if not value else max(0., (self.remaining_upper_j - value) / value)
        return dict(generated=self.generated, stop_reason=self.stop_reason,
                    proof_scope="directed_smoke" if self.directed_smoke else "template_pool",
                    recovery_filtered=self.recovery_filtered,
                    min_rejected_recovery_peak_bytes=self.min_rejected_recovery_peak_bytes,
                    Q_star=value / horizon if value is not None else None,
                    U=self.remaining_upper_j / horizon, remaining_upper_j=self.remaining_upper_j,
                    optimality_gap=None if self.directed_smoke else gap,
                    proven_optimal=None if self.directed_smoke else bool(value and not self.truncated and gap == 0))


def _staging_bytes(plan, weights, source_tp, target_tp):
    """Mirror contiguous dense shards in launch_async_segments, not bytes on the wire."""
    donor, intra, local = {}, {}, {}
    for seg in plan.segments:
        axis = seg.partition_dim
        if axis is None:
            continue
        src, dst = seg.source_rank, seg.target_rank
        width = seg.reduced_axis_length * seg.partition_stride
        size = seg.logical_shape[axis]
        partial_src = width * source_tp[src] != size
        if src == dst:
            # SELF copies one state tensor at a time, never a folded layer bundle.
            if partial_src:
                local[src] = max(local.get(src, 0), segment_bytes(seg, dtype_bytes=4))
            continue
        partial_dst = width * target_tp[dst] != size
        if not (partial_src or partial_dst):
            continue
        phase = donor if seg.source_class == "donor" else intra
        nbytes = segment_bytes(seg) * weights.get(seg.semantic_id, 1)
        if partial_src:
            phase[src] = phase.get(src, 0) + nbytes
        if partial_dst and (seg.partition_stride != 1 or axis != 0):
            phase[dst] = phase.get(dst, 0) + nbytes
    return {r: max(donor.get(r, 0), intra.get(r, 0) + local.get(r, 0))
            for r in donor.keys() | intra.keys() | local.keys()}


class RecoverySearch:
    """One search over one fault context."""

    def __init__(
        self,
        *,
        source,
        failed_ranks,
        param_schema,
        checker,
        qmodel,
        rmodel,
        hazard,
        bw_lb: BwTrack,
        mode: str,
        legal_tps,
    ):
        self.source = source
        self.failed_ranks = frozenset(failed_ranks)
        self.param_schema = param_schema
        self.checker = checker
        self.qmodel = qmodel
        self.rmodel = rmodel
        self.hazard = hazard
        self.bw_lb = bw_lb
        self.mode = mode  # "certified" | "calibrated"
        self.legal_tps = tuple(legal_tps)
        self.gbs = checker.global_batch_size
        self.mbs = checker.micro_batch_size
        # Migration-plan inputs shared by every candidate: the surviving old
        # owners (indexed once), and the decoder semantics grouped per layer
        # by (layer-free path, spec) for layer folding.
        self._alive_by_unavailable = {}
        self._plans = {}
        self._stage_params = {}
        self._source_tp = {r: s.tp_size for rep in source.replicas for s in rep.stages for r in s.tp_ranks}
        self._unfolded_schema = {}
        self._decoder_by_layer = {}
        for semantic, spec in param_schema.items():
            if semantic.component != "decoder":
                self._unfolded_schema[semantic] = spec
                continue
            path = semantic.parameter_path.replace(f"layers.{semantic.layer_id}.", "", 1)
            self._decoder_by_layer.setdefault(semantic.layer_id, []).append(
                ((path, spec), semantic)
            )
        self._source_cuts = frozenset(
            cut
            for replica in source.replicas
            for stage in replica.stages
            for cut in (stage.layer_start, stage.layer_end)
        )

    # -- universe -----------------------------------------------------------

    def enumerate_all_layouts(self, *, layer_choices=None):
        """Every legal structure over the survivors (mb split solved later)."""
        survivors = tuple(sorted(self.checker.survivors))
        num_layers = self.source.num_layers
        parts = tuple(layer_choices) if layer_choices else tuple(
            range(1, num_layers + 1)
        )
        microbatches_total = self.gbs // self.mbs

        def stage_groups(ranks):
            if not ranks:
                yield ()
                return
            for size in sorted({t for t in self.legal_tps if t <= len(ranks)}):
                for first in itertools.combinations(ranks, size):
                    rest = tuple(r for r in ranks if r not in first)
                    for tail in stage_groups(rest):
                        yield (first,) + tail

        def replica_splits(groups):
            n = len(groups)
            for mask in range(1 << (n - 1)):
                bounds = [0] + [i + 1 for i in range(n - 1) if mask >> i & 1] + [n]
                yield tuple(
                    tuple(groups[bounds[k]:bounds[k + 1]]) for k in range(len(bounds) - 1)
                )

        def layer_cuts(num_stages):
            yield from itertools.combinations(range(1, num_layers), num_stages - 1)

        def compositions(total, parts_count):
            if parts_count == 1:
                yield (total,)
                return
            for head in range(1, total - parts_count + 2):
                for tail in compositions(total - head, parts_count - 1):
                    yield (head,) + tail

        seen_canonical = set()

        def canonical_key(spec):
            # Ownership is replica-id agnostic (layout.py rank_ownership):
            # replicas differing only by order are the same strategy.
            return tuple(sorted(
                (tuple((s[0], s[1], s[2]) for s in stages), mb)
                for _rid, mb, stages in spec
            ))

        for groups in stage_groups(survivors):
            for replicas in replica_splits(groups):
                cut_options = [
                    list(layer_cuts(len(run))) for run in replicas
                ]
                if any(not opts for opts in cut_options):
                    continue
                for cuts in itertools.product(*cut_options):
                    replica_stage_specs = []
                    for run, cut in zip(replicas, cuts):
                        bounds = (0,) + cut + (num_layers,)
                        replica_stage_specs.append(
                            tuple(
                                (bounds[i], bounds[i + 1], len(run[i]), tuple(run[i]))
                                for i in range(len(run))
                            )
                        )
                    num_replicas = len(replicas)
                    if num_replicas > microbatches_total:
                        continue
                    # canonical even split; cap-check refines at evaluation
                    base, extra = divmod(microbatches_total, num_replicas)
                    mb = tuple(
                        base + 1 if i < extra else base
                        for i in range(num_replicas)
                    )
                    spec = tuple(
                        (idx, mb[idx], replica_stage_specs[idx])
                        for idx in range(num_replicas)
                    )
                    key = canonical_key(spec)
                    if key in seen_canonical:
                        continue
                    seen_canonical.add(key)
                    yield spec

    # -- evaluation ---------------------------------------------------------

    def _folded_schema(self, layout):
        """Layer-folded schema and per-representative weights for ``layout``.

        Between consecutive stage boundaries of the source and ``layout``,
        every decoder layer has the same owners on both sides, so layers
        whose parameters share (layer-free path, spec) route identically;
        the lowest such layer stands for all of them with weight = count.
        The transfer cut has no per-segment constant, so the weighted bytes
        are exact. Non-decoder semantics are never folded.
        """
        cuts = sorted(
            self._source_cuts
            | {
                cut
                for replica in layout.replicas
                for stage in replica.stages
                for cut in (stage.layer_start, stage.layer_end)
            }
        )
        schema = dict(self._unfolded_schema)
        weights = {}
        for lo, hi in zip(cuts, cuts[1:]):
            representative = {}
            for layer in range(lo, hi):
                for key, semantic in self._decoder_by_layer.get(layer, ()):
                    if key in representative:
                        weights[representative[key]] += 1
                    else:
                        representative[key] = semantic
                        schema[semantic] = self.param_schema[semantic]
                        weights[semantic] = 1
        return schema, weights

    def _local_params(self, stage):
        """Parameter count per TP rank, reusable across placements and allocations."""
        lo, hi, tp = stage.layer_start, stage.layer_end, stage.tp_size
        key = lo, hi, tp
        if key not in self._stage_params:
            self._stage_params[key] = sum(
                math.prod(spec.logical_shape) // (1 if spec.partition_dim is None else tp)
                for sid, spec in self.param_schema.items()
                if (sid.component == "decoder" and lo <= sid.layer_id < hi)
                or (sid.component == "embedding" and lo == 0)
                or (sid.component in ("output", "final_norm") and hi == self.source.num_layers)
            )
        return self._stage_params[key]

    def _streamed_peak(self, candidate, old_state, wave_bytes):
        """Chain workers retire sources after the final reader, before model setup.

        Allow the entire old and target parameter state to coexist during transport,
        except exact SELF aliases. No credit for the order of partial releases.
        The 2a29498 smoke envelope covers installation including migrated targets.
        """
        plan, weights = self._plan_for(candidate.layout)
        target_tp = {r: s.tp_size for rep in candidate.layout.replicas
                     for s in rep.stages for r in s.tp_ranks}
        aliases, peers = {}, {}
        for seg in plan.segments:
            src, dst = seg.source_rank, seg.target_rank
            if src != dst:
                continue
            axis = seg.partition_dim
            if axis is None or (self._source_tp[src] == target_tp[dst] and
                    seg.reduced_axis_length * seg.partition_stride * target_tp[dst] == seg.logical_shape[axis]):
                n = segment_bytes(seg) * weights.get(seg.semantic_id, 1)
                aliases[src] = aliases.get(src, 0) + n
        for src, dst in plan.source_pairs:
            peers.setdefault(src, set()).add(dst)
            peers.setdefault(dst, set()).add(src)
        peak, winners, components = -1, [], {}
        for replica in candidate.layout.replicas:
            rebuilt = replica.replica_id not in candidate.healthy_ids
            for stage in replica.stages:
                steady = math.ceil(self.checker.estimate_bytes(stage, replica))
                params = self._local_params(stage) if rebuilt else 0
                targets = params * 14
                # 24.82 B/parameter total, rounded up to the next whole byte.
                install_peak = (params * 2482 + 99) // 100
                for rank in stage.tp_ranks:
                    prior = old_state[rank]
                    retained = prior // 18 * 14 if rebuilt else prior
                    scratch = wave_bytes if rank in peers else 0
                    reused = aliases.get(rank, 0)
                    transfer = retained + targets - reused + scratch
                    size = max(steady, prior, transfer, install_peak)
                    if size < peak:
                        continue
                    if size > peak:
                        peak, winners = size, []
                    if not winners or rank < first:
                        first = rank
                        components = dict(peak_bytes=size, old_state_bytes=prior,
                                          source_after_grad_release_bytes=retained,
                                          new_state_bytes=params * 18, transfer_targets_bytes=targets,
                                          transfer_buffers_bytes=scratch, self_alias_bytes=reused,
                                          transfer_peak_bytes=transfer, install_peak_bytes=install_peak,
                                          steady_bytes=steady)
                    winners.append(rank)
        components["max_cross_node_peers"] = max(
            (sum(p // 8 != rank // 8 for p in ps) for rank, ps in peers.items()), default=0)
        return dict(predicted_recovery_peak_bytes=peak, recovery_peak_ranks=sorted(winners),
                    recovery_peak_components=components)

    def _recovery_peak(self, candidate, old_state):
        """Bound co-resident bytes per rank using the cached, layer-folded migration.

        Old training state (18 B/param) coexists with rebuilt transfer targets
        (14 B/param) and either installation (18 B/param) or staging
        allocations of one async phase. Wire traffic still determines R.
        """
        plan, weights = self._plan_for(candidate.layout)
        target_tp = {r: s.tp_size for rep in candidate.layout.replicas
                     for s in rep.stages for r in s.tp_ranks}
        buffers = _staging_bytes(plan, weights, self._source_tp, target_tp)
        peak, winners, components = -1, [], {}
        for replica in candidate.layout.replicas:
            rebuilt = replica.replica_id not in candidate.healthy_ids
            for stage in replica.stages:
                steady = math.ceil(self.checker.estimate_bytes(stage, replica))
                params = self._local_params(stage) if rebuilt else 0
                install, targets = params * 18, params * 14
                for rank in stage.tp_ranks:
                    prior, payload = old_state[rank], buffers.get(rank, 0)
                    size = max(steady, prior + targets + max(install, payload))
                    if size < peak:
                        continue
                    if size > peak:
                        peak, winners = size, []
                    if not winners or rank < first:
                        first = rank
                        components = dict(peak_bytes=size, old_state_bytes=prior, new_state_bytes=install,
                                          transfer_targets_bytes=targets, transfer_buffers_bytes=payload,
                                          steady_bytes=steady)
                    winners.append(rank)
        return dict(predicted_recovery_peak_bytes=peak, recovery_peak_ranks=sorted(winners),
                    recovery_peak_components=components)

    def _plan_for(self, layout):
        """``(folded plan, weights)`` for ``layout``, or None if unplannable.

        Cached per stage structure: routing does not depend on microbatches,
        so the cheap-bound skeleton and the evaluated layout share one entry.
        Unplannable results (build_migration_plan's ValueError cases) are
        cached too.
        """
        key = tuple(
            (
                replica.replica_id,
                tuple(
                    (s.layer_start, s.layer_end, s.tp_size, tuple(s.tp_ranks))
                    for s in replica.stages
                ),
            )
            for replica in layout.replicas
        )
        if key not in self._plans:
            self._plans[key] = self._build_plan(layout)
        return self._plans[key]

    def _build_plan(self, layout):
        # build_migration_plan's preconditions (each would raise ValueError).
        ranks = frozenset(layout.active_ranks)
        if (
            layout.num_layers != self.source.num_layers
            or ranks - frozenset(self.source.active_ranks)
            or ranks & self.failed_ranks
        ):
            return None
        schema, weights = self._folded_schema(layout)
        try:
            # Healthy replicas only receive local self segments (zero bytes).
            # Expand old owners only for semantics actually priced in this fold.
            healthy = self._healthy_ids(layout)
            changed = tuple(r for r in layout.replicas if r.replica_id not in healthy)
            segments = ()
            if changed:
                unavailable = frozenset(self.source.active_ranks) - ranks
                alive = self._alive_by_unavailable.setdefault(unavailable, {})
                missing = {k: v for k, v in schema.items() if k not in alive}
                if missing:
                    alive.update(_alive_old_owners(self.source, missing, unavailable))
                segments = tuple(_plan_segments(alive, NonuniformParallelLayout(changed), schema))
        except ValueError:
            return None
        plan = MigrationPlan(
            segments=segments,
            source_pairs=frozenset(
                (s.source_rank, s.target_rank) for s in segments if s.source_rank != s.target_rank
            ),
            old_layout_digest="",
            new_layout_digest="",
            param_schema_digest="",
        )
        return plan, weights

    def _healthy_ids(self, layout):
        rebuild = rebuild_target_replica_ids(self.source, layout)
        return frozenset(
            r.replica_id for r in layout.replicas if r.replica_id not in rebuild
        )

    def _linear_models(self, layout):
        models = []
        for replica in layout.replicas:
            taus = [
                self.qmodel.tau_of(
                    stage,
                    first=stage.local_stage_id == 0,
                    last=stage.local_stage_id == len(replica.stages) - 1,
                )
                for stage in replica.stages
            ]
            models.append(replica_time_linear(taus))
        return models

    def evaluate(self, spec, *, full: bool = True, microbatches=None) -> CandidateEval | None:
        """Exact evaluation: cap-check {b_i}, simulator Q, credited R."""
        num_replicas = len(spec)
        total = self.gbs // self.mbs
        if num_replicas > total:
            return None
        skeleton = layout_from_spec(
            [(rid, 1, stages) for rid, _mb, stages in spec]
        )
        models = self._linear_models(skeleton)
        alloc = allocate_microbatches(models, total) if microbatches is None else microbatches
        if len(alloc) != num_replicas:
            raise ValueError("expected one microbatch count per replica")
        layout = layout_from_spec(
            [
                (spec[idx][0], alloc[idx], spec[idx][2])
                for idx in range(num_replicas)
            ]
        )
        report = self.checker.check(layout)
        if not report.ok:
            return None
        planned = self._plan_for(layout)
        if planned is None:
            return None
        plan, weights = planned
        healthy = self._healthy_ids(layout)
        q_components = self.qmodel.step_components(layout)
        step = sum(q_components.values())
        q = self.gbs / step
        # Migration precedes a normal window on all target replicas. Charge
        # that window once and credit it once. Old donor-only measurements
        # and overlap coefficients do not describe this execution path.
        rmodel = replace(self.rmodel, rho_overlap=0.0)
        t_tr = self.rmodel.transfer_s(plan, weights, fallback_track=self.bw_lb)
        parts = rmodel.group_components(self.source, layout)
        r = rmodel.credited_r(
            world_s=parts["world_s"], w_var_s=parts["init_s"] + parts["abort_s"],
            t_rec=step, t_tr=t_tr, gbs=self.gbs, q=q,
        )
        parts.update(transfer_s=t_tr, recovery_step_s=step, overlap_s=0.,
                     extra_s=rmodel.z_i_s, credit_s=step, normal_recovery=True)
        j = q * self.hazard.h(r)
        return CandidateEval(
            spec=spec,
            layout=layout,
            q=q,
            r=r,
            j=j,
            t_rec=step,
            t_tr=t_tr,
            microbatches=tuple(alloc),
            healthy_ids=frozenset(healthy),
            recovery_microbatches=tuple(alloc),
            migration_plan=plan, q_components=q_components, r_components=parts,
        )

    def _lb_components(self, spec):
        """Bound an offline replay candidate before solving its final allocation.

        Batch-dependent memory is checked on the exact evaluation. The
        cap-check-optimal split of stage lower bounds applies to any split.
        """
        skeleton = layout_from_spec(spec)
        report = self.checker.check(skeleton, before_allocation=True)
        if not report.ok:
            return None
        planned = self._plan_for(skeleton)
        if planned is None:
            return None
        plan, weights = planned
        healthy = self._healthy_ids(skeleton)
        # Stage lower bounds for the zero-fill throughput cap below.
        models_lb = []
        for replica in skeleton.replicas:
            taus_lb = []
            for stage in replica.stages:
                lb = self.qmodel.stage_time_lb_of(
                    stage,
                    first=stage.local_stage_id == 0,
                    last=stage.local_stage_id == len(replica.stages) - 1,
                    core=self.qmodel.core,
                    workload=self.qmodel.workload,
                )
                taus_lb.append((lb, lb))
            models_lb.append(replica_time_linear(taus_lb))
        t_rec_lb = 0.0  # The normal step is fully credited.
        t_tr_lb = min(
            t_tr_cut(plan, self.bw_lb, weights),
            self.rmodel.transfer_s(plan, weights, fallback_track=self.bw_lb),
        )
        # Q upper bound: optimal-split physical lower bound in ZERO-FILL form.
        # The fill term is not a valid component of a SIMULATOR lower bound
        # (the 1F1B schedule overlaps the pipeline fill/drain that the linear
        # model charges for, so the evaluated q can exceed a fill-form q_ub).
        # Every stage processes all b microbatches in both directions, so the
        # simulator makespan is at least b * max_s(lb_f + lb_b) at ANY split;
        # the zero-fill cap-check optimum therefore strictly lower-bounds the
        # evaluated T_hat, i.e. q <= q_ub for every candidate (the rung
        # membership and the two-branch rung upper both rely on this).
        zero_fill = [ReplicaTimeModel(fill=0.0, per=m.per) for m in models_lb]
        _alloc_all, t_phys_opt = t_rec_capcheck(zero_fill, self.gbs // self.mbs)
        q_ub = self.gbs / t_phys_opt
        return {"spec": spec, "t_rec_lb": t_rec_lb, "t_tr_lb": t_tr_lb,
                "q_ub": q_ub, "healthy": bool(healthy)}

    # -- the search ---------------------------------------------------------

    def brute_force_best(self, *, universe=None):
        """Enumeration ground truth (E_S (c); oracle for the completeness test)."""
        specs = (
            [canonical_spec(s) for s in universe]
            if universe is not None
            else [canonical_spec(s) for s in self.enumerate_all_layouts()]
        )
        best = None
        cache = {}
        for spec in specs:
            if spec not in cache:
                cache[spec] = self.evaluate(spec)
            ev = cache[spec]
            if ev is not None and (best is None or ev.j > best.j):
                best = ev
        return best

    def _stage_cost(self, layers, width, first, last):
        return sum(model.for_stage(layers, width, first=first, last=last)
                   for model in (self.qmodel.tau_fwd, self.qmodel.tau_bwd))

    def _objective_upper(self, spec, *, oracle=False):
        """Upper bound J for any integer allocation with these stage services.

        For every stage s, a replica's duration T covers the initial upstream
        forwards, all b local forward/backward pairs, and the final upstream
        backwards. Hence T >= prefix_s + b * period_s. Sum the implied caps
        on b over replicas at their slowest stages, relaxing integrality.
        Use the actual scorer's services even when no FLOP floor is certified.
        """
        rate = 0.0
        fill = 0.0
        longest = 0.0
        for _rid, _mb, stages in spec:
            elapsed = period = prefix = 0.0
            for i, (lo, hi, tp, _) in enumerate(stages):
                duration = self._stage_cost(hi - lo, tp, i == 0, i == len(stages) - 1) * 1e-6
                if duration >= period:
                    period, prefix = duration, elapsed
                elapsed += duration
            rate += 1.0 / period
            fill += prefix / period
            longest = max(longest, elapsed)
        # Every replica gets at least one microbatch. Nonnegative transport
        # and exposed cross-layout waits can only increase this lower bound.
        lower = max(longest, (self.gbs // self.mbs + fill) / rate)
        # Round conservatively across the finite number of additions in a step.
        lower *= 1 - 1e-12 * (self.gbs // self.mbs + self.source.num_layers)
        lower += self.qmodel.baseline_sync_s(len(spec), spec=spec) + self.qmodel.t_residual_s
        recovery_lb = 0.0
        if oracle:
            # Explicit CPU universes can afford routing before simulation.
            # With zero overlap the one-step credit cancels exactly one
            # normal step. Only a transfer lower bound is needed here.
            bound = self._lb_components(spec)
            if bound is None:
                return 0.0
            recovery_lb = max(0.0, bound["t_tr_lb"] + self.rmodel.z_i_s - 1e-10)
        return self.gbs / lower * self.hazard.h(recovery_lb) if lower > 0 else float("inf")

    def _templates(self, config):
        node_size = self.checker.ranks_per_node
        failed = self.failed_ranks
        if config.global_uniform and 4 in self.legal_tps:
            for spec in global_uniform_repairs(
                self.source, failed, node_size, config.initial_pp, self._stage_cost, force_pp=config.force_uniform_pp
            ):
                yield "global_uniform_repair", spec
        if config.force_uniform_pp is not None:
            return
        yield from surgical_candidates(self.source, failed, legal_tps=self.legal_tps, ranks_per_node=node_size)
        for spec in drop_damaged(self.source, failed):
            yield "drop_replica", spec
        idle = config.allow_node0_idle
        for spec in shrink_idle(self.source, failed, self.legal_tps, node_size, allow_node0_idle=idle):
            yield "shrink_idle", spec
        for spec in proportional_shrink_idle(self.source, failed, self.legal_tps, node_size, allow_node0_idle=idle):
            yield "proportional_shrink_idle", spec

        cap_fn = getattr(self.checker.stage_memory_bytes, "layer_caps", None)

        def layer_caps(groups):
            return cap_fn(groups, self.checker.hbm_bytes_per_gpu) if cap_fn else None

        for spec in cost_repartitions(self.source, failed, self.legal_tps, node_size,
                                      self._stage_cost, lambda: False, layer_caps=layer_caps, allow_node0_idle=idle):
            yield "cost_repartition", spec

    def search(self, config: SearchConfig | None = None, *, universe=None, started_at=None) -> SearchOutcome:
        """Best-first over the finite template family and any supplied oracle specs."""
        config = config or SearchConfig()
        start = time.perf_counter() if started_at is None else started_at
        deadline = start + config.budget_ms / 1000
        outcome = SearchOutcome(None, 0, 0, 0, None, 0.0)
        if not self.checker.context_report().ok:
            outcome.stop_reason = "coverage_gap"
            outcome.elapsed_ms = (time.perf_counter() - start) * 1000
            return outcome

        if config.recovery_limit_bytes is not None:
            old_state = {rank: self._local_params(stage) * 18
                         for replica in self.source.replicas for stage in replica.stages
                         for rank in stage.tp_ranks}
        outcome.directed_smoke = config.force_uniform_pp is not None
        stream = self._templates(config)
        if universe is not None:
            stream = itertools.chain(stream, (("universe", spec) for spec in universe))
        # Complete the frontier before allowing a certificate. Canonical
        # dedup retains physical rank placement, not just TP widths.
        pool = {}
        for kind, spec in stream:
            outcome.counts_by_class.setdefault(kind, 0)
            # Placeholder MBs are ignored by allocate_microbatches. Retain all
            # physical placements and prefer the original strategy on duplicates.
            key = canonical_spec(spec)
            if config.global_uniform:
                key = tuple((rid, 1, stages) for rid, _mb, stages in key)
            if key in pool and pool[key] == "global_uniform_repair" and kind != "universe":
                pool[key] = kind
            else:
                pool.setdefault(key, kind)
        frontier = sorted(
            ((self._objective_upper(spec, oracle=kind == "universe"), kind, spec)
             for spec, kind in pool.items()), key=lambda item: -item[0],
        )
        outcome.generated = len(frontier)
        for index, (upper, kind, spec) in enumerate(frontier):
            outcome.remaining_upper_j = upper
            if config.max_evaluations is not None and outcome.evaluated >= config.max_evaluations:
                outcome.stop_reason = "evaluation_limit"
            elif outcome.best is not None and time.perf_counter() >= deadline:
                outcome.stop_reason = "deadline"
            elif outcome.best is not None and outcome.best.j >= upper:
                outcome.stop_reason = "bound"
                outcome.skipped_by_pruning = len(frontier) - index
                outcome.rungs_pruned = sum(k == "universe" for _, k, _ in frontier[index:])
                break
            if outcome.stop_reason in ("evaluation_limit", "deadline"):
                outcome.truncated = True
                outcome.remaining_classes = tuple(dict.fromkeys(k for _, k, _ in frontier[index:]))
                break
            evaluated = self.evaluate(spec)
            outcome.evaluated += 1
            outcome.counts_by_class[kind] += 1
            if evaluated is None:
                continue
            # Never let an infeasible high-J layout become the incumbent or
            # prune the lower-ranked feasible candidates behind it.
            recovery = {}
            if config.recovery_limit_bytes is not None:
                recovery = (self._streamed_peak(evaluated, old_state, config.bounded_wave_bytes)
                            if config.bounded_wave_bytes else self._recovery_peak(evaluated, old_state))
                transient = recovery["predicted_recovery_peak_bytes"]
                if transient > config.recovery_limit_bytes:
                    outcome.recovery_filtered += 1
                    lowest = outcome.min_rejected_recovery_peak_bytes
                    if lowest is None or transient < lowest:
                        outcome.min_rejected_recovery_peak_bytes = transient
                    continue
            layout = evaluated.layout
            peak = max((self.checker.estimate_bytes(stage, replica)
                        for replica in layout.replicas for stage in replica.stages),
                       default=None) if self.checker.stage_memory_bytes is not None else None
            outcome.candidates.append({
                **recovery,
                "kind": kind, "Q": evaluated.q, "R": evaluated.r, "J": evaluated.j,
                "upper_j": upper, "MTTI": self.hazard.h(0), "calibration": config.calibration,
                "layout": layout.to_dict(), "microbatches": evaluated.microbatches,
                "recovery_microbatches": evaluated.recovery_microbatches,
                "Q_components": evaluated.q_components, "R_components": evaluated.r_components,
                "predicted_step_s": self.gbs / evaluated.q, "predicted_peak_bytes": peak,
            })
            if outcome.best is None:
                outcome.warm_start_incumbent_j = evaluated.j
            if outcome.best is None or evaluated.j > outcome.best.j:
                outcome.best = evaluated
        else:
            outcome.remaining_upper_j = 0.0
            outcome.stop_reason = ("recovery_memory_filtered"
                                   if outcome.best is None and outcome.recovery_filtered else "exhausted")
        outcome.elapsed_ms = (time.perf_counter() - start) * 1000
        return outcome
