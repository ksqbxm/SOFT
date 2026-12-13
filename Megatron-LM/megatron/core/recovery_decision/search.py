"""Budgeted recovery search over legal local surgeries.

The online path seeds an incumbent from surgical candidates, ranks bounded
repartitions by calibrated stage bottlenecks and applies a streaming throughput
upper bound. An explicitly supplied universe supports exhaustive CPU replay.
The cap-check allocator determines microbatches for every evaluated structure.
"""

import itertools
import time
from dataclasses import dataclass, field

from megatron.core.nonuniform_parallel_layout import (
    NonuniformParallelLayout,
    rank_ownership_index,
    rebuild_target_replica_ids,
)
from megatron.core.nonuniform_parallel_migration import (
    MigrationPlan,
    _alive_old_owners,
    _plan_segments,
)
from megatron.core.recovery_decision.bounds import CreditBounds
from megatron.core.recovery_decision.capcheck import ReplicaTimeModel, allocate_microbatches
from megatron.core.recovery_decision.layout_gen import layout_from_spec
from megatron.core.recovery_decision.objective import ExponentialHazard
from megatron.core.recovery_decision.rmodel import (
    BwTrack,
    replica_time_linear,
    t_rec_capcheck,
    t_tr_cut,
)
from megatron.core.recovery_decision.templates import (
    canonical_spec,
    cost_repartitions,
    drop_damaged,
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
        self.bounds = CreditBounds(gbs=self.gbs)
        # Migration-plan inputs shared by every candidate: the surviving old
        # owners (indexed once), and the decoder semantics grouped per layer
        # by (layer-free path, spec) for layer folding.
        self._alive_by_unavailable = {}
        self._plans = {}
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

    def evaluate(self, spec, *, full: bool = True) -> CandidateEval | None:
        """Exact evaluation: cap-check {b_i}, simulator Q, credited R."""
        num_replicas = len(spec)
        total = self.gbs // self.mbs
        if num_replicas > total:
            return None
        skeleton = layout_from_spec(
            [(rid, 1, stages) for rid, _mb, stages in spec]
        )
        models = self._linear_models(skeleton)
        alloc = allocate_microbatches(models, total)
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
        healthy_models = [
            models[idx]
            for idx, replica in enumerate(layout.replicas)
            if replica.replica_id in healthy
        ]
        recovery_alloc = ()
        if healthy_models:
            recovery_alloc, t_rec = t_rec_capcheck(healthy_models, total)
            if self.rmodel.recovery_step_s is not None:
                t_rec = self.rmodel.recovery_step_s
        else:
            t_rec = 0.0
        t_tr = self.rmodel.transfer_s(plan, weights, fallback_track=self.bw_lb)
        q_components = self.qmodel.step_components(layout)
        q = self.gbs / sum(q_components.values())
        parts = self.rmodel.group_components(self.source, layout)
        r = self.rmodel.credited_r(
            world_s=parts["world_s"], w_var_s=parts["init_s"] + parts["abort_s"],
            t_rec=t_rec, t_tr=t_tr, gbs=self.gbs, q=q if healthy else None,
        )
        parts.update(transfer_s=t_tr, recovery_step_s=t_rec, overlap_s=self.rmodel.rho_overlap * min(t_rec, t_tr),
                     extra_s=self.rmodel.z_i_s, credit_s=self.gbs / q if healthy else 0.)
        j = q * self.hazard.h(r)
        return CandidateEval(
            spec=spec,
            layout=layout,
            q=q,
            r=r,
            j=j,
            t_rec=t_rec,
            t_tr=t_tr,
            microbatches=tuple(alloc),
            healthy_ids=frozenset(healthy),
            recovery_microbatches=tuple(recovery_alloc),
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
        # T_rec lower bound: stage lower bounds linearized, optimistic cap-check.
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
        healthy_lb = [
            models_lb[idx]
            for idx, replica in enumerate(skeleton.replicas)
            if replica.replica_id in healthy
        ]
        if healthy_lb:
            _alloc, t_rec_lb = t_rec_capcheck(healthy_lb, self.gbs // self.mbs)
            if self.rmodel.recovery_step_s is not None:
                t_rec_lb = self.rmodel.recovery_step_s
        else:
            t_rec_lb = 0.0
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

    def _objective_upper(self, spec, *, oracle):
        if oracle:
            bound = self._lb_components(spec)
            if bound is None:
                return 0.0
            q_ub = bound["q_ub"]
            wall_lb = max(bound["t_rec_lb"], bound["t_tr_lb"])
            # Lower throughput can saturate the one-step credit. Both
            # branches are necessary even when q_ub is admissible.
            saturation_q = min(q_ub, self.gbs / wall_lb) if wall_lb > 0 else q_ub
            r_lb = self.bounds.region_m_low(
                t_rec_lb=bound["t_rec_lb"], t_tr_lb=bound["t_tr_lb"], a=q_ub
            )
            return max(saturation_q * self.hazard.h(0), q_ub * self.hazard.h(r_lb))
        # Each stage must process every assigned microbatch in both
        # directions. Summed ideal bottleneck rates ignore fill and R.
        rates = []
        for _rid, _mb, stages in spec:
            bottleneck = max(
                self._stage_cost(hi - lo, tp, i == 0, i == len(stages) - 1)
                for i, (lo, hi, tp, _) in enumerate(stages)
            )
            rates.append(self.mbs * 1e6 / bottleneck)
        return sum(rates) * self.hazard.h(0)

    def search(self, config: SearchConfig | None = None, *, universe=None, started_at=None) -> SearchOutcome:
        """Evaluate a bounded online stream, or replay an explicit oracle universe."""
        config = config or SearchConfig()
        start = time.perf_counter() if started_at is None else started_at
        deadline = start + config.budget_ms / 1000
        outcome = SearchOutcome(None, 0, 0, 0, None, 0.0)
        if not self.checker.context_report().ok:
            outcome.elapsed_ms = (time.perf_counter() - start) * 1000
            return outcome
        def stop():
            return outcome.best is not None and time.perf_counter() >= deadline

        node_size = self.checker.ranks_per_node
        # A/B/C and replica removal seed the incumbent before cost-guided variants.
        # Search the finite template pool online. Exhaustive enumeration is an
        # explicit offline oracle only.
        def surgical(kind):
            return (spec for _name, spec in surgical_candidates(
                self.source, self.failed_ranks, legal_tps=self.legal_tps, ranks_per_node=node_size, only_kind=kind,
            ))

        cap_fn = getattr(self.checker.stage_memory_bytes, "layer_caps", None)

        def layer_caps(groups):
            return cap_fn(groups, self.checker.hbm_bytes_per_gpu) if cap_fn else None

        classes = [
            (kind, surgical(kind), cap)
            for kind, cap in (("tp_shrink", 4), ("boundary_recut", 4), ("replica_rearrange", 4), ("joint_repair", 8))
        ]
        classes.extend([
            ("drop_replica", drop_damaged(self.source, self.failed_ranks), 1),
            ("shrink_idle", shrink_idle(self.source, self.failed_ranks, self.legal_tps, node_size), 1),
            ("cost_repartition", cost_repartitions(self.source, self.failed_ranks, self.legal_tps,
                                                   node_size, self._stage_cost, stop, layer_caps=layer_caps), 8),
        ])
        if universe is not None:
            classes.append(("universe", iter(universe), None))

        seen = set()
        for index, (kind, stream, limit) in enumerate(classes):
            outcome.counts_by_class[kind] = 0
            stream = itertools.islice(stream, limit)
            while True:
                count_limited = config.max_evaluations is not None and outcome.evaluated >= config.max_evaluations
                if stop() or (outcome.best is not None and count_limited):
                    outcome.truncated = True
                    break
                spec = next(stream, None)
                if spec is None:
                    break
                if stop():
                    outcome.truncated = True
                    break
                spec = canonical_spec(spec)
                if spec in seen:
                    continue
                seen.add(spec)
                if outcome.best and self._objective_upper(spec, oracle=kind == "universe") < outcome.best.j:
                    outcome.skipped_by_pruning += 1
                    if kind == "universe":
                        outcome.rungs_pruned += 1
                    continue
                evaluated = self.evaluate(spec)
                outcome.evaluated += 1
                outcome.counts_by_class[kind] += 1
                if evaluated is None:
                    continue
                layout = evaluated.layout
                peak = max((self.checker.estimate_bytes(stage, replica)
                            for replica in layout.replicas for stage in replica.stages),
                           default=None) if self.checker.stage_memory_bytes is not None else None
                outcome.candidates.append({
                    "kind": kind, "Q": evaluated.q, "R": evaluated.r, "J": evaluated.j,
                    "MTTI": self.hazard.h(0), "calibration": config.calibration,
                    "layout": layout.to_dict(), "microbatches": evaluated.microbatches,
                    "recovery_microbatches": evaluated.recovery_microbatches,
                    "Q_components": evaluated.q_components, "R_components": evaluated.r_components,
                    "predicted_step_s": self.gbs / evaluated.q, "predicted_peak_bytes": peak,
                })
                if outcome.best is None:
                    outcome.warm_start_incumbent_j = evaluated.j
                if outcome.best is None or evaluated.j > outcome.best.j:
                    outcome.best = evaluated
            if outcome.truncated or stop():
                outcome.truncated = True
                outcome.remaining_classes = tuple(name for name, _, _ in classes[index:])
                break
        outcome.elapsed_ms = (time.perf_counter() - start) * 1000
        return outcome
