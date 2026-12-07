"""Search layer (design doc §10-3): outer Q ladder + pruning + anytime.

Flow per one fault context:

1. gate — the coverage check (COVERAGE_GAP faults never enumerate);
2. decomposition — failed replicas must change, frozen replicas are the
   healthy contributor set H (ownership-identical replicas);
3. warm start — surgical templates score the first incumbent in
   milliseconds (plus the historical-incumbent cache hook);
4. anytime ladder — geometric throughput rungs over the members' ``q_ub``;
   a rung whose upper bound ``U = max(saturation_q * H(0), q_bar *
   H(m_low(q_bar)))`` (the two-branch supremum: membership certifies
   ``q <= q_ub <= q_bar`` only, never ``q >= a``) cannot beat the incumbent
   is skipped without evaluating its members; otherwise members get the
   full exact evaluation (migration plan + simulator + cap-check
   microbatch split + credited R);
5. LNS polish while budget remains; near-tie stop when the top-two gap sits
   inside the residual bootstrap interval.

The microbatch split is a solved subproblem, not an enumerated dimension:
given a stage structure, the steady-state {b_i} is the cap-check min-max
(§3-3 call point 1), so candidates are structures and evaluation assigns
{b_i} exactly.

Completeness semantics (§2-3): in certified mode — admissible lower bounds
throughout — the pruned search returns the enumeration optimum; in
calibrated mode completeness is empirical only (E_S search replay).
"""

import itertools
import math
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
from megatron.core.recovery_decision.capcheck import (
    ReplicaTimeModel, allocate_microbatches)
from megatron.core.recovery_decision.layout_gen import layout_from_spec
from megatron.core.recovery_decision.objective import ExponentialHazard
from megatron.core.recovery_decision.rmodel import (
    BwTrack,
    replica_time_linear,
    t_rec_capcheck,
    t_tr_cut,
)
from megatron.core.recovery_decision.templates import (
    canonical_spec, surgical_candidates)


@dataclass
class SearchConfig:
    budget_ms: float = 500.0
    ladder_rungs: int = 6
    near_tie_sigma: float = 0.0  # residual sigma; 0 disables the near-tie stop
    # Deterministic work cap (cheap-bound ingestion + ladder evaluations):
    # with every survivor deciding independently, the incumbent must not
    # depend on wall-clock cutoffs. The count binds first; budget_ms stays
    # the safety net.
    max_evaluations: int | None = None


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
    # Search-internal plan over the layer-folded schema (segments only);
    # compiler.decide builds the full MigrationPlan for the winner.
    migration_plan: object = None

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
        self._alive_old = _alive_old_owners(source, param_schema, self.failed_ranks)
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
            segments = tuple(_plan_segments(self._alive_old, layout, schema))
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
        if healthy_models:
            _alloc_h, t_rec = t_rec_capcheck(healthy_models, total)
        else:
            t_rec = 0.0
        t_tr = t_tr_cut(plan, self.bw_lb, weights) if self.mode == "certified" else max(
            t_tr_cut(plan, self.bw_lb, weights), 0.0
        )
        q = self.gbs / self.qmodel.t_hat(layout)
        r = self.rmodel.credited_r(
            w_var_s=0.0, t_rec=t_rec, t_tr=t_tr, gbs=self.gbs,
            q=q if healthy else None,
        )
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
            migration_plan=plan,
        )

    def _lb_components(self, spec):
        """Cheap lower-bound components for one spec (no simulator).

        The skeleton keeps the spec's own (canonical even) microbatch split so
        the structural checks apply; the physical Q upper bound then uses the
        CAP-CHECK-OPTIMAL split of the per-stage lower bounds, which is a
        valid lower bound of the evaluated T-hat at its own optimal split.
        """
        skeleton = layout_from_spec(spec)
        report = self.checker.check(skeleton)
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
        else:
            t_rec_lb = 0.0
        t_tr_lb = t_tr_cut(plan, self.bw_lb, weights)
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

    def search(self, config: SearchConfig | None = None, *, universe=None) -> SearchOutcome:
        config = config or SearchConfig()
        start = time.perf_counter()
        outcome = SearchOutcome(
            best=None, evaluated=0, skipped_by_pruning=0, rungs_pruned=0,
            warm_start_incumbent_j=None, elapsed_ms=0.0,
        )

        # ① gate
        if not self.checker.context_report().ok:
            return outcome

        # ③ warm start from surgical templates. The first feasible
        # incumbent is always evaluated (the anytime contract); the clock
        # and the evaluation cap bound the rest. Every warm-start evaluation
        # counts and is remembered, so the ladder never re-evaluates it.
        best = None
        evaluated_keys = set()
        for kind, spec in surgical_candidates(
            self.source, self.failed_ranks, legal_tps=self.legal_tps
        ):
            if best is not None and (time.perf_counter() - start) * 1e3 > config.budget_ms:
                break
            if (
                best is not None
                and config.max_evaluations is not None
                and outcome.evaluated >= config.max_evaluations
            ):
                break
            if spec in evaluated_keys:
                continue
            ev = self.evaluate(spec)
            outcome.evaluated += 1
            evaluated_keys.add(spec)
            if ev is not None and (best is None or ev.j > best.j):
                best = ev
        outcome.best = best
        outcome.warm_start_incumbent_j = best.j if best else None

        # ④ ladder over the cheap-bound universe
        # A caller-supplied universe may carry ``spec_of``'s nested-list form
        # (unhashable); the ladder keys specs by set membership, so ingest in
        # the canonical tupled form. ``enumerate_all_layouts`` already yields
        # tuples; canonical_spec is idempotent and keeps one ingestion shape.
        # The ingestion loop runs the cheap-bound pipeline per spec (checker +
        # migration plan) — the budget bounds it too, keeping whatever bounds
        # were ingested when it expires.
        specs = (
            [canonical_spec(s) for s in universe]
            if universe is not None
            else [canonical_spec(s) for s in self.enumerate_all_layouts()]
        )
        lb_records = []
        for spec in specs:
            if (time.perf_counter() - start) * 1e3 > config.budget_ms:
                break
            if (
                config.max_evaluations is not None
                and len(lb_records) >= config.max_evaluations
            ):
                break
            rec = self._lb_components(spec)
            if rec is not None:
                lb_records.append(rec)

        if not lb_records:
            outcome.elapsed_ms = (time.perf_counter() - start) * 1e3
            return outcome

        q_values = sorted(rec["q_ub"] for rec in lb_records)
        q_min, q_max = q_values[0], q_values[-1]
        if q_max <= q_min:
            rung_edges = [(q_min, q_max)]
        else:
            ratio = (q_max / q_min) ** (1.0 / config.ladder_rungs)
            edges = [q_min * ratio**i for i in range(config.ladder_rungs + 1)]
            edges[-1] = max(edges[-1], q_max)
            rung_edges = list(zip(edges, edges[1:]))

        incumbent = best
        for a, q_bar in reversed(rung_edges):
            if (time.perf_counter() - start) * 1e3 > config.budget_ms:
                break
            if (
                config.max_evaluations is not None
                and outcome.evaluated >= config.max_evaluations
            ):
                break
            members = [rec for rec in lb_records if a <= rec["q_ub"] <= q_bar + 1e-12]
            if not members:
                continue
            t_rec_lb = min(rec["t_rec_lb"] for rec in members)
            t_tr_lb = min(rec["t_tr_lb"] for rec in members)
            wall_lb = max(t_rec_lb, t_tr_lb)
            # Membership certifies only q <= q_ub <= q_bar, never q >= a:
            # a member's evaluated q can sit arbitrarily below its own q_ub
            # (the FLOPs bound ignores tau deltas, link latency and sync),
            # and J = q*h(r) is NOT monotone in q around the credit
            # saturation point (B/q >= R_wall => r = 0 => J = q*h(0)). The
            # sound rung upper is therefore the two-branch supremum: the
            # saturated branch caps J by the largest throughput that can
            # still saturate the credit at the wall lower bound; the
            # unsaturated branch is the region bound evaluated at the only
            # membership-certified ceiling, q_bar (credit B/q_bar).
            saturation_q = min(q_bar, self.gbs / wall_lb) if wall_lb > 0.0 else q_bar
            upper = max(
                saturation_q * self.hazard.h(0.0),
                q_bar * self.hazard.h(
                    self.bounds.region_m_low(
                        t_rec_lb=t_rec_lb, t_tr_lb=t_tr_lb, a=q_bar
                    )
                ),
            )
            if incumbent is not None and upper <= incumbent.j:
                outcome.rungs_pruned += 1
                outcome.skipped_by_pruning += sum(
                    1 for rec in members if rec["spec"] not in evaluated_keys
                )
                continue
            for rec in members:
                if rec["spec"] in evaluated_keys:
                    continue
                if (
                    config.max_evaluations is not None
                    and outcome.evaluated >= config.max_evaluations
                ):
                    break
                ev = self.evaluate(rec["spec"])
                outcome.evaluated += 1
                if ev is not None and (incumbent is None or ev.j > incumbent.j):
                    incumbent = ev
                    outcome.best = ev
                evaluated_keys.add(rec["spec"])
                if (time.perf_counter() - start) * 1e3 > config.budget_ms:
                    break

        # near-tie stop flag (informational in v1; bootstrap residual interval)
        if config.near_tie_sigma > 0 and outcome.best is not None:
            outcome.near_tie_stopped = False  # refined once E7 residuals exist
        outcome.elapsed_ms = (time.perf_counter() - start) * 1e3
        return outcome
