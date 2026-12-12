"""E1 grid layout generator (design doc §6 E1): set-cover over the stage grid.

Grid ``G = {(l, tp, first, last)}`` with layer choices from the design doc and
TP degrees from :func:`legal_tp_sizes` — the same D_legal constant the
surgical templates share. A grid point is coverable iff some embeddable legal
full layout contains a stage with exactly ``l`` layers at TP width ``tp``
whose replica-position role bits match.

Layout selection = set-cover: enumerate candidate layouts (structure by
construction, divisibility / rank-total / microbatch-sum / memory by filter),
compute each layout's cover set, then greedily choose a small family whose
union covers every coverable point. Points left uncovered are reported in two
buckets: memory-infeasible (the stage alone exceeds HBM at that TP width) and
structurally unreachable (e.g. a 36-layer stage can never be a *middle*
stage, because one replica covers exactly 36 layers).

The cover table doubles as a checker unit-test fixture (design doc §6 E1).
"""

from dataclasses import dataclass
from typing import Iterator

from megatron.core.nonuniform_parallel_layout import (NonuniformParallelLayout,
                                                      ReplicaPlan,
                                                      ReplicaStage)
from megatron.core.recovery_decision.legal_tp import legal_tp_sizes
from megatron.core.recovery_decision.model_shape import (
    ModelShape, replica_stage_memory_estimator, stage_memory_bytes)

GRID_LAYER_CHOICES = (4, 8, 9, 12, 18, 36)
DEFAULT_NUM_CALIBRATION_LAYOUTS = 3


@dataclass(frozen=True)
class StageGridPoint:
    """One E1 grid point: stage layer count, TP width, role bits."""

    layers: int
    tp: int
    first: int
    last: int


def grid_points(*, legal_tps) -> frozenset[StageGridPoint]:
    """The full grid: every (layer, tp) with all four role-bit combinations."""
    points = set()
    for layers in GRID_LAYER_CHOICES:
        for tp in legal_tps:
            for first in (0, 1):
                for last in (0, 1):
                    points.add(StageGridPoint(layers, tp, first, last))
    return frozenset(points)


@dataclass(frozen=True)
class _ReplicaShape:
    """One replica skeleton: ordered (layers, tp) stage pairs."""

    stages: tuple[tuple[int, int], ...]

    @property
    def rank_cost(self) -> int:
        return sum(tp for _, tp in self.stages)

    @property
    def key(self) -> tuple:
        return self.stages


def _replica_shapes(
    *,
    layer_choices,
    legal_tps,
    num_layers: int,
    rank_budget: int,
    model_shape: ModelShape,
    hbm_bytes: float,
    seq_length: int,
    mbs: int,
) -> list[_ReplicaShape]:
    """All memory-feasible replica skeletons covering [0, num_layers)."""
    layers_sorted = sorted(layer_choices)
    tps_sorted = sorted(legal_tps)
    shapes: set[tuple] = set()

    def recurse(rem_layers: int, rem_ranks: int, acc: tuple) -> None:
        if rem_layers == 0:
            shapes.add(acc)
            return
        for layers in layers_sorted:
            if layers > rem_layers:
                break
            for tp in tps_sorted:
                if tp > rem_ranks:
                    break
                first = len(acc) == 0
                last = layers == rem_layers
                if (
                    stage_memory_bytes(
                        layers, tp, first=first, last=last, model=model_shape,
                        seq_length=seq_length, micro_batch_size=mbs
                    )
                    > hbm_bytes
                ):
                    continue
                recurse(rem_layers - layers, rem_ranks - tp, acc + ((layers, tp),))

    recurse(num_layers, rank_budget, ())
    return sorted((_ReplicaShape(key) for key in shapes), key=lambda s: s.key)


def _even_split(total: int, parts: int) -> tuple[int, ...]:
    base, extra = divmod(total, parts)
    return tuple(base + 1 if idx < extra else base for idx in range(parts))


def enumerate_candidate_layouts(
    *,
    num_ranks: int,
    num_layers: int,
    model_dims,
    gbs: int,
    mbs: int,
    hbm_bytes: float,
    model_shape: ModelShape,
    layer_choices=GRID_LAYER_CHOICES,
    min_tp: int = 1,
    seq_length: int = 2048,
) -> Iterator[NonuniformParallelLayout]:
    """Every legal embeddable layout over grid-valued stage sizes.

    Deterministic: TP groups are packed largest first and replica
    skeletons assemble in canonical (sorted) multiset order.
    """
    if gbs % mbs != 0:
        raise ValueError(f"gbs ({gbs}) must be a multiple of mbs ({mbs})")
    microbatches_total = gbs // mbs
    legal_tps = tuple(
        tp for tp in legal_tp_sizes(
            hidden_size=model_dims.hidden_size,
            num_attention_heads=model_dims.num_attention_heads,
            ffn_hidden_size=model_dims.ffn_hidden_size,
            num_query_groups=model_dims.num_query_groups,
            padded_vocab_size=model_dims.padded_vocab_size,
        )
        if min_tp <= tp <= min(8, num_ranks)
    )
    shapes = _replica_shapes(
        layer_choices=layer_choices,
        legal_tps=legal_tps,
        num_layers=num_layers,
        rank_budget=num_ranks,
        model_shape=model_shape,
        hbm_bytes=hbm_bytes, seq_length=seq_length, mbs=mbs,
    )
    by_cost: dict[int, list[_ReplicaShape]] = {}
    for shape in shapes:
        by_cost.setdefault(shape.rank_cost, []).append(shape)

    def assemble(start_idx: int, rem_ranks: int, acc: list[_ReplicaShape]):
        if rem_ranks == 0:
            yield tuple(acc)
            return
        flat = [s for cost in sorted(by_cost) for s in by_cost[cost]]
        for idx in range(start_idx, len(flat)):
            shape = flat[idx]
            if shape.rank_cost > rem_ranks:
                continue
            acc.append(shape)
            yield from assemble(idx, rem_ranks - shape.rank_cost, acc)
            acc.pop()

    memory = replica_stage_memory_estimator(
        model_shape, num_layers, seq_length=seq_length, micro_batch_size=mbs
    )
    for combination in assemble(0, num_ranks, []):
        num_replicas = len(combination)
        if num_replicas > microbatches_total:
            continue
        microbatches = _even_split(microbatches_total, num_replicas)
        replicas = []
        # Place larger TP groups first so power-of-two widths never cross an 8-GPU node.
        groups = {}
        next_rank = 0
        for tp, rid, sid in sorted(
            ((tp, rid, sid) for rid, shape in enumerate(combination)
             for sid, (_, tp) in enumerate(shape.stages)), key=lambda item: -item[0]
        ):
            groups[rid, sid] = tuple(range(next_rank, next_rank + tp))
            next_rank += tp
        for replica_id, (shape, num_mb) in enumerate(zip(combination, microbatches)):
            stages = []
            layer_start = 0
            for local_stage_id, (layers, tp) in enumerate(shape.stages):
                ranks = groups[replica_id, local_stage_id]
                stages.append(
                    ReplicaStage(
                        local_stage_id=local_stage_id,
                        layer_start=layer_start,
                        layer_end=layer_start + layers,
                        tp_size=tp,
                        tp_ranks=ranks,
                        leader_rank=ranks[0],
                    )
                )
                layer_start += layers
            replicas.append(
                ReplicaPlan(
                    replica_id=replica_id,
                    stages=tuple(stages),
                    num_microbatches=num_mb,
                    ranks=tuple(
                        rank for stage in stages for rank in stage.tp_ranks
                    ),
                    pipeline_leaders=tuple(
                        stage.leader_rank for stage in stages
                    ),
                )
            )
        if all(
            memory.for_replica_stage(stage, replica) <= hbm_bytes
            for replica in replicas for stage in replica.stages
        ):
            yield NonuniformParallelLayout(replicas=tuple(replicas))


def cover_of(layout: NonuniformParallelLayout) -> frozenset[StageGridPoint]:
    """Grid points hit by one layout (stage role bits from replica position)."""
    points = set()
    for replica in layout.replicas:
        stages = replica.stages
        for idx, stage in enumerate(stages):
            points.add(
                StageGridPoint(
                    layers=stage.num_layers,
                    tp=stage.tp_size,
                    first=int(idx == 0),
                    last=int(idx == len(stages) - 1),
                )
            )
    return frozenset(points)


@dataclass(frozen=True)
class E1GridPlan:
    fitting_layouts: tuple[NonuniformParallelLayout, ...]
    calibration_layouts: tuple[NonuniformParallelLayout, ...]
    uncovered_points: frozenset[StageGridPoint]
    mem_infeasible_points: frozenset[StageGridPoint]

    @property
    def num_calibration_layouts(self) -> int:
        return len(self.calibration_layouts)


def generate_e1_grid_layouts(
    *,
    num_ranks: int,
    num_layers: int,
    model_dims,
    gbs: int,
    mbs: int,
    hbm_bytes: float,
    model_shape: ModelShape,
    layer_choices=GRID_LAYER_CHOICES,
    min_tp: int = 1,
    seq_length: int = 2048,
    num_calibration_layouts: int = DEFAULT_NUM_CALIBRATION_LAYOUTS,
) -> E1GridPlan:
    """Greedy set-cover family plus independent calibration layouts."""
    candidates = list(
        enumerate_candidate_layouts(
            num_ranks=num_ranks,
            num_layers=num_layers,
            model_dims=model_dims,
            gbs=gbs,
            mbs=mbs,
            hbm_bytes=hbm_bytes,
            model_shape=model_shape,
            layer_choices=layer_choices,
            min_tp=min_tp,
            seq_length=seq_length,
        )
    )
    covers = [cover_of(layout) for layout in candidates]

    legal_tps = tuple(
        tp
        for tp in legal_tp_sizes(
            hidden_size=model_dims.hidden_size,
            num_attention_heads=model_dims.num_attention_heads,
            ffn_hidden_size=model_dims.ffn_hidden_size,
            num_query_groups=model_dims.num_query_groups,
            padded_vocab_size=model_dims.padded_vocab_size,
        )
        if min_tp <= tp <= min(8, num_ranks)
    )
    all_points = grid_points(legal_tps=legal_tps)
    covered: set = set()
    for cover in covers:
        covered |= cover
    uncovered = all_points - covered
    mem_infeasible = frozenset(
        point
        for point in uncovered
        if stage_memory_bytes(
            point.layers,
            point.tp,
            first=bool(point.first),
            last=bool(point.last),
            model=model_shape, seq_length=seq_length, micro_batch_size=mbs,
        )
        > hbm_bytes
    )

    remaining = set(covered)
    chosen: list[int] = []
    while remaining:
        best = None
        for idx, cover in enumerate(covers):
            if idx in chosen:
                continue
            new = len(cover & remaining)
            if new == 0:
                continue
            rank = (-new, len(candidates[idx].replicas), idx)
            if best is None or rank < best[0]:
                best = (rank, idx)
        assert best is not None
        chosen.append(best[1])
        remaining -= covers[best[1]]

    # Redundancy pass: greedy can keep a layout whose points later choices
    # also cover; drop any chosen layout subsumed by the union of the rest.
    for idx in list(chosen):
        others = set()
        for other in chosen:
            if other != idx:
                others |= covers[other]
        if covers[idx] <= others:
            chosen.remove(idx)

    fitting = tuple(candidates[idx] for idx in sorted(chosen))
    chosen_keys = {str(candidates[idx].to_dict()) for idx in chosen}
    calibration_pool = [
        (int(layout.is_uniform), len(layout.replicas), idx)
        for idx, layout in enumerate(candidates)
        if str(layout.to_dict()) not in chosen_keys
    ]
    calibration = tuple(
        candidates[idx]
        for _, _, idx in sorted(calibration_pool)[:num_calibration_layouts]
    )
    return E1GridPlan(
        fitting_layouts=fitting,
        calibration_layouts=calibration,
        uncovered_points=frozenset(uncovered),
        mem_infeasible_points=mem_infeasible,
    )


def layout_from_spec(spec) -> NonuniformParallelLayout:
    """Build a layout from [(replica_id, mb, [(l0, l1, tp, ranks), ...])]."""
    return NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": replica_id,
                    "num_microbatches": num_microbatches,
                    "stages": [
                        {"layers": [l0, l1], "tp_size": tp, "ranks": list(ranks)}
                        for l0, l1, tp, ranks in stages
                    ],
                }
                for replica_id, num_microbatches, stages in spec
            ],
        }
    )
