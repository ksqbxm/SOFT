"""build_migration_plan speed-ups must be output-identical (pure CPU).

The reference below is the pre-speed-up planner (every target scans every
surviving old owner) kept verbatim; the live planner must match it on
segments, source pairs, digests and summary, and raise the same ValueError
on the same inputs.
"""

import random

from megatron.core.nonuniform_parallel_migration import (
    DONOR, MigrationPlan, ParameterSemanticId, ParameterSpec, ShardSegment,
    _build_ownership, _select_source, _source_class, build_migration_plan,
    layout_digest, param_schema_digest)
from recovery_decision_test_utils import layout_from_spec, param_schema_for_layers

NUM_LAYERS = 6


def _ref_plan_semantic_for_target(target, old_owners, target_replica_ranks):
    target_lo, target_hi = target.reduced_range()
    if target_hi <= target_lo:
        return []
    overlaps = []
    for source in old_owners:
        source_lo, source_hi = source.reduced_range()
        lo = max(target_lo, source_lo)
        hi = min(target_hi, source_hi)
        if hi > lo:
            overlaps.append((source, lo, hi))
    boundaries = sorted(
        {target_lo, target_hi} | {lo for _, lo, _ in overlaps} | {hi for _, _, hi in overlaps}
    )
    chosen = []
    for lo, hi in zip(boundaries, boundaries[1:]):
        covering = [source for source, s_lo, s_hi in overlaps if s_lo <= lo and hi <= s_hi]
        if not covering:
            raise ValueError(
                f"no surviving source or donor covers {target.semantic_id} reduced "
                f"range [{lo}, {hi}) for target rank {target.global_rank}"
            )
        best = _select_source(covering, target, target_replica_ranks)
        if chosen and chosen[-1][0].global_rank == best.global_rank:
            prev_source, prev_lo, _ = chosen[-1]
            chosen[-1] = (prev_source, prev_lo, hi)
        else:
            chosen.append((best, lo, hi))
    return [
        ShardSegment(
            semantic_id=target.semantic_id,
            source_rank=source.global_rank,
            target_rank=target.global_rank,
            source_class=_source_class(source, target, target_replica_ranks),
            logical_shape=target.logical_shape,
            partition_dim=target.partition_dim,
            partition_stride=target.partition_stride,
            reduced_axis_offset=lo,
            reduced_axis_length=hi - lo,
        )
        for source, lo, hi in chosen
    ]


def _ref_build_migration_plan(old_layout, new_layout, param_schema, failed_ranks):
    failed = frozenset(failed_ranks)
    if old_layout.num_layers != new_layout.num_layers:
        raise ValueError(
            f"num_layers changed: old has {old_layout.num_layers}, "
            f"new has {new_layout.num_layers}"
        )
    old_ranks = frozenset(old_layout.active_ranks)
    new_ranks = frozenset(new_layout.active_ranks)
    new_only_ranks = new_ranks - old_ranks
    if new_only_ranks:
        raise ValueError(
            "target layout contains ranks absent from the old layout: " f"{sorted(new_only_ranks)}"
        )
    resurrected = failed & new_ranks
    if resurrected:
        raise ValueError(
            f"failed ranks {sorted(resurrected)} must not appear as targets in the new layout"
        )
    old_ownership = _build_ownership(old_layout, param_schema)
    new_ownership = _build_ownership(new_layout, param_schema)
    new_replica_ranks = {
        replica.replica_id: frozenset(replica.ranks) for replica in new_layout.replicas
    }
    segments = []
    for semantic, targets in new_ownership.items():
        old_owners = tuple(
            entry for entry in old_ownership[semantic] if entry.global_rank not in failed
        )
        for target in targets:
            segments.extend(
                _ref_plan_semantic_for_target(
                    target, old_owners, new_replica_ranks[target.replica_id]
                )
            )
    segments.sort(
        key=lambda segment: (
            segment.semantic_id,
            segment.target_rank,
            segment.reduced_axis_offset,
            segment.source_rank,
        )
    )
    ordered = tuple(segments)
    source_pairs = frozenset(
        (segment.source_rank, segment.target_rank)
        for segment in ordered
        if segment.source_rank != segment.target_rank
    )
    summary = {
        "num_segments": len(ordered),
        "num_source_pairs": len(source_pairs),
        "num_donor_segments": sum(1 for s in ordered if s.source_class == DONOR),
        "num_semantics": len(new_ownership),
    }
    return MigrationPlan(
        segments=ordered,
        source_pairs=source_pairs,
        old_layout_digest=layout_digest(old_layout),
        new_layout_digest=layout_digest(new_layout),
        param_schema_digest=param_schema_digest(param_schema),
        invariants_summary=summary,
    )


def _schema():
    schema = param_schema_for_layers(NUM_LAYERS)
    for layer in range(NUM_LAYERS):
        # strided (fused gate/up style) and replicated decoder parameters
        schema[ParameterSemanticId("decoder", layer, f"layers.{layer}.fc1")] = ParameterSpec(
            0, 2, (480, 120)
        )
        schema[ParameterSemanticId("decoder", layer, f"layers.{layer}.norm")] = ParameterSpec(
            None, 1, (120,)
        )
    return schema


def _random_layout(rng, ranks):
    ranks = list(ranks)
    rng.shuffle(ranks)
    groups = []
    while ranks:
        tp = rng.choice([t for t in (1, 2, 4) if t <= len(ranks)])
        groups.append(ranks[:tp])
        ranks = ranks[tp:]
    spec = []
    idx = 0
    while idx < len(groups):
        count = rng.randint(1, min(3, len(groups) - idx))
        stage_groups = groups[idx:idx + count]
        idx += count
        cuts = sorted(rng.sample(range(1, NUM_LAYERS), count - 1))
        bounds = [0] + cuts + [NUM_LAYERS]
        spec.append((
            len(spec),
            1,
            [(bounds[j], bounds[j + 1], len(g), g) for j, g in enumerate(stage_groups)],
        ))
    return layout_from_spec(spec)


def _outcome(fn, *args):
    try:
        plan = fn(*args)
    except ValueError as err:
        return ("error", str(err))
    return (
        plan.segments,
        plan.source_pairs,
        plan.old_layout_digest,
        plan.new_layout_digest,
        plan.param_schema_digest,
        plan.invariants_summary,
    )


def test_migration_plan_matches_reference_on_random_layouts():
    rng = random.Random(20261207)
    schema = _schema()
    planned = errors = 0
    for case in range(200):
        world = rng.randint(4, 16)
        old = _random_layout(rng, range(world))
        failed = set(rng.sample(range(world), rng.randint(0, min(3, world - 1))))
        if case % 2 == 0:
            failed.add(0)  # the lowest-numbered rank dies
        survivors = [r for r in range(world) if r not in failed]
        if case % 10 == 9:
            new = _random_layout(rng, range(world))  # resurrects failed ranks
        else:
            new = _random_layout(rng, survivors)
        expected = _outcome(_ref_build_migration_plan, old, new, schema, frozenset(failed))
        actual = _outcome(build_migration_plan, old, new, schema, frozenset(failed))
        assert actual == expected, (case, sorted(failed))
        if expected[0] == "error":
            errors += 1
        else:
            planned += 1
    # both regimes are genuinely exercised
    assert planned > 50
    assert errors > 10

