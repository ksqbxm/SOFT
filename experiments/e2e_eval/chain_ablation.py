"""Deterministic A-chain policies, shared by offline replay and the online observer."""
import math

DROP_GROUP = ("drop_group_heuristic", "drop_group_planner")
ABLATIONS = (*DROP_GROUP, "flex_heuristic")


def effective_victims(ablation: str, source, victims: frozenset) -> frozenset:
    """Expand a physical failure using the current training layout."""
    if ablation in DROP_GROUP:
        return frozenset(rank for rep in source.replicas for stage in rep.stages
                         if not victims.isdisjoint(stage.tp_ranks) for rank in stage.tp_ranks)
    return victims


def validate_ablation_event(ablation: str, source: dict, row: dict) -> None:
    """Check the retirement against the preceding layout, including control-only rank zero."""
    if ablation not in ABLATIONS:
        raise ValueError("unknown chain ablation")
    victims = set(row["active_victims"])
    stages = [s for r in row["layout"]["replicas"] for s in r["stages"]]
    active = {rank for s in stages for rank in s["ranks"]}
    previous = [s["ranks"] for r in source["replicas"] for s in r["stages"]]
    removed = victims
    if ablation in DROP_GROUP:
        removed = {rank for group in previous if not victims.isdisjoint(group) for rank in group}
        if row.get("dropped_group_ranks") != sorted(removed) or any(s["tp_size"] != 4 for s in stages):
            raise ValueError("wrong retired TP group or non-TP4 target")
    survivors = {rank for group in previous for rank in group} - removed
    if not active <= survivors or (ablation != "drop_group_planner" and active != survivors):
        raise ValueError("invalid active ranks for ablation")


def _apportion(total, weights):
    """Hamilton allocation with a lower bound of one and stable input-order ties."""
    scale = total / math.fsum(weights)
    quotas = [w * scale for w in weights]
    counts = [max(1, int(q)) for q in quotas]
    while sum(counts) < total:
        counts[max(range(len(counts)), key=lambda i: quotas[i] - counts[i])] += 1
    while sum(counts) > total:
        eligible = (i for i, n in enumerate(counts) if n > 1)
        counts[min(eligible, key=lambda i: (quotas[i] - counts[i], -i))] -= 1
    return counts


def heuristic_spec(source, victims: frozenset, library: dict) -> tuple | None:
    """Repair only the damaged stage, or its replica if that stage is gone."""
    cost = {tp: sum(library["compute"][phase]["theta_us_per_layer"][str(tp)]
                    for phase in ("fwd", "bwd")) for tp in (1, 2, 4)}
    spec, speeds = [], []
    for replica in source.replicas:
        groups, layers = [], []
        lost = False
        for stage in replica.stages:
            depth = stage.layer_end - stage.layer_start
            if victims.isdisjoint(stage.tp_ranks):
                groups.append(tuple(stage.tp_ranks))
                layers.append(depth)
                continue
            kept = tuple(r for r in stage.tp_ranks if r not in victims)
            if not kept:
                lost = True
                continue
            parts = []
            while kept:
                width = 1 << (len(kept).bit_length() - 1)
                parts.append(kept[:width])
                kept = kept[width:]
            if len(parts) > depth:
                return None
            groups.extend(parts)
            layers.extend(_apportion(depth, [1 / cost[len(g)] for g in parts]))
        if lost:
            if not groups:
                return None
            layers = _apportion(source.num_layers, [1 / cost[len(g)] for g in groups])
        stages, start = [], 0
        for ranks, n in zip(groups, layers, strict=True):
            stages.append((start, start + n, len(ranks), ranks))
            start += n
        speeds.append(1 / max(n * cost[len(g)] for n, g in zip(layers, groups)))
        spec.append((replica.replica_id, 1, tuple(stages)))
    return spec, _apportion(source.total_num_microbatches, speeds)
