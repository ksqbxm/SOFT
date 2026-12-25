"""Single-event CPU preview. Diagnostic layouts never enter the default search."""

import argparse
import math
import os
from dataclasses import dataclass
from itertools import accumulate, pairwise
from pathlib import Path
from unittest.mock import patch

from . import chain_planner as cp
from .planner_cpu.recovery_decision.constraints import \
    RecoveryConstraintChecker
from .planner_cpu.recovery_decision.rmodel import segment_bytes
from .planner_cpu.recovery_decision.search import RecoverySearch
from .planner_cpu.recovery_decision.templates import canonical_spec

# New scales use the existing bounded-transfer contract, not new measurements.
PROFILE = cp.chain_hbm_profile(64)
LIMIT = cp.HARDWARE_BYTES - PROFILE["reserve_bytes"] - cp.RECOVERY_MARGIN_BYTES
WAVE = PROFILE["wave_mib"] * 2**20


@dataclass(frozen=True)
class Case:
    """A healthy start, one injection, and optionally a TP2 comparison depth."""

    name: str
    model: str
    world: int
    tp: int
    pp: int
    compare_pp: int = 0

    @property
    def dp(self):
        return self.world // (self.tp * self.pp)

    @property
    def victims(self):
        return frozenset([9] if self.name.startswith("tp-") else [8, 9])


CASES = (
    *(Case("tp-" + m, m, 64, 4, 8) for m in ("8b", "14b", "32b")),
    Case("pp-8b", "8b", 64, 2, 16), Case("pp-14b", "14b", 64, 2, 16),
    Case("pp-32b", "32b", 56, 2, 14),
    Case("dp-8b", "8b", 56, 2, 14, 9), Case("dp-14b", "14b", 56, 2, 14, 9),
    Case("dp-32b", "32b", 80, 2, 20, 13),
    Case("alt-14b-128", "14b", 128, 2, 8, 7),
    Case("alt-32b-112", "32b", 112, 2, 14, 11),
    Case("alt-8b-128-p16", "8b", 128, 2, 16),
    Case("alt-32b-128-p16", "32b", 128, 2, 16),
    Case("alt-14b-128-p16", "14b", 128, 2, 16),
    Case("alt-14b-128-t4", "14b", 128, 4, 8),
    Case("alt-14b-88", "14b", 88, 2, 22),
    Case("alt-14b-120", "14b", 120, 2, 10),
)


def _grid(model):
    # Two losses on physical ranks 8 and 9. With TP4 this is a partial group.
    for world in range(32, 129, 8):
        for tp in (2, 4):
            for dp in (2, 4, 6, 8):
                pp, remainder = divmod(world, tp * dp)
                if remainder or pp < 5 or (pp > 24 and (tp, dp) != (2, 2)):
                    continue
                if world < 48 and (tp, dp) != (2, 2):
                    continue
                if model == "32b" and tp == 2 and pp < 11:
                    continue
                yield Case(f"scan-{model}-{world}-t{tp}-p{pp}", model, world, tp, pp)


def _cuts(n, pp):
    # Short stages at both endpoints accommodate embedding and output.
    size, extra = divmod(n, pp)
    start = (pp - extra) // 2
    return [size + int(start <= i < start + extra) for i in range(pp)]


def _source(case):
    dims = dict(cp.MODELS[case.model], tp=case.tp, pp=case.pp)
    if case.world != case.dp * case.tp * case.pp:
        raise ValueError("incomplete initial replica")
    layers = [5] * 7 + [1] if case.name == "tp-8b" else _cuts(dims["layers"], case.pp)
    ranges = [list(pair) for pair in pairwise(accumulate(layers, initial=0))]
    raw = cp.layout(dims, case.world, ranges=ranges, gbs=128 * case.dp)
    return cp.NonuniformParallelLayout.from_dict(raw)


def _tp2_example(source, victims, depth):
    # Preserve every intact TP2 pair in physical order. A zero depth means local recut.
    by_replica = [[tuple(s.tp_ranks) for s in rep.stages if victims.isdisjoint(s.tp_ranks)]
                  for rep in source.replicas]
    if depth:
        groups = sum(by_replica, [])
        if len(groups) % depth:
            raise ValueError("comparison cannot use all intact groups")
        by_replica = [groups[i:i + depth] for i in range(0, len(groups), depth)]
    rows = []
    for rid, group_list in enumerate(by_replica):
        cuts = _cuts(source.num_layers, len(group_list))
        bounds = pairwise(accumulate(cuts, initial=0))
        rows.append((rid, 1, tuple((lo, hi, 2, group) for (lo, hi), group in zip(bounds, group_list))))
    return tuple(rows)


class _Comparison(RecoverySearch):
    """Independent diagnostic search on a subset or a single explicit placement."""

    def _templates(self, config):
        if self.example is not None:
            yield "offline_example", self.example
            return
        for kind, spec in super()._templates(config):
            if (len(spec) != len(self.source.replicas)) == self.change:
                yield kind, spec

    def compare(self, config, *, change=False, example=None):
        self.change, self.example = change, example
        included = example is None or any(
            canonical_spec((rid, 1, stages) for rid, _, stages in spec) == example
            for _, spec in super()._templates(config))
        out = self.search(config)
        if out.best is None:
            return dict(status=out.stop_reason, generated=out.generated, evaluated=out.evaluated,
                        recovery_filtered=out.recovery_filtered, truncated=out.truncated, in_pool=included)
        row = max(out.candidates, key=lambda r: r["J"])
        cert = out.certificate(self.hazard.h(0))
        cert["proof_scope"] = "single_layout" if example else "dp_subset"
        return dict(row, status="diagnostic", in_pool=included, evaluated=out.evaluated,
                    truncated=out.truncated, **cert)


def _describe(search, target, fields):
    plan, weights = search._plan_for(target)
    senders, receivers = set(), set()
    local = remote = 0
    for seg in plan.segments:
        size = segment_bytes(seg) * weights.get(seg.semantic_id, 1)
        if seg.source_rank == seg.target_rank:
            local += size
        else:
            remote += size
            senders.add(seg.source_rank)
            receivers.add(seg.target_rank)
    if not math.isclose(fields["Q"] * fields["predicted_step_s"], search.gbs):
        raise ValueError("inconsistent step throughput")
    if (not set(target.active_ranks) <= search.checker.survivors
            or target.total_num_microbatches != search.gbs
            or not math.isclose(fields["J"], fields["Q"] * search.hazard.h(fields["R"]))):
        raise ValueError("invalid rank, microbatch or score")
    fields.update(layout=target.to_dict(), dp=len(target.replicas),
                  microbatches=[r.num_microbatches for r in target.replicas],
                  active=len(target.active_ranks), idle=sorted(search.checker.survivors - set(target.active_ranks)),
                  transfer_bytes=remote, self_bytes=local, transfer_ranks=sorted(senders | receivers),
                  rebuilt_replicas=sorted({r.replica_id for r in target.replicas} - search._healthy_ids(target)))


def preview(case: Case, library: dict, dp_sync: dict) -> dict:
    """Evaluate one matched setup with the production T3 selector and separate controls."""
    if library["model_name"] != case.model or dp_sync.get("model", "14b") != case.model:
        raise ValueError("wrong calibration model")
    source = _source(case)
    mtti = 1200 if case.world == 128 else 2400
    args = cp.model_args(case.model, mtti)
    args.global_batch_size = 128 * case.dp
    args.initial_pp, args.global_uniform, args.allow_node0_idle = case.pp, True, True
    args.dp_sync, args.bounded_wave_bytes = dp_sync, WAVE
    schema = cp.parameter_schema(args)
    memory = cp.engine._memory_estimator(args, source, library)

    def cost_stack(survivors):
        cold = cp.engine._cold_start_stack(args, survivors=survivors)
        return cp.engine._apply_calibration_overrides(
            cold, library, world_size=case.world, survivor_count=survivors)[0]

    initial = cost_stack(case.world)
    peak = cp._memory(source, memory, cp.BUDGET)
    result = dict(case=case.name, model=case.model, world=case.world, tp=case.tp, pp=case.pp,
                  dp=case.dp, gbs=args.global_batch_size, mtti=mtti, failed=sorted(case.victims),
                  source=source.to_dict(), min_copies=cp.minimum_copies(source, case.victims),
                  initial_memory=peak, Q0=args.global_batch_size / initial.qmodel.t_hat(source),
                  calibration_digest=cp.digest(library), dp_digest=cp.digest(dp_sync),
                  dp_bandwidth=dp_sync["bandwidth_bytes_per_s"], budget_gib=cp.BUDGET,
                  recovery_limit_bytes=LIMIT, predictions_only=True)
    if not result["min_copies"]:
        raise ValueError("lost final state copy")
    target, fields = cp._select(source, case.victims, schema, args, library, memory, cp.BUDGET, LIMIT)
    stack = cost_stack(case.world - len(case.victims))
    checker = RecoveryConstraintChecker(
        source=source, failed_ranks=case.victims, model_dims=stack.model_dims,
        global_batch_size=args.global_batch_size, micro_batch_size=1, hbm_bytes_per_gpu=cp.BUDGET * cp.GIB,
        stage_memory_bytes=memory, allow_node0_idle=True)
    search = _Comparison(source=source, failed_ranks=case.victims, param_schema=schema, checker=checker,
                         qmodel=stack.qmodel, rmodel=stack.rmodel, hazard=stack.hazard, bw_lb=stack.bw_lb,
                         mode="calibrated", legal_tps=stack.legal_tps)
    result["default"] = fields
    if target is not None:
        _describe(search, target, fields)
    result["memory_ok"] = bool(target is not None and peak["headroom_gib"] >= 0
                               and fields["predicted_peak_bytes"] <= cp.BUDGET * cp.GIB
                               and fields["predicted_recovery_peak_bytes"] <= LIMIT)
    result["safe_headroom"] = bool(result["memory_ok"] and peak["headroom_gib"] >= 1
                                   and fields["predicted_peak_bytes"] <= (cp.BUDGET - 1) * cp.GIB)
    if case.name.startswith(("dp-", "alt-")) or case.name == "pp-32b":
        config = cp.SearchConfig(budget_ms=math.inf, max_evaluations=cp.engine.DEFAULT_MAX_EVALUATIONS,
                                 global_uniform=True, initial_pp=case.pp, allow_node0_idle=True,
                                 recovery_limit_bytes=LIMIT, bounded_wave_bytes=WAVE)
        options = {"keep_dp": dict(change=False), "change_dp": dict(change=True)}
        if case.tp == 2:
            options["local_recut"] = dict(example=_tp2_example(source, case.victims, 0))
        if case.compare_pp:
            options["tp2_example"] = dict(example=_tp2_example(source, case.victims, case.compare_pp))
        for label, kwargs in options.items():
            row = search.compare(config, **kwargs)
            if "layout" in row:
                _describe(search, cp.NonuniformParallelLayout.from_dict(row["layout"]), row)
            result[label] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--only", nargs="+", choices=[case.name for case in CASES])
    mode.add_argument("--scan-model", choices=("8b", "14b", "32b"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    env = dict.fromkeys(cp.RECOVERY_PROBE_ENV, "0")
    env.update(LOCAL_WORLD_SIZE="8", NU_DISABLE_SPLIT_GROUP="1", TORCH_COMPILE_DISABLE="1")
    with patch.dict(os.environ, env):
        libraries = {}
        for case in (_grid(args.scan_model) if args.scan_model else CASES):
            if args.only and case.name not in args.only:
                continue
            if case.model not in libraries:
                libraries[case.model] = cp.load_library(args.inputs / case.model, case.model)
            name = "14b_dp128" if case.world == 128 and case.model == "14b" else case.model + "_dp"
            result = preview(case, libraries[case.model], cp.read_json(args.inputs / (name + ".json")))
            cp.write_json(args.output / (case.name + ".json"), result)
            print(case.name, result["default"]["status"], "headroom_ok", result["safe_headroom"], flush=True)


if __name__ == "__main__":
    main()
