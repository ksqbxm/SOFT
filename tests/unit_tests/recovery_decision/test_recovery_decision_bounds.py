# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""H3: admissibility of the best-first utility upper bound.

Every complete shape's bound must dominate the TRUE utility of every
realization of that shape — checked by exhaustively placing, realizing,
statically evaluating, and scoring each candidate in the space, under two
different fault sets per small config (the bound is one value per shape,
independent of the record). Any violation would let the search certificates
stop early and change the selection.

Configurations deliberately include: a multi-node cross-rack topology (the
psi floor uses the minimum measured p2p, so CROSS_NODE/CROSS_RACK
realizations stress it), a profile with non-zero INTRA_NODE p2p (the floor
must not assume intra-node p2p is zero), a profile with positive
communicator/restart/warmup (non-zero ``r_lb``), the default profile whose
``tp=1`` collective is zero (the division-free psi guard), and a non-empty
DeltaQ store whose exact-match entry prices ``q_post == measured`` exactly
there. Two Tier-1 rows pin the
roofline floor: a populated GEMM-floor table whose probes cover only a
SUBSET of the TP sizes — ``stage_unit_lb`` is built for every tp up to
``num_ranks``, so unprobed sizes necessarily extrapolate through
``timing_for_tp``'s linear 1/tp model (the physical floor direction; an
aggregate-FLOPS encoding would extrapolate the other way and make the bound
inadmissible) — and the zero-measurement totality row.
"""

from __future__ import annotations

import pytest

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout
from megatron.core.recovery_decision.bounds import BoundsTables, microbatch_split, utility_ub
from megatron.core.recovery_decision.fault_cycle import FaultModel
from recovery_decision_test_shims import DeltaQStore, FullLayoutSample
from megatron.core.recovery_decision.perf_models import ModelByteBudget
from megatron.core.recovery_decision.physical_topology import LinkClass, PhysicalTopology
from megatron.core.recovery_decision.placement import prepare_placement_context, realize_candidate
from megatron.core.recovery_decision.portfolio import static_eval, utility
from megatron.core.recovery_decision.primitive_profiler import (
    GEMM_FLOOR_REF_FLOPS,
    PrimitiveProfile,
)
from megatron.core.recovery_decision.shape_space import materialize, shapes
from megatron.core.recovery_decision.skeleton_library import Skeleton
from recovery_decision_test_utils import single_node_topology

FAULT_MODEL = FaultModel(1.0, 3600.0)


def _cross_rack_topology(num_ranks: int) -> PhysicalTopology:
    """Two same-rack two-GPU nodes plus one cross-rack node."""

    rank_to_node = {0: 0, 1: 0, 2: 1, 3: 1}
    for rank in range(4, num_ranks):
        rank_to_node[rank] = 2
    return PhysicalTopology(
        num_nodes=3,
        gpus_per_node=max(sum(1 for node in rank_to_node.values() if node == n) for n in range(3)),
        rank_to_node=rank_to_node,
        rank_to_local_gpu={
            rank: sum(1 for other in range(rank) if rank_to_node[other] == rank_to_node[rank])
            for rank in rank_to_node
        },
        node_to_rack={0: 0, 1: 0, 2: 1},
    )


def _source_layout(num_ranks: int, num_layers: int) -> NonuniformParallelLayout:
    """One heterogeneous PP2 replica over ``num_ranks`` ranks and all layers."""

    half = num_ranks // 2
    middle = num_layers // 2
    return NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": 0,
                    "num_microbatches": num_ranks,
                    "stages": [
                        {"layers": [0, middle], "tp_size": half, "ranks": list(range(half))},
                        {
                            "layers": [middle, num_layers],
                            "tp_size": num_ranks - half,
                            "ranks": list(range(half, num_ranks)),
                        },
                    ],
                }
            ],
        }
    )


def _profile(kind: str) -> PrimitiveProfile:
    if kind == "default":
        return PrimitiveProfile.synthetic_default((1, 2, 3, 4, 5, 6))
    if kind == "intra_p2p":
        return PrimitiveProfile(
            compute_seconds_by_tp={1: 1.0, 2: 0.6, 3: 0.5, 4: 0.4, 5: 0.4},
            collective_seconds_by_tp={1: 0.0, 2: 0.2, 3: 0.3, 4: 0.4, 5: 0.5},
            p2p_seconds_by_link={
                LinkClass.INTRA_NODE: 1.0e-5,
                LinkClass.CROSS_NODE: 3.0e-5,
                LinkClass.CROSS_RACK: 2.0e-4,
            },
        )
    return PrimitiveProfile(
        compute_seconds_by_tp={1: 1.0, 2: 0.7, 3: 0.6, 4: 0.55, 5: 0.5},
        collective_seconds_by_tp={1: 0.0, 2: 0.25, 3: 0.35, 4: 0.45, 5: 0.55},
        communicator_seconds=0.5,
        restart_seconds=2.0,
        warmup_seconds=1.5,
    )


@pytest.mark.parametrize(
    "num_ranks,layers,max_replicas",
    [(4, 4, 4), (5, 8, 5), (6, 4, 6), (7, 8, 7), (4, 16, 4), (5, 2, 3)],
)
def test_microbatch_split_matches_materialize(num_ranks, layers, max_replicas):
    # The bound's microbatch split must equal the materialized layout's
    # bit-for-bit — the bound's tightness (and therefore its pop count) rides
    # on the exact structural split.
    from megatron.core.recovery_decision.shape_space import shapes

    enumerated = list(shapes(num_ranks, layers, max_replicas))
    checked = enumerated if len(enumerated) <= 200 else enumerated[:: len(enumerated) // 200 + 1]
    for shape in checked:
        layout = materialize(shape, max_replicas)
        assert microbatch_split(shape, max_replicas) == [
            replica.num_microbatches for replica in layout.replicas
        ]


def _iter_rows(source, fault, topology, profile, budget, store):
    surviving = tuple(rank for rank in source.active_ranks if rank not in fault)
    total_microbatches = source.total_num_microbatches
    context = prepare_placement_context(source, surviving, topology)
    for shape in shapes(len(surviving), source.num_layers, min(len(surviving), total_microbatches)):
        skeleton = Skeleton(layout=materialize(shape, total_microbatches))
        realized_placement = realize_candidate(context, skeleton)
        static = static_eval(realized_placement, profile=profile, budget=budget)
        yield static, utility(static, measurement=store, fault_model=FAULT_MODEL)[0]


# (source_ranks, layers, topology, profile kind, residual store, extra fault)
H3_CONFIGS = (
    (5, 4, "single", "default", False, True),
    (6, 8, "single", "default", False, False),
    (5, 4, "cross_rack", "default", False, True),
    (6, 8, "cross_rack", "intra_p2p", False, False),
    (5, 16, "single", "restart", True, False),
)


@pytest.mark.parametrize(
    "source_ranks,layers,topology_kind,profile_kind,with_residual,extra_fault", H3_CONFIGS
)
def test_ub_dominates_every_realized_utility(
    source_ranks, layers, topology_kind, profile_kind, with_residual, extra_fault
):
    source = _source_layout(source_ranks, layers)
    topology = (
        single_node_topology(source_ranks)
        if topology_kind == "single"
        else _cross_rack_topology(source_ranks)
    )
    profile = _profile(profile_kind)
    budget = ModelByteBudget(1024, num_layers=layers)
    faults = [(0,), (1,)] if extra_fault else [(0,)]

    if with_residual:
        # Fix one exact-match sample (its q_post telescopes to the measured
        # value exactly): the bound is measurement-free, so the exact-match
        # score sits ABOVE the roofline bound by construction — the
        # dominance under test is over the analytical realizations, and the
        # measured candidate's own coverage is the directed queries' job.
        seed_static, _ = next(
            _iter_rows(source, faults[0], topology, profile, budget, DeltaQStore())
        )
        store = DeltaQStore(
            (
                FullLayoutSample(
                    template_id=seed_static.template_id,
                    placement=seed_static.descriptor,
                    measured_throughput=seed_static.q_low + 500.0,
                    low_fidelity_throughput=seed_static.q_low,
                ),
            )
        )
    else:
        store = DeltaQStore()

    tables = BoundsTables.build(
        profile=profile, measurement=store, fault_model=FAULT_MODEL, num_ranks=source_ranks - 1
    )
    total_microbatches = source.total_num_microbatches
    checked = 0
    for fault in faults:
        surviving = tuple(rank for rank in source.active_ranks if rank not in fault)
        space = shapes(len(surviving), source.num_layers, min(len(surviving), total_microbatches))
        for shape, (_, value) in zip(
            space, _iter_rows(source, fault, topology, profile, budget, DeltaQStore())
        ):
            bound = utility_ub(shape, total_microbatches, tables)
            assert bound > 0.0
            assert value <= bound, (shape, value, bound)
            checked += 1
    assert checked > 0
    if with_residual:
        # The measurement-free bound dominates the ANALYTICAL face only. The
        # measured-above-roofline candidate is covered by the directed
        # query's U^E bound instead: q_k * erl(max(0, R_under - G_under/q_k))
        # with the recovery-floor combination — assert it dominates the
        # measured candidate's utility for the seeded identity's shape.
        from megatron.core.recovery_decision.bounds import recovery_floor_lb
        from megatron.core.recovery_decision.fault_cycle import expected_residual_life
        from megatron.core.recovery_decision.shape_rank import shape_of_template

        seed_static, _ = next(
            _iter_rows(source, faults[0], topology, profile, budget, store)
        )
        measured_shape, _mbs = shape_of_template(seed_static.template_id)
        record_bytes_lb = 0.0  # no surviving-source constraint in this pure-shape check
        r_under = recovery_floor_lb(tables, record_bytes_lb)
        g_under = float(total_microbatches * tables.micro_batch_size)
        q_k = seed_static.q_low + 500.0
        u_e = q_k * expected_residual_life(
            max(0.0, r_under - g_under / q_k), FAULT_MODEL
        )
        from megatron.core.recovery_decision.portfolio import utility as apply_utility

        seeded = apply_utility(seed_static, measurement=store, fault_model=FAULT_MODEL)[0]
        assert seeded <= u_e, (seeded, u_e)


def test_partial_p2p_map_keeps_the_bound_admissible():
    # ``stage_link_overheads`` reads unlisted link classes as 0.0; when the
    # profile's p2p map is missing classes, the stage floor must not charge
    # the measured minimum — the floor could exceed the exact stage time and
    # the bound would dip below a true utility (inadmissible), letting the
    # certificates stop early.
    profile = PrimitiveProfile(
        compute_seconds_by_tp={1: 1.0, 2: 0.5, 3: 0.5},
        collective_seconds_by_tp={1: 0.01, 2: 0.01, 3: 0.01},
        p2p_seconds_by_link={LinkClass.CROSS_NODE: 25e-6},
    )
    source = _source_layout(4, 2)
    topology = single_node_topology(4)
    budget = ModelByteBudget(1024, num_layers=2)
    store = DeltaQStore()
    tables = BoundsTables.build(
        profile=profile, measurement=store, fault_model=FAULT_MODEL, num_ranks=4
    )
    total_microbatches = source.total_num_microbatches
    surviving = tuple(rank for rank in source.active_ranks if rank not in {0})
    space = shapes(len(surviving), source.num_layers, min(len(surviving), total_microbatches))
    rows = list(_iter_rows(source, (0,), topology, profile, budget, store))
    checked = 0
    for shape, (_, value) in zip(space, rows):
        bound = utility_ub(shape, total_microbatches, tables)
        assert bound > 0.0
        assert value <= bound, (shape, value, bound)
        checked += 1
    assert checked > 0


@pytest.mark.parametrize("floor_multiplier", [1.0, 0.8])
def test_populated_gemm_floor_stays_admissible_at_unprobed_tp_sizes(floor_multiplier):
    # Decision 10's permanent guard: a Tier-1 floor table probed at only a
    # SUBSET of the TP sizes (here 2 and 4 of 1..4) must keep the bound
    # admissible at every tp — the unprobed sizes (1, 3) extrapolate through
    # timing_for_tp's linear 1/tp model. The compute table follows 1/tp, and
    # the floor is "consistent" (multiplier 1.0: floor seconds reproduce the
    # compute law exactly, so the extrapolation at tp=3 lands on it) or
    # "weak" (multiplier 0.8: a faster floor only loosens the bound). The
    # dangerous direction — an aggregate-FLOPS encoding, which would
    # extrapolate DOWNWARD and overestimate stage times — is excluded by
    # construction; this row pins that the seconds encoding is the one wired.
    layer_flops = GEMM_FLOOR_REF_FLOPS  # the factor in the roofline formula is 1
    compute = {1: 1.0, 2: 0.5, 3: 1.0 / 3.0, 4: 0.25}
    profile = PrimitiveProfile(
        compute_seconds_by_tp=compute,
        collective_seconds_by_tp={1: 0.0, 2: 0.1, 3: 0.15, 4: 0.2},
        gemm_floor_seconds_by_tp={2: 0.5 * floor_multiplier, 4: 0.25 * floor_multiplier},
    )
    source = _source_layout(5, 4)
    topology = single_node_topology(5)
    budget = ModelByteBudget(1024, num_layers=4)
    store = DeltaQStore()
    tables = BoundsTables.build(
        profile=profile,
        measurement=store,
        fault_model=FAULT_MODEL,
        num_ranks=4,
        layer_flops=layer_flops,
    )
    total_microbatches = source.total_num_microbatches
    checked = 0
    for fault in [(0,), (1,)]:
        surviving = tuple(rank for rank in source.active_ranks if rank not in fault)
        space = shapes(len(surviving), source.num_layers, min(len(surviving), total_microbatches))
        for shape, (_, value) in zip(
            space, _iter_rows(source, fault, topology, profile, budget, store)
        ):
            bound = utility_ub(shape, total_microbatches, tables)
            assert bound > 0.0
            assert value <= bound, (shape, value, bound)
            checked += 1
    assert checked > 0


def test_zero_measurement_bound_is_total_and_roofline_only():
    # C6(a): a zero-measurement profile (synthetic tables, no Tier-1 entries,
    # empty residual store) still bounds every dims-ok shape — never raises —
    # and the bound is roofline-only (the tables carry no measured term).
    profile = PrimitiveProfile.synthetic_default((1, 2, 3, 4))
    tables = BoundsTables.build(
        profile=profile, measurement=DeltaQStore(), fault_model=FAULT_MODEL, num_ranks=4
    )
    for shape in shapes(4, 4, 4):
        bound = utility_ub(shape, 4, tables)
        assert bound > 0.0


def test_populated_floor_without_layer_flops_is_a_configuration_error():
    profile = PrimitiveProfile(
        compute_seconds_by_tp={1: 1.0, 2: 0.5}, gemm_floor_seconds_by_tp={2: 0.5}
    )
    with pytest.raises(ValueError, match="requires layer_flops"):
        BoundsTables.build(
            profile=profile, measurement=DeltaQStore(), fault_model=FAULT_MODEL, num_ranks=2
        )


def test_credit_factor_ub_dominates_the_model_utility():
    # The utility prices J = q * erl([R_wall - G/q]+): the pause-progress
    # credit G/q can push the model's r BELOW any additive floor, so a
    # floor-only erl factor under-estimates credit-bearing candidates and
    # the strict SC2 skip could discard the genuine argmax. The two-term
    # credit-corrected factor must dominate the model utility on the whole
    # certified regime (q_real <= q_ub, R_wall >= r_floor, k = 1), with no
    # FP_SLACK in the comparison — the domination is exact math, not
    # rounding tolerance.
    import math
    import random

    from megatron.core.recovery_decision.bounds import BoundsTables, credit_factor_ub
    from megatron.core.recovery_decision.fault_cycle import (
        FaultModel,
        expected_residual_life,
    )

    rng = random.Random(20260916)
    model = FaultModel(1.0, 3600.0)
    mttf = model.mean_time_to_failure()
    tables = BoundsTables(
        stage_unit_lb={1: 1.0},
        erl_lb=expected_residual_life(0.0, model),
        r_const=0.0,
        beta_ub=1.0,
        micro_batch_size=1,
        weibull_k=1.0,
        weibull_eta=3600.0,
        mttf=mttf,
    )
    for _ in range(2_000):
        r_floor = rng.uniform(0.0, mttf / 8.0)
        credit = rng.uniform(0.0, 4.0 * r_floor + 1.0)  # G samples; credit sec = G/q below
        q_ub = 10.0 ** rng.uniform(-3.0, 3.0)
        q_real = q_ub * rng.uniform(0.05, 1.0)
        r_wall = r_floor * 10.0 ** rng.uniform(0.0, 2.0)
        factor = credit_factor_ub(
            tables, r_floor=r_floor, q_ub=q_ub, credit_samples=credit
        )
        bound = q_ub * factor
        true_utility = q_real * expected_residual_life(
            max(0.0, r_wall - credit / q_real), model
        )
        assert bound >= true_utility, (r_floor, credit, q_ub, q_real, r_wall)


def test_credit_factor_ub_falls_back_to_mttf_outside_the_certified_regime():
    # k != 1 relies on the sanity regime r_floor <= MTTF/4; outside it the
    # factor must degrade to the vacuous-but-sound MTTF instead of serving
    # an unproven tightening.
    from megatron.core.recovery_decision.bounds import BoundsTables, credit_factor_ub
    from megatron.core.recovery_decision.fault_cycle import FaultModel

    model = FaultModel(4.0, 3600.0)
    mttf = model.mean_time_to_failure()
    tables = BoundsTables(
        stage_unit_lb={1: 1.0},
        erl_lb=model.mean_time_to_failure(),
        r_const=0.0,
        beta_ub=1.0,
        micro_batch_size=1,
        weibull_k=4.0,
        weibull_eta=3600.0,
        mttf=mttf,
    )
    inside = credit_factor_ub(
        tables, r_floor=mttf / 8.0, q_ub=1.0, credit_samples=1.0
    )
    assert inside < mttf  # the tightening applies inside the regime
    outside = credit_factor_ub(
        tables, r_floor=mttf / 2.0, q_ub=1.0, credit_samples=1.0
    )
    assert outside == mttf  # and degrades to the sound floor outside it


def test_calibrated_compile_bounds_dominate_every_served_utility(tmp_path):
    # End-to-end admissibility under a CALIBRATED floor (recovery_time_lb >
    # 0): with credit-bearing candidates in the pool (a partial reconfigure
    # keeps the undamaged replicas verbatim, so their ranks recover as
    # healthy contributors), every materialized entry's true model utility
    # must stay under its shape's bound — the strict skip may never
    # certify a candidate whose utility exceeds the bound.
    import json

    from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout
    from megatron.core.recovery_decision.bounds import BoundsTables
    from megatron.core.recovery_decision.compiler import compile_recovery_portfolio
    from megatron.core.recovery_decision.fault_cycle import FaultModel
    from megatron.core.recovery_decision.measurement import MeasurementTable
    from megatron.core.recovery_decision.physical_topology import (
        PhysicalTopology,
        reachable_link_classes,
    )
    from megatron.core.recovery_decision.portfolio import utility
    from megatron.core.recovery_decision.primitive_profiler import (
        apply_fault_injection_calibration,
    )
    from megatron.core.recovery_decision.shape_rank import shape_of_template
    from recovery_decision_test_utils import compiler_args, layout_two_replicas_tp2_small

    layout = layout_two_replicas_tp2_small()
    args = type("Args", (), {})()
    for key, value in vars(compiler_args(4)).items():
        setattr(args, key, value)
    args.recovery_coverage_cardinality = 2
    args.recovery_coverage_depth = 1
    args.recovery_fault_calibration = None
    topology = PhysicalTopology.from_args(args)

    calibration = tmp_path / "fault-calibration.json"
    calibration.write_text(
        json.dumps({"source": "unit-test", "recovery_time_lb": 30.0}), encoding="utf-8"
    )
    args.recovery_fault_calibration = str(calibration)
    runtime = type("Runtime", (), {})()
    runtime.topology = layout.build_topology(untied_embeddings=False)
    _engine, artifacts = compile_recovery_portfolio(
        args=args, runtime=runtime, source_layout=layout, return_artifacts=True
    )

    from megatron.core.recovery_decision.compiler import build_recovery_profile

    profile = build_recovery_profile(args, runtime, topology)
    assert profile.recovery_time_lb == 30.0
    fault_model = FaultModel(
        float(args.recovery_weibull_k), float(args.recovery_weibull_eta)
    )
    tables = BoundsTables.build(
        profile=profile,
        measurement=MeasurementTable(),
        fault_model=fault_model,
        num_ranks=layout.num_active_ranks,
        micro_batch_size=1,
        layer_flops=None,
        reachable_tp_links=reachable_link_classes(topology),
    )
    from megatron.core.recovery_decision.bounds import utility_ub

    checked = 0
    credit_bearing = 0
    for realization in artifacts.realizations:
        total_microbatches = realization.source.total_num_microbatches
        for entry in realization.entries:
            if entry.candidate.is_retire:
                # RETIRE is materialized from record creation and is never a
                # walk member: the shape bound has no obligation to dominate
                # it (only the members the strict skip could discard).
                continue
            shape, _split = shape_of_template(entry.candidate.template_id)
            bound = utility_ub(shape, total_microbatches, tables)
            _j, _q, r = utility(
                entry.static, measurement=MeasurementTable(), fault_model=fault_model
            )
            assert entry.static.progress_samples >= 0.0
            if entry.static.progress_samples > 0.0:
                credit_bearing += 1
                # A credit-bearing entry is exactly where the old floor-only
                # factor could under-estimate: its equivalent interruption
                # must sit below the wall estimate for the credit to bite.
            assert bound >= _j - 1e-9 * max(1.0, abs(_j)), (
                "a materialized entry exceeded its shape bound under a "
                f"calibrated floor: utility={_j} bound={bound}"
            )
            checked += 1
    assert checked > 0
    assert credit_bearing > 0, "the fixture must contain credit-bearing candidates"
