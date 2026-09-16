# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The measured stage-cell floor of ``stage_unit_lb``.

The scoring side resolves per-stage-layer seconds through
``resolve_stage_compute``: a measured ``(tp, link)`` cell IS the exact
per-layer cost (timed with the group's communication included). The bound
side must therefore floor the unit at the min cell over the link classes the
compile's topology can span — otherwise the two measurement layers diverge
(the roofline/compute-table unit sits far below the cells the exact utility
actually pays) and the certification gate can never fire. The pins here:

* a populated cell table lifts the unit to the measured layer (exact value),
* a cell-less profile keeps the pre-cell arithmetic bit-for-bit,
* ``reachable_tp_links`` restricts the min to classes the topology can span
  (a class outside the set cannot occur and must not tighten the floor),
* a reachable link WITHOUT a cell floors at the cell-less fallback's own
  lower bound ``compute(tp) + collective(tp)`` (``psi >= 1`` there),
* the floor stays admissible against the SCORING side for every reachable
  (tp, link): exact per-layer >= ``stage_unit_lb[tp]``.
"""

from __future__ import annotations

import pytest

from megatron.core.recovery_decision.bounds import BoundsTables
from megatron.core.recovery_decision.fault_cycle import FaultModel
from recovery_decision_test_shims import DeltaQStore
from megatron.core.recovery_decision.perf_models import resolve_stage_compute
from megatron.core.recovery_decision.physical_topology import (
    LinkClass,
    PhysicalTopology,
    reachable_link_classes,
)
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile

FAULT_MODEL = FaultModel(1.0, 3600.0)


def _cell_profile() -> PrimitiveProfile:
    """Compute/collective tables plus INTRA_NODE cells far above them."""

    return PrimitiveProfile(
        compute_seconds_by_tp={1: 30e-6, 2: 9e-6, 4: 5e-6},
        collective_seconds_by_tp={1: 40e-6, 2: 190e-6, 4: 380e-6},
        stage_cell_seconds={
            (1, LinkClass.INTRA_NODE): 4.0e-3,
            (2, LinkClass.INTRA_NODE): 3.0e-3,
            (4, LinkClass.INTRA_NODE): 2.0e-3,
        },
    )


def _two_node_one_rack() -> PhysicalTopology:
    return PhysicalTopology(
        num_nodes=2,
        gpus_per_node=2,
        rank_to_node={0: 0, 1: 0, 2: 1, 3: 1},
        rank_to_local_gpu={0: 0, 1: 1, 2: 0, 3: 1},
        node_to_rack={0: 0, 1: 0},
    )


def _two_node_two_rack() -> PhysicalTopology:
    return PhysicalTopology(
        num_nodes=2,
        gpus_per_node=2,
        rank_to_node={0: 0, 1: 0, 2: 1, 3: 1},
        rank_to_local_gpu={0: 0, 1: 1, 2: 0, 3: 1},
        node_to_rack={0: 0, 1: 1},
    )


def _build(profile, num_ranks, **kwargs):
    return BoundsTables.build(
        profile=profile,
        measurement=DeltaQStore(),
        fault_model=FAULT_MODEL,
        num_ranks=num_ranks,
        **kwargs,
    )


def test_cells_lift_the_unit_floor_to_the_measured_layer():
    tables = _build(_cell_profile(), 4, reachable_tp_links=frozenset({LinkClass.INTRA_NODE}))
    # every cell dominates its synthesized unit (30+40us / 9+190us / 5+380us),
    # so the cell floor IS the unit, exactly.
    assert tables.stage_unit_lb[1] == 4.0e-3
    assert tables.stage_unit_lb[2] == 3.0e-3
    assert tables.stage_unit_lb[4] == 2.0e-3


def test_no_cells_keeps_the_unit_bit_identical():
    profile = _cell_profile()
    cellless = PrimitiveProfile(
        compute_seconds_by_tp=profile.compute_seconds_by_tp,
        collective_seconds_by_tp=profile.collective_seconds_by_tp,
    )
    baseline = _build(cellless, 8)
    # frozen-dataclass equality covers every field, ``stage_unit_lb``
    # included — the reachable set must be a no-op without cells.
    assert _build(cellless, 8, reachable_tp_links=frozenset({LinkClass.INTRA_NODE})) == baseline
    assert _build(cellless, 8) == baseline


def test_reachable_links_restrict_the_min():
    profile = PrimitiveProfile(
        compute_seconds_by_tp={1: 30e-6},
        collective_seconds_by_tp={1: 40e-6},
        stage_cell_seconds={
            (1, LinkClass.INTRA_NODE): 4.0e-3,
            (1, LinkClass.CROSS_NODE): 1.0e-3,
        },
    )
    single_node = _build(profile, 1, reachable_tp_links=frozenset({LinkClass.INTRA_NODE}))
    assert single_node.stage_unit_lb[1] == 4.0e-3
    every_class = _build(profile, 1)
    # unrestricted floors over every enum class: CROSS_RACK has no cell, so
    # the fallback arithmetic (compute + collective) is the min there.
    assert every_class.stage_unit_lb[1] == 30e-6 + 40e-6
    both_listed = _build(
        profile, 1, reachable_tp_links=frozenset({LinkClass.INTRA_NODE, LinkClass.CROSS_NODE})
    )
    assert both_listed.stage_unit_lb[1] == 1.0e-3


def test_uncovered_reachable_link_falls_back_to_arithmetic_floor():
    profile = _cell_profile()  # cells only at INTRA_NODE
    links = frozenset({LinkClass.INTRA_NODE, LinkClass.CROSS_NODE})
    tables = _build(profile, 2, reachable_tp_links=links)
    # the tp2 cell (3ms) covers INTRA; CROSS_NODE falls back to 9+190us, and
    # the floor is the min over reachable links.
    assert tables.stage_unit_lb[2] == 199e-6
    # tp1 has a cell but the tp1 fallback (compute + collective) is smaller.
    assert tables.stage_unit_lb[1] == 30e-6 + 40e-6


def test_a_fast_cell_is_not_lifted_by_the_synthetic_unit():
    # The scoring side replaces the whole compute+collective term with the
    # measured cell, so a cell FASTER than the synthesized model is the
    # truth for that link. The floor must follow that branch: taking the
    # synthetic unit's max on top would claim 1.1s per layer where scoring
    # pays 0.2s, under-estimating the throughput ceiling and pruning the
    # true optimum.
    profile = PrimitiveProfile(
        compute_seconds_by_tp={2: 0.5},
        collective_seconds_by_tp={2: 0.6},
        stage_cell_seconds={(2, LinkClass.INTRA_NODE): 0.2},
    )
    tables = _build(profile, 2, reachable_tp_links=frozenset({LinkClass.INTRA_NODE}))
    assert tables.stage_unit_lb[2] == 0.2


def test_unprobed_tp_floor_is_capped_by_the_scoring_compute_table():
    # The scoring side resolves per-layer compute through the COMPUTE table
    # (``resolve_stage_compute``), never through the GEMM-floor table — and
    # the two tables carry no size ordering at unprobed sizes. With only
    # tp2 probed, scoring pays compute[2] * 2 / 1 = 0.02 at tp1 while the
    # floor table extrapolates to 0.2: the bound must follow the scoring
    # table, not the floor.
    from megatron.core.recovery_decision.perf_models import resolve_stage_compute
    from megatron.core.recovery_decision.primitive_profiler import GEMM_FLOOR_REF_FLOPS
    from recovery_decision_test_shims import DeltaQStore

    profile = PrimitiveProfile(
        compute_seconds_by_tp={2: 0.01},
        collective_seconds_by_tp={2: 0.0},
        gemm_floor_seconds_by_tp={2: 0.1},
    )
    tables = BoundsTables.build(
        profile=profile,
        measurement=DeltaQStore(),
        fault_model=FAULT_MODEL,
        num_ranks=2,
        layer_flops=GEMM_FLOOR_REF_FLOPS,  # the roofline factor is 1: floor seconds pass through
    )
    scored, _measured = resolve_stage_compute(profile, 1, LinkClass.INTRA_NODE, default=1.0)
    assert scored == pytest.approx(0.02)
    assert tables.stage_unit_lb[1] == pytest.approx(0.02)
    # A genuinely LOWER roofline floor still tightens the bound where it is
    # admissible: the cap only removes the floor where it exceeds scoring.
    weak = PrimitiveProfile(
        compute_seconds_by_tp={2: 0.01},
        collective_seconds_by_tp={2: 0.0},
        gemm_floor_seconds_by_tp={2: 0.002},
    )
    weak_tables = BoundsTables.build(
        profile=weak,
        measurement=DeltaQStore(),
        fault_model=FAULT_MODEL,
        num_ranks=2,
        layer_flops=GEMM_FLOOR_REF_FLOPS,
    )
    assert weak_tables.stage_unit_lb[1] == pytest.approx(0.004)
    assert weak_tables.stage_unit_lb[1] < tables.stage_unit_lb[1]


def test_floor_admissible_against_the_scoring_side():
    profile = PrimitiveProfile(
        compute_seconds_by_tp={1: 30e-6, 2: 9e-6, 4: 5e-6},
        collective_seconds_by_tp={1: 40e-6, 2: 190e-6, 4: 380e-6},
        p2p_seconds_by_link={LinkClass.CROSS_NODE: 25e-6},
        stage_cell_seconds={
            (1, LinkClass.INTRA_NODE): 4.0e-3,
            (2, LinkClass.INTRA_NODE): 3.0e-3,
            (4, LinkClass.INTRA_NODE): 2.0e-3,
        },
    )
    topology = _two_node_one_rack()
    links = reachable_link_classes(topology)
    tables = _build(profile, 4, reachable_tp_links=links)
    for tp in (1, 2, 4):
        for link in links:
            seconds, _measured = resolve_stage_compute(profile, tp, link, default=1.0)
            collective = 190e-6 if tp == 2 else (40e-6 if tp == 1 else 380e-6)
            exact_per_layer = seconds if _measured else seconds + collective
            assert exact_per_layer >= tables.stage_unit_lb[tp], (tp, link)


def test_reachable_link_classes_follow_the_topology():
    single = PhysicalTopology(
        num_nodes=1,
        gpus_per_node=4,
        rank_to_node={rank: 0 for rank in range(4)},
        rank_to_local_gpu={rank: rank for rank in range(4)},
        node_to_rack={0: 0},
    )
    assert reachable_link_classes(single) == frozenset({LinkClass.INTRA_NODE})
    assert reachable_link_classes(_two_node_one_rack()) == frozenset(
        {LinkClass.INTRA_NODE, LinkClass.CROSS_NODE}
    )
    # two same-rack nodes plus one cross-rack node: the two same-rack nodes
    # supply CROSS_NODE, the rack pair supplies CROSS_RACK.
    three_node = PhysicalTopology(
        num_nodes=3,
        gpus_per_node=1,
        rank_to_node={0: 0, 1: 1, 2: 2},
        rank_to_local_gpu={0: 0, 1: 0, 2: 0},
        node_to_rack={0: 0, 1: 0, 2: 1},
    )
    assert reachable_link_classes(three_node) == frozenset(
        {LinkClass.INTRA_NODE, LinkClass.CROSS_NODE, LinkClass.CROSS_RACK}
    )
    # with only two nodes, both cross-node classes are unreachable: the lone
    # node pair sits in different racks, so CROSS_RACK is the only cross class.
    two_node = _two_node_two_rack()
    assert reachable_link_classes(two_node) == frozenset(
        {LinkClass.INTRA_NODE, LinkClass.CROSS_RACK}
    )
