# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Scoring-primitive tests: the canonical evaluation order and the utility seam.

``score_candidates`` is the single definition of the scoring path — the
certifier's running best, the decision store, and any recompute all compute
through its ``(-utility, name)`` order. ``utility`` applies the frozen
exact-match Delta-Q residual and then the fault-cycle gain.
"""

from megatron.core.recovery_decision.context import template_id_of_layout
from megatron.core.recovery_decision.fault_cycle import FaultModel
from recovery_decision_test_shims import DeltaQStore, FullLayoutSample
from megatron.core.recovery_decision.perf_models import ModelByteBudget, placement_descriptor
from megatron.core.recovery_decision.portfolio import (
    StaticEval,
    score_candidates,
    structural_key,
    utility,
)
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.skeleton_library import enumerate_skeletons
from megatron.core.recovery_decision.static_identity import physical_features
from recovery_decision_test_utils import (
    layout_three_replicas,
    single_node_topology,
)

_PROFILE = PrimitiveProfile.synthetic_default((1, 2))
_BUDGET = ModelByteBudget(1024, num_layers=2)
_FAULT_MODEL = FaultModel(1.0, 3600.0)


def _statics(layout, fault=(0,), topology=None):
    from megatron.core.recovery_decision.placement import (
        prepare_placement_context,
        realize_candidate,
    )
    from megatron.core.recovery_decision.portfolio import static_eval

    topology = topology or single_node_topology(layout.num_active_ranks)
    surviving = tuple(rank for rank in layout.active_ranks if rank not in fault)
    context = prepare_placement_context(layout, surviving, topology)
    pairs = []
    for skeleton in enumerate_skeletons(layout, fault):
        realized_placement = realize_candidate(context, skeleton)
        static = static_eval(realized_placement, profile=_PROFILE, budget=_BUDGET)
        pairs.append((realized_placement.realized, static))
    return pairs


def test_score_candidates_orders_by_descending_utility():
    layout = layout_three_replicas()
    evaluations = score_candidates(
        _statics(layout), measurement=DeltaQStore(), fault_model=_FAULT_MODEL
    )
    assert len(evaluations) >= 2
    assert [repr(item.utility) for item in evaluations] == sorted(
        (repr(item.utility) for item in evaluations), reverse=True
    )


def test_score_candidates_breaks_ties_by_skeleton_name():
    layout = layout_three_replicas()
    pairs = _statics(layout)
    # Force a full utility tie: every candidate scores the same J, so the
    # canonical order must fall through to the name tie-break.
    tied_static = pairs[0][1]
    evaluations = score_candidates(
        ((skeleton, tied_static) for skeleton, _ in pairs),
        measurement=DeltaQStore(),
        fault_model=_FAULT_MODEL,
    )
    names = [item.skeleton.name for item in evaluations]
    assert names == sorted(names)
    assert len(set(names)) == len(names)


def test_utility_applies_residual_then_fault_cycle_gain():
    layout = layout_three_replicas()
    topology = single_node_topology(layout.num_active_ranks)
    skeleton, static = _statics(layout, topology=topology)[0]
    empty_j, empty_q, seconds = utility(static, measurement=DeltaQStore(), fault_model=_FAULT_MODEL)
    assert empty_q == static.q_low  # empty store: Q_hat = Q_L
    assert seconds == static.recovery_seconds

    residual = 2.5
    keyed = DeltaQStore(
        (
            FullLayoutSample(
                template_id=static.template_id,
                placement=static.descriptor,
                measured_throughput=static.q_low + residual,
                low_fidelity_throughput=static.q_low,
            ),
        )
    )
    keyed_j, keyed_q, _ = utility(static, measurement=keyed, fault_model=_FAULT_MODEL)
    assert keyed_q == static.q_low + residual
    assert keyed_j > empty_j > 0.0


def test_q_hat_post_serves_a_zero_measurement_exactly():
    # A measured throughput of 0.0 is a measurement: the identity prices at
    # zero utility, never at the analytical estimate — and never at the
    # estimate recomposed with a stored difference, which would drift with
    # every run's re-profiled primitives.
    layout = layout_three_replicas()
    skeleton, static = _statics(layout)[0]
    zero = DeltaQStore(
        (
            FullLayoutSample(
                template_id=static.template_id,
                placement=static.descriptor,
                measured_throughput=0.0,
                low_fidelity_throughput=static.q_low + 10.0,
            ),
        )
    )
    assert zero.measured(static.template_id, static.descriptor) == 0.0
    assert zero.q_hat_post(static.q_low, static.template_id, static.descriptor) == 0.0
    assert utility(static, measurement=zero, fault_model=_FAULT_MODEL)[1] == 0.0


def test_structural_key_partitions_retire_from_reconfigure():
    layout = layout_three_replicas()
    for skeleton in enumerate_skeletons(layout, [0]):
        key = structural_key(skeleton)
        assert key[1] == skeleton.is_retire
        assert key[0] == skeleton.template_id
    retire_keys = {structural_key(s) for s in enumerate_skeletons(layout, [0]) if s.is_retire}
    reconfigure_keys = {
        structural_key(s) for s in enumerate_skeletons(layout, [0]) if not s.is_retire
    }
    assert retire_keys and reconfigure_keys
    assert not (retire_keys & reconfigure_keys)
