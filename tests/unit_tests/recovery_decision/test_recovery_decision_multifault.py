# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Multi-fault coverage regression tests.

Pins the invariant that a scheduled fault chain resolves within the compiled
decision store (goal.md §6c: ``test_multifault_chain_resolves_within_domain``),
and that the coverage depth/cardinality are bounded to the actual schedule. The
default ``--recovery-coverage-depth 1`` store only covers the initial layout;
without these guards a second scheduled fault used to abort at runtime with
``UNSEEN_RECOVERY_CONTEXT`` instead of failing fast at startup.

Parametrized over BOTH compile implementations — the frozen exhaustive oracle
and the production coverage build (``process_source_layer`` +
``expand_chain`` with the SC2 certifier) — so the suite keeps executing the
production path whose coverage domain it exists to guard.
"""

import pytest

from megatron.core.nonuniform_parallel_recovery_policy import (
    NonuniformParallelPrototypeFaultEvent,
    required_coverage_bounds,
)
from megatron.core.recovery_decision.coverage import expand_chain, process_source_layer
from megatron.core.recovery_decision.engine import OnlineRecoveryEngine
from megatron.core.recovery_decision.fault_cycle import FaultModel
from recovery_decision_test_shims import DeltaQStore
from megatron.core.recovery_decision.perf_models import ModelByteBudget
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.search import Certifier
from recovery_decision_oracle import oracle_compile_coverage_graph
from recovery_decision_test_utils import (
    layout_three_replicas,
    single_node_topology,
)

IMPLS = ["oracle", "production"]


def _faults(*kill_ranks_sets):
    return tuple(
        NonuniformParallelPrototypeFaultEvent(iteration=10 * (index + 1), kill_ranks=tuple(ranks))
        for index, ranks in enumerate(kill_ranks_sets)
    )


def _coverage_engine(impl, layout, topology, *, depth, cardinality, k=4):
    profile = PrimitiveProfile.synthetic_default((1, 2))
    budget = ModelByteBudget(1024, num_layers=2)
    fault_model = FaultModel(1.0, 3600.0)
    model_dims = {"hidden_size": 8, "num_attention_heads": 2, "ffn_hidden_size": 16}
    options = dict(
        source_layout=layout,
        topology=topology,
        profile=profile,
        budget=budget,
        cardinality=cardinality,
        depth=depth,
        model_dims=model_dims,
        num_representatives=k,
    )
    if impl == "oracle":
        compiled = oracle_compile_coverage_graph(
            **options, measurement=DeltaQStore(), fault_model=fault_model
        )
        decisions = {
            (record.source, record.delta): record.argmax for record in compiled.realizations
        }
        covered_keys = compiled.covered_keys
    else:
        build = process_source_layer(**options)
        certifier = Certifier(
            build,
            topology=topology,
            profile=profile,
            budget=budget,
            measurement=DeltaQStore(),
            fault_model=fault_model,
            model_dims=model_dims,
            num_ranks=layout.num_active_ranks,
        )
        expand_chain(
            build,
            **{key: value for key, value in options.items() if key != "num_representatives"},
            certifier=certifier,
        )
        decisions = {(record.source, record.delta): record.best for record in build.records}
        covered_keys = frozenset(build.covered_keys)
    return OnlineRecoveryEngine(topology=topology, decisions=decisions, covered_keys=covered_keys)


def test_required_coverage_bounds_tracks_schedule():
    assert required_coverage_bounds(()) == (1, 1)
    assert required_coverage_bounds(_faults([0])) == (1, 1)
    assert required_coverage_bounds(_faults([0], [2])) == (2, 1)
    assert required_coverage_bounds(_faults([0], [2, 3])) == (2, 2)
    assert required_coverage_bounds(_faults([0, 1], [2], [4, 5])) == (3, 2)


@pytest.mark.parametrize("impl", IMPLS)
def test_validate_schedule_resolves_two_fault_chain_within_domain(impl):
    layout = layout_three_replicas()
    topology = single_node_topology(6)
    engine = _coverage_engine(impl, layout, topology, depth=2, cardinality=1)
    # fault1 kills rank 0 (replica 0); fault2 kills rank 2 (replica 1 survives fault1).
    final = engine.validate_recovery_schedule(layout, _faults([0], [2]))
    assert final.num_active_ranks < layout.num_active_ranks


@pytest.mark.parametrize("impl", IMPLS)
def test_validate_schedule_detects_uncovered_second_fault(impl):
    """A depth=1 portfolio does not cover the post-recovery layout, so fault 2's key
    is absent from the compiled domain. This must surface at startup rather than as a
    runtime UNSEEN_RECOVERY_CONTEXT abort."""
    layout = layout_three_replicas()
    topology = single_node_topology(6)
    engine = _coverage_engine(impl, layout, topology, depth=1, cardinality=1)
    with pytest.raises(ValueError, match="not covered by the compiled decision"):
        engine.validate_recovery_schedule(layout, _faults([0], [2]))


@pytest.mark.parametrize("impl", IMPLS)
def test_validate_schedule_detects_infeasible_kill_ranks(impl):
    layout = layout_three_replicas()
    topology = single_node_topology(6)
    engine = _coverage_engine(impl, layout, topology, depth=1, cardinality=1)
    with pytest.raises(ValueError, match="not present in the layout recovered"):
        engine.validate_recovery_schedule(layout, _faults([0], [99]))
