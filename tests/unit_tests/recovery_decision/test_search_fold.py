"""Layer folding inside the search must price transfers exactly (pure CPU).

The search plans migrations over a layer-folded schema and weights each
representative by the number of layers it stands for; the weighted transfer
cut must equal the cut of the full build_migration_plan.
"""

import random

import pytest
from megatron.core.nonuniform_parallel_migration import build_migration_plan
from megatron.core.recovery_decision.constraints import RecoveryConstraintChecker
from megatron.core.recovery_decision.rmodel import (BwTrack,
                                                    migration_bytes_by_phase,
                                                    t_tr_cut)
from megatron.core.recovery_decision.search import RecoverySearch
from recovery_decision_test_utils import (QWEN3_8B_DIMS,
                                          mixed_param_schema_for_layers,
                                          random_layout)

NUM_LAYERS = 12
TRACK = BwTrack(per_gpu_bytes_per_s=2e6, name="spec")


def _search(source, failed, schema):
    checker = RecoveryConstraintChecker(
        source=source,
        failed_ranks=frozenset(failed),
        model_dims=QWEN3_8B_DIMS,
        global_batch_size=8,
        micro_batch_size=1,
    )
    return RecoverySearch(
        source=source,
        failed_ranks=failed,
        param_schema=schema,
        checker=checker,
        qmodel=None,
        rmodel=None,
        hazard=None,
        bw_lb=TRACK,
        mode="certified",
        legal_tps=(1, 2, 4),
    )


def test_folded_transfer_cut_equals_full_plan():
    rng = random.Random(1207)
    schema = mixed_param_schema_for_layers(NUM_LAYERS)
    compared = folded = 0
    for _case in range(300):
        world = rng.randint(4, 16)
        old = random_layout(rng, range(world), NUM_LAYERS)
        failed = frozenset(rng.sample(range(world), rng.randint(0, min(3, world - 1))))
        new = random_layout(rng, [r for r in range(world) if r not in failed], NUM_LAYERS)
        try:
            full = build_migration_plan(old, new, schema, failed)
        except ValueError:
            full = None
        planned = _search(old, failed, schema)._plan_for(new)
        assert (planned is None) == (full is None)
        if full is None:
            continue
        plan, weights = planned
        compared += 1
        folded += sum(weights.values()) > len(weights)
        assert t_tr_cut(plan, TRACK, weights) == pytest.approx(
            t_tr_cut(full, TRACK), rel=1e-12, abs=0.0
        )
        assert migration_bytes_by_phase(plan, weights) == migration_bytes_by_phase(full)
    assert compared > 100
    assert folded > 50  # folding genuinely engages
