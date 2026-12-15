"""T1 topology replay for the per-rank recovery communication model."""
from dataclasses import replace

import pytest
from experiments.e2e_eval.config import MODELS, layout

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout
from megatron.core.recovery_decision.rmodel import T1_ABORT_S, RModel
from scripts.rccl_recovery_timeline import decode_rank


def historical_layouts(world):
    spec = layout(MODELS["8b"], world)
    for replica in spec["replicas"]:
        for stage, start in zip(replica["stages"], range(0, 36, 9)):
            stage["layers"] = [start, start + 9]
    source = NonuniformParallelLayout.from_dict(spec)
    spec["replicas"][0]["stages"] = [
        dict(layers=[0, 20], tp_size=8, ranks=list(range(8))),
        dict(layers=[20, 30], tp_size=4, ranks=[8, 9, 10, 11]),
        dict(layers=[30, 34], tp_size=2, ranks=[12, 14]),
        dict(layers=[34, 36], tp_size=1, ranks=[15]),
    ]
    return source, NonuniformParallelLayout.from_dict(spec)


@pytest.mark.parametrize("size,world,active", [(32, 1.95, 1.93), (64, 2.11, 1.97)])
def test_recovery_group_decomposition(size, world, active):
    source, target = historical_layouts(size)
    model = RModel(0., 0., 0., use_rccl_prior=True, abort_per_group_s=T1_ABORT_S)
    row = model.group_components(source, target)
    assert row["world_s"] == world and row["active_serial_s"] == active
    assert row["abort_count"] == 12 and row["abort_s"] == pytest.approx(T1_ABORT_S * 12)
    assert row["serial_init_s"] == pytest.approx(sum(row["serial_by_namespace_s"].values()))
    assert model.group_cost(source, target) == pytest.approx(row["abort_s"] + row["serial_init_s"])
    concurrent = replace(model, parallel_init=True, parallel_abort=True).group_components(source, target)
    assert concurrent["abort_s"] == T1_ABORT_S
    assert concurrent["init_s"] == row["parallel_init_floor_s"] < row["serial_init_s"]
    assert replace(model, defer_abort=True).group_cost(source, target) == row["serial_init_s"]
    assert replace(model, reuse_groups=True).group_cost(source, source) == 0


@pytest.mark.parametrize("world,abort,init", [(32, .813036, 6.306235), (64, .962089, 8.426443)])
def test_production_groups_include_contended_parallel_warmup(world, abort, init):
    source, target = historical_layouts(world)
    model = RModel(0., 0., 0., use_rccl_prior=True, abort_per_group_s=T1_ABORT_S,
                   sequence_parallel=False, parallel_init=True, parallel_abort=True)
    row = model.group_components(source, target)
    assert row["stage_a_init_prior"] and row["stage_a_abort_prior"]
    assert row["init_s"] == init > row["parallel_init_floor_s"]
    serial = replace(model, parallel_init=False, warm_singletons=False)
    row_serial = serial.group_components(source, target)
    assert row_serial["init_s"] == row_serial["serial_init_s"]
    assert not row_serial["stage_a_init_prior"]
    assert row_serial["init_s"] < row["serial_init_s"]
    assert row["abort_s"] == abort
    assert model.group_cost(source, target) == pytest.approx(abort + init)
    assert replace(model, defer_abort=True).group_components(source, target)["deferred_abort_s"] == abort
    sp = replace(model, sequence_parallel=True).group_components(source, target)
    assert not sp["stage_a_init_prior"]
    assert sp["init_s"] == sp["serial_init_s"]
    assert not replace(model, reuse_groups=True).group_components(source, target)["stage_a_abort_prior"]


def test_world_table_prices_final_active_count():
    source, target = historical_layouts(32)
    model = RModel(2., 0., 0., use_rccl_prior=True, world_connect_s_by_size={31: 2., 16: 1.2})
    retired = NonuniformParallelLayout((target.replicas[-1],))
    row = model.group_components(source, retired)
    assert row["world_s"] == 1.2 and row["active_serial_s"] == 1.13


def test_abort_pairing_uses_pg_identity():
    lines = [
        "I1212 08:00:00.000000 [PG ID 1 PG GUID 1 Rank 0] initialization options: size: 1,",
        "Init timings - API: rank 0 nranks 31 total 1.95 (topo 0.5)",
        '{"event": "fault_detected"}',
        "I1212 08:00:00.500000 [PG ID 1 PG GUID 1 Rank 0] Launching ProcessGroupNCCL abort",
        "I1212 08:00:01.400000 [PG ID 1 PG GUID 1 Rank 0] ProcessGroupNCCL aborts successfully",
        "I1212 08:00:01.410000 [PG ID 12 PG GUID 1 Rank 0] initialization options: size: 31,",
        "Init timings - API: rank 0 nranks 31 total 1.93 (topo 0.48)",
    ]
    row = decode_rank(lines, 0, 31)
    assert row["aborts"][0]["size"] == 1 and row["abort_s"] == pytest.approx(.9)
    assert row["world"]["init_s"] == 1.95 and row["groups"][0]["init_s"] == 1.93
