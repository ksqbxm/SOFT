# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Recovery P2P after a middle-rank failure: pairing, peer mapping and waves.

Every survivor builds its real transfer handle, opens its connections with the
real ``connect_recovery_peers`` and runs the real ``launch_async_segments`` on
meta tensors; ``batch_isend_irecv`` only records. The host waits after the
connects and after each phase, so each phase on its own must pair up exactly,
address peers by their rebuilt (distributed) rank, stay within the per-wave
caps, and complete under grouped-P2P semantics (no batch waits on a peer batch
queued behind it); no wave may open a connection.
"""

import collections
from types import SimpleNamespace

import pytest
import torch

import megatron.core.nonuniform_parallel as nonuniform_parallel
import megatron.core.nonuniform_parallel_recovery_transfer as recovery_transfer
from megatron.core.nonuniform_parallel import (
    NonuniformParallelLayout,
    NonuniformParallelRankMapping,
    ParameterSemanticId,
)
from megatron.core.nonuniform_parallel_layout import rebuild_target_replica_ids
from megatron.core.nonuniform_parallel_migration import (
    DONOR,
    INTRA_REPLICA,
    SELF,
    ParameterSpec,
    build_migration_plan,
    build_ownership_index,
)
from megatron.core.nonuniform_parallel_recovery_transfer import (
    RecoveryContext,
    RecoveryStateKey,
    RecoveryStateKind,
    build_recovery_transfer_handle,
    connect_recovery_peers,
    launch_async_segments,
    local_shard_shape,
)


def _layout(replicas):
    return NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": replica_id,
                    "num_microbatches": 4,
                    "stages": [
                        {"layers": [l0, l1], "tp_size": len(ranks), "ranks": list(ranks)}
                        for l0, l1, ranks in stages
                    ],
                }
                for replica_id, stages in enumerate(replicas)
            ],
        }
    )


def _grid(num_replicas, num_stages, tp, num_layers):
    per = num_layers // num_stages
    width = num_stages * tp
    return [
        [
            (s * per, (s + 1) * per, range(r * width + s * tp, r * width + (s + 1) * tp))
            for s in range(num_stages)
        ]
        for r in range(num_replicas)
    ]


def _schema(num_layers):
    schema = {
        ParameterSemanticId("embedding", None, "word_embeddings.weight"): ParameterSpec(
            0, 1, (240, 120)
        ),
        ParameterSemanticId("final_norm", None, "norm.weight"): ParameterSpec(None, 1, (120,)),
        ParameterSemanticId("output", None, "lm_head.weight"): ParameterSpec(0, 1, (240, 120)),
    }
    for layer in range(num_layers):
        for name, spec in (
            ("linear_qkv.weight", ParameterSpec(0, 1, (240, 120))),
            ("linear_fc1.weight", ParameterSpec(0, 2, (480, 120))),
            ("linear_proj.weight", ParameterSpec(1, 1, (120, 240))),
            ("layer_norm_weight", ParameterSpec(None, 1, (120,))),
        ):
            schema[ParameterSemanticId("decoder", layer, name)] = spec
    return schema


def _scenario_64_kill_13():
    # The planner's decision for TP4PP4 x4 (36 layers) losing rank 13: the
    # damaged replica refolds onto TP8/TP4/TP2/TP1 across nodes 0 and 1.
    source = _grid(4, 4, 4, 36)
    target = [
        [(0, 20, range(0, 8)), (20, 30, range(8, 12)), (30, 34, (12, 14)), (34, 36, (15,))]
    ] + source[1:]
    return _layout(source), _layout(target), 13, 36


def _scenario_16_kill_5():
    source = _grid(2, 2, 4, 8)
    target = [[(0, 5, range(0, 4)), (5, 7, (4, 6)), (7, 8, (7,))]] + source[1:]
    return _layout(source), _layout(target), 5, 8


def _record_recovery_p2p(monkeypatch, source, target, failed, num_layers):
    """Connect and launch every survivor's transfer; return per-rank batches per phase."""

    schema = _schema(num_layers)
    plan = build_migration_plan(source, target, schema, failed_ranks={failed})
    mapping = NonuniformParallelRankMapping(tuple(sorted(target.active_ranks)))
    monkeypatch.setattr(nonuniform_parallel, "_NONUNIFORM_PARALLEL_RANK_MAPPING", mapping)
    monkeypatch.setattr(recovery_transfer.dist, "is_initialized", lambda: True)
    group = object()
    monkeypatch.setattr(
        recovery_transfer.dist,
        "P2POp",
        lambda op, tensor, peer, op_group: (
            op is recovery_transfer.dist.isend,
            peer,
            tensor.numel() * tensor.element_size(),
            op_group,
        ),
    )
    batches = []
    monkeypatch.setattr(
        recovery_transfer.dist, "batch_isend_irecv", lambda ops: batches.append(list(ops)) or []
    )

    keys = tuple(
        sorted(
            RecoveryStateKey(semantic, kind, dtype)
            for semantic in schema
            for kind, dtype in (
                (RecoveryStateKind.MODEL, torch.bfloat16),
                (RecoveryStateKind.MASTER, torch.float32),
                (RecoveryStateKind.EXP_AVG, torch.float32),
            )
        )
    )
    context = RecoveryContext(source, target, plan, frozenset({failed}), 1, 3, recovery_group=group)
    old_index = build_ownership_index(source, schema)
    rebuild = rebuild_target_replica_ids(source, target)
    replica_of = {rank: replica.replica_id for replica in target.replicas for rank in replica.ranks}

    connects, donors, intras = {}, {}, {}
    for rank in sorted(target.active_ranks):
        sources = {
            key: torch.empty(
                local_shard_shape(schema[key.semantic_id], old_index[(key.semantic_id, rank)]),
                dtype=key.dtype,
                device="meta",
            )
            for key in keys
            if (key.semantic_id, rank) in old_index
        }
        rebuilds = replica_of[rank] in rebuild
        handle = build_recovery_transfer_handle(
            context, schema, keys, sources, {}, rank=rank,
            device=torch.device("meta"), allocate_local_targets=rebuilds,
        )
        batches.clear()
        connect_recovery_peers(handle)
        connects[rank] = list(batches)
        batches.clear()
        # Same phases as the training loop: DONOR on every survivor, then
        # SELF + INTRA_REPLICA only on ranks of a rebuilt target replica, each
        # completed on the host before the next.
        launch_async_segments(handle, {DONOR})
        handle.wait()
        donors[rank] = list(batches)
        batches.clear()
        if rebuilds:
            launch_async_segments(handle, {SELF, INTRA_REPLICA})
            handle.wait()
        intras[rank] = list(batches)
    return connects, donors, intras, mapping, plan, rebuild, replica_of, group


def _assert_pairs_match_and_complete(per_rank, mapping, group, max_ops, max_bytes):
    sends = collections.defaultdict(list)
    recvs = collections.defaultdict(list)
    for rank, batches in per_rank.items():
        for index, batch in enumerate(batches):
            assert batch, f"rank {rank} submitted an empty batch"
            assert len(batch) <= max_ops, (rank, index, len(batch))
            for is_send, peer, nbytes, op_group in batch:
                assert op_group is group
                logical_peer = mapping.logical_rank(peer)
                pair = (rank, logical_peer) if is_send else (logical_peer, rank)
                (sends if is_send else recvs)[pair].append((nbytes, rank, index))

    assert sends.keys() == recvs.keys()
    # Union every matched send/recv batch: matched ops must run in one group.
    parent = {}

    def find(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for pair, sent in sends.items():
        received = recvs[pair]
        assert [nbytes for nbytes, _, _ in sent] == [nbytes for nbytes, _, _ in received], pair
        for (_, send_rank, send_batch), (_, recv_rank, recv_batch) in zip(sent, received):
            parent[find((send_rank, send_batch))] = find((recv_rank, recv_batch))

    classes = collections.defaultdict(set)
    for rank, batches in per_rank.items():
        for index in range(len(batches)):
            classes[find((rank, index))].add((rank, index))
    for members in classes.values():
        assert len({rank for rank, _ in members}) == len(members), "one rank twice in a wave"
        wave_bytes = sum(
            nbytes
            for rank, index in members
            for is_send, _, nbytes, _ in per_rank[rank][index]
            if is_send
        )
        assert wave_bytes <= max_bytes

    # Grouped-P2P execution: a wave completes once it heads every member's
    # queue. Any batch left over is a deadlock.
    heads = {rank: 0 for rank in per_rank}
    progressed = True
    while progressed:
        progressed = False
        for members in classes.values():
            if all(heads[rank] == index for rank, index in members):
                for rank, _ in members:
                    heads[rank] += 1
                progressed = True
    stuck = {rank: heads[rank] for rank in per_rank if heads[rank] < len(per_rank[rank])}
    assert not stuck, f"recovery P2P deadlocks at {stuck}"


@pytest.mark.parametrize("scenario", [_scenario_64_kill_13, _scenario_16_kill_5])
@pytest.mark.parametrize("small_waves", [False, True])
def test_recovery_p2p_pairing_after_middle_rank_failure(monkeypatch, scenario, small_waves):
    source, target, failed, num_layers = scenario()
    max_ops, max_bytes = recovery_transfer.RECOVERY_WAVE_MAX_OPS, 64 * 1024 * 1024
    if small_waves:
        # Multi-chunk items and both caps binding: 57600-element fc1 shards
        # split into 15 chunks, so a wave holds at most one of them.
        monkeypatch.setattr(recovery_transfer, "RECOVERY_CHUNK_NUMEL", 4096)
        monkeypatch.setattr(recovery_transfer, "RECOVERY_WAVE_MAX_OPS", 16)
        monkeypatch.setenv("NU_RECOVERY_WAVE_MB", "1")
        max_ops, max_bytes = 16, 1024 * 1024

    connects, donors, intras, mapping, plan, rebuild, replica_of, group = _record_recovery_p2p(
        monkeypatch, source, target, failed, num_layers
    )

    for phase in (connects, donors, intras):
        _assert_pairs_match_and_complete(phase, mapping, group, max_ops, max_bytes)
    assert any(donors.values()) and any(intras.values())
    per_rank = {rank: donors[rank] + intras[rank] for rank in donors}
    if small_waves:
        assert max(len(batches) for batches in per_rank.values()) > 4

    # Ranks above the failed one shift down by one in the rebuilt world.
    peers_seen = {
        (mapping.logical_rank(peer), peer)
        for batches in per_rank.values()
        for batch in batches
        for _, peer, _, _ in batch
    }
    assert (failed + 1, failed) in peers_seen and (failed + 2, failed + 1) in peers_seen
    assert all(peer == logical - (logical > failed) for logical, peer in peers_seen)

    # Each rank opens exactly the connections its waves use, one 1-byte pair
    # per batch in ascending color order. Incident edges never share a color.
    # No wave should open a fresh connection while another is in flight.
    rounds = recovery_transfer._peer_connection_rounds(plan.segments)
    color = {}
    for number, edges in enumerate(rounds):
        assert len({r for edge in edges for r in edge}) == 2 * len(edges)
        for edge in edges:
            assert edge not in color
            color[edge] = number

    def directed_pairs(rank, batches):
        return [
            (rank, mapping.logical_rank(peer)) if is_send else (mapping.logical_rank(peer), rank)
            for batch in batches
            for is_send, peer, _, _ in batch
        ]

    for rank in per_rank:
        assert all(len(batch) == 1 and batch[0][2] == 1 for batch in connects[rank])
        connected = directed_pairs(rank, connects[rank])
        colors = [color[edge] for edge in connected]
        assert colors == sorted(set(colors))
        assert set(connected) == set(directed_pairs(rank, per_rank[rank]))

    # INTRA_REPLICA traffic stays inside rebuilt replicas; healthy ranks only
    # ever act as DONOR sources.
    intra = [s for s in plan.segments if s.source_class == INTRA_REPLICA]
    donor_sources = {s.source_rank for s in plan.segments if s.source_class == DONOR}
    assert intra and donor_sources
    assert all(replica_of[s.target_rank] in rebuild for s in intra)
    talking = {rank for rank, batches in per_rank.items() if batches}
    assert {rank for rank in talking if replica_of[rank] not in rebuild} == {
        rank for rank in donor_sources if replica_of[rank] not in rebuild
    }


@pytest.mark.parametrize(
    "env, message",
    [
        ({"NU_RECOVERY_WAVE_MB": "0"}, "NU_RECOVERY_WAVE_MB"),
        ({"NU_RECOVERY_WAVE_MB": "abc"}, "NU_RECOVERY_WAVE_MB"),
        ({"NU_RECOVERY_SYNC_WAVES": "2"}, "NU_RECOVERY_SYNC_WAVES"),
    ],
)
def test_recovery_wave_env_rejects_invalid_values(monkeypatch, env, message):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=message):
        recovery_transfer._recovery_wave_settings()


@pytest.mark.parametrize("wave_mb, expected_mb", [(None, 64), ("64", 64), ("256", 256)])
def test_recovery_wave_env_defaults_and_override(monkeypatch, wave_mb, expected_mb):
    monkeypatch.delenv("NU_RECOVERY_WAVE_MB", raising=False)
    monkeypatch.delenv("NU_RECOVERY_SYNC_WAVES", raising=False)
    if wave_mb is not None:
        monkeypatch.setenv("NU_RECOVERY_WAVE_MB", wave_mb)
    assert recovery_transfer._recovery_wave_settings() == (expected_mb * 1024 * 1024, False)


def _record_host_waits(monkeypatch):
    """Fake ``batch_isend_irecv`` logging each batch and each request wait."""

    events = []

    class _Request:
        def __init__(self, index):
            self.index = index

        def wait(self):
            events.append(("wait", self.index))

    def batch(ops):
        index = sum(1 for entry in events if entry[0] == "batch")
        events.append(("batch", index, len(ops)))
        return [_Request(index)]

    monkeypatch.setattr(recovery_transfer.dist, "batch_isend_irecv", batch)
    return events


def _assert_each_batch_waited_before_the_next(events):
    batches = [entry for entry in events if entry[0] == "batch"]
    assert len(batches) >= 2
    assert events == [entry for batch in batches for entry in (batch, ("wait", batch[1]))]
    return batches


def _rank_4_handle_after_rank_5_failure(monkeypatch):
    """Rebuilt TP2 stage of the 16-card case: receives layers 5-6, sends 4 and 7."""

    source, target, failed, num_layers = _scenario_16_kill_5()
    schema = _schema(num_layers)
    plan = build_migration_plan(source, target, schema, failed_ranks={failed})
    monkeypatch.setattr(
        nonuniform_parallel,
        "_NONUNIFORM_PARALLEL_RANK_MAPPING",
        NonuniformParallelRankMapping(tuple(sorted(target.active_ranks))),
    )
    monkeypatch.setattr(recovery_transfer.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        recovery_transfer.dist, "P2POp",
        lambda op, tensor, peer, group: SimpleNamespace(op=op, tensor=tensor, peer=peer, group=group),
    )
    keys = tuple(
        sorted(RecoveryStateKey(semantic, RecoveryStateKind.MODEL, torch.float32)
               for semantic in schema)
    )
    rank = 4
    old_index = build_ownership_index(source, schema)
    context = RecoveryContext(source, target, plan, frozenset({failed}), 1, 3, recovery_group=object())
    return build_recovery_transfer_handle(
        context, schema, keys,
        {
            key: torch.empty(local_shard_shape(schema[key.semantic_id],
                                               old_index[(key.semantic_id, rank)]),
                             dtype=key.dtype, device="meta")
            for key in keys
            if (key.semantic_id, rank) in old_index
        },
        {}, rank=rank, device=torch.device("meta"), allocate_local_targets=True,
    )


def test_recovery_sync_waves_wait_each_wave_before_the_next(monkeypatch):
    monkeypatch.setattr(recovery_transfer, "RECOVERY_WAVE_MAX_OPS", 2)
    monkeypatch.setenv("NU_RECOVERY_SYNC_WAVES", "1")
    handle = _rank_4_handle_after_rank_5_failure(monkeypatch)
    events = _record_host_waits(monkeypatch)
    store = SimpleNamespace(set=lambda *a: None, wait=lambda *a: None)
    launch_async_segments(handle, {DONOR}, wave_sync_store=store, wave_sync_ranks=(handle.rank,))
    launch_async_segments(handle, {SELF, INTRA_REPLICA}, wave_sync_store=store, wave_sync_ranks=(handle.rank,))

    _assert_each_batch_waited_before_the_next(events)


def test_recovery_peer_connect_waits_each_pair_before_the_next(monkeypatch):
    # A connection is opened only once the previous one is complete on the
    # host, so no connect ever overlaps in-flight work of this rank.
    handle = _rank_4_handle_after_rank_5_failure(monkeypatch)
    events = _record_host_waits(monkeypatch)
    connect_recovery_peers(handle)

    batches = _assert_each_batch_waited_before_the_next(events)
    assert all(num_ops == 1 for _, _, num_ops in batches)
