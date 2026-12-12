"""CPU diagnostics for unchanged P2P batches and phase-local wave alignment."""

import dataclasses
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace as NS

import pytest
import torch
from test_recovery_semantics import CORE, ROOT, load_source
from test_recovery_transfer_completion import device_runtime, make_handle, transfer


class RecordingStore:
    """Single-rank protocol recorder; concurrent alignment uses real FileStore below."""

    def __init__(self):
        self.keys = []
        self.waits = []

    def set(self, key, value):
        assert value == "1"
        self.keys.append(key)

    def wait(self, keys, timeout):
        assert timeout == timedelta(seconds=600)
        self.waits.append(keys)


@pytest.fixture
def transport(monkeypatch, transfer):
    monkeypatch.setattr(transfer.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        transfer.dist, "P2POp",
        lambda op, tensor, peer, group: NS(op=op, tensor=tensor, peer=peer, group=group),
    )
    batches = []

    def batch(ops):
        assert ops, "empty waves must not call batch_isend_irecv"
        batches.append(tuple(
            (op.op.__name__, op.peer, str(op.tensor.dtype), op.tensor.numel(),
             op.tensor.numel() * op.tensor.element_size()) for op in ops
        ))
        return [NS(wait=lambda: None)]

    monkeypatch.setattr(transfer.dist, "batch_isend_irecv", batch)
    monkeypatch.setattr(transfer, "RECOVERY_WAVE_MAX_OPS", 1)
    monkeypatch.setattr(transfer.dist, "barrier", lambda *a, **k: pytest.fail("GPU barrier used"))
    return batches


def test_empty_rank_delays_every_peer_with_real_store(monkeypatch, tmp_path, transfer, transport):
    monkeypatch.setenv("NU_RECOVERY_SYNC_WAVES", "1")
    ranks = (0, 2, 3)
    handles = {rank: make_handle(transfer, torch.device("cpu"), rank=rank) for rank in ranks}
    records = []
    monkeypatch.setattr(transfer, "_log_recovery_wave", lambda event, ctx, **kw: records.append(
        dict(event=event, **ctx, **kw)
    ))
    release = threading.Event()
    blocked = {rank: threading.Event() for rank in ranks}

    class DelayedStore:
        def __init__(self, rank):
            self.rank = rank
            self.store = transfer.dist.FileStore(str(tmp_path / "waves.store"), -1)

        def set(self, key, value):
            if self.rank == 2 and "/0/done/" in key:
                blocked[2].set()
                assert release.wait(5)
            self.store.set(key, value)

        def wait(self, keys, timeout):
            assert timeout == timedelta(seconds=600)
            if "/0/done/" in keys[0]:
                blocked[self.rank].set()
            self.store.wait(keys, timedelta(seconds=5))

    with ThreadPoolExecutor(max_workers=len(ranks)) as pool:
        jobs = [pool.submit(
            transfer.launch_async_segments, handles[rank], {transfer.DONOR},
            wave_sync_store=DelayedStore(rank), wave_sync_ranks=ranks,
        ) for rank in ranks]
        try:
            assert all(event.wait(5) for event in blocked.values())
            assert not any(r["event"] == "WAVE_START" and r["wave"] > 0 for r in records)
        finally:
            release.set()
        for job in jobs:
            job.result(timeout=10)

    starts = [r for r in records if r["event"] == "WAVE_START"]
    empty_rank = [r for r in starts if r["logical_rank"] == 2]
    assert [r["wave"] for r in empty_rank] == [0, 1, 2, 3]
    assert all(r["ops"] == [] for r in empty_rank)
    done = set()
    for record in records:
        if record["event"] == "WAVE_DONE":
            done.add((record["wave"], record["logical_rank"]))
        if record["event"] == "WAVE_START" and record["wave"] > 0:
            assert all((record["wave"] - 1, rank) in done for rank in ranks)
    assert len([r for r in records if r["event"] == "WAVE_ALIGNED"]) == 12


@pytest.mark.parametrize("scenario", ["_scenario_64_kill_13", "_scenario_16_kill_5"])
def test_sync_preserves_all_nonempty_batches_and_covers_empty_waves(
    monkeypatch, transfer, transport, scenario
):
    scenarios = load_source(
        ROOT / "tests/unit_tests/nonuniform/test_recovery_transfer_waves.py", vars(transfer),
        names={"_layout", "_grid", "_schema", scenario},
    )
    old, new, failed, layers = getattr(scenarios, scenario)()
    schema = scenarios._schema(layers)
    plan = transfer.build_migration_plan(old, new, schema, failed_ranks={failed})
    ranks = tuple(sorted(new.active_ranks))
    monkeypatch.setattr(transfer, "nonuniform_parallel_distributed_rank", ranks.index)
    monkeypatch.setattr(transfer, "RECOVERY_WAVE_MAX_OPS", 64)
    monkeypatch.setenv("NU_RECOVERY_WAVE_MB", "1")
    layout = load_source(CORE / "nonuniform_parallel_layout.py")
    rebuild = layout.rebuild_target_replica_ids(old, new)
    local_ranks = tuple(sorted(r for replica in new.replicas if replica.replica_id in rebuild for r in replica.ranks))
    if scenario == "_scenario_64_kill_13":
        assert local_ranks == (*range(13), 14, 15)
    index = transfer.build_ownership_index(old, schema)
    keys = tuple(sorted(transfer.RecoveryStateKey(semantic, kind, dtype)
        for semantic in schema for kind, dtype in (
            (transfer.RecoveryStateKind.MODEL, torch.bfloat16),
            (transfer.RecoveryStateKind.MASTER, torch.float32),
            (transfer.RecoveryStateKind.EXP_AVG, torch.float32),
            (transfer.RecoveryStateKind.EXP_AVG_SQ, torch.float32),
        )))
    records = []
    monkeypatch.setattr(transfer, "_log_recovery_wave", lambda event, ctx, **kw: records.append(
        dict(event=event, **ctx, **kw)
    ))
    empty_positions = set()
    for rank in ranks:
        sources = {key: torch.empty(
            transfer.local_shard_shape(schema[key.semantic_id], index[key.semantic_id, rank]),
            dtype=key.dtype, device="meta",
        ) for key in keys if (key.semantic_id, rank) in index}
        signatures = []
        for sync in (False, True):
            monkeypatch.setenv("NU_RECOVERY_SYNC_WAVES", str(int(sync)))
            handle = transfer.build_recovery_transfer_handle(
                transfer.RecoveryContext(old, new, plan, frozenset({failed}), 1, 3, object()),
                schema, keys, sources, {}, rank=rank, device=torch.device("meta"),
                allocate_local_targets=rank in local_ranks,
            )
            phases = [({transfer.DONOR}, ranks)]
            if rank in local_ranks:
                phases.append(({transfer.SELF, transfer.INTRA_REPLICA}, local_ranks))
            signature = []
            for classes, participants in phases:
                transport.clear()
                records.clear()
                store = RecordingStore()
                transfer.launch_async_segments(handle, classes, wave_sync_store=store, wave_sync_ranks=participants)
                signature.append(list(transport))
                if not sync:
                    assert not store.keys and not store.waits and not records
                    continue
                header = records[0]
                assert header["participants"] == participants
                starts = [r for r in records if r["event"] == "WAVE_START"]
                assert [r["wave"] for r in starts] == list(range(header["wave_count"]))
                logged_batches = [tuple(
                    (op["op"], op["distributed_peer"], op["dtype"], op["numel"], op["nbytes"])
                    for op in start["ops"]
                ) for start in starts if start["ops"]]
                assert logged_batches == transport
                assert len(store.waits) == header["wave_count"]
                for start in starts:
                    assert [op["index"] for op in start["ops"]] == list(range(len(start["ops"])))
                    if not start["ops"]:
                        empty_positions.add("first" if start["wave"] == 0 else
                                            "last" if start["wave"] == len(starts) - 1 else "middle")
                    for op in start["ops"]:
                        assert op["distributed_peer"] == ranks.index(op["logical_peer"])
                        assert op["state_key"] and op["chunk_offset"] >= 0
                assert all([int(key.rsplit("/", 1)[1]) for key in wait] == list(participants) for wait in store.waits)
            signatures.append(signature)
        assert signatures[0] == signatures[1], rank
    assert empty_positions == {"first", "middle", "last"}


def test_self_only_wave_logs_json_and_completes_before_alignment(monkeypatch, capsys, transfer, transport):
    monkeypatch.setenv("NU_RECOVERY_SYNC_WAVES", "1")
    handle = make_handle(transfer, torch.device("cpu"))
    store = RecordingStore()
    waited = []
    monkeypatch.setattr(transfer, "_wait_recovery_requests", lambda reqs, dev: waited.append(list(reqs)))
    transfer.launch_async_segments(handle, {transfer.SELF}, wave_sync_store=store, wave_sync_ranks=(0,))
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["event"] for r in records] == [
        "WAVE_PHASE_START", "WAVE_START", "WAVE_SUBMITTED", "WAVE_DONE", "WAVE_ALIGNED",
    ]
    assert records[1]["ops"] == [] and records[2]["work_count"] == 0
    assert waited == [[]] and not transport
    assert len(store.keys) == len(store.waits) == 1


@pytest.mark.parametrize("failure", ["submit", "complete", "set", "wait"])
def test_failure_stops_waves_and_prevents_landing(monkeypatch, capsys, transfer, transport, failure):
    monkeypatch.setenv("NU_RECOVERY_SYNC_WAVES", "1")
    handle = make_handle(transfer, torch.device("cpu"), partition_dim=1)
    handle._wait_complete = True  # Simulate a preceding successful donor wait.
    error = RuntimeError(f"failed {failure}")
    store = RecordingStore()

    def fail(*args):
        raise error

    if failure == "submit":
        monkeypatch.setattr(transfer.dist, "batch_isend_irecv", fail)
    elif failure == "complete":
        monkeypatch.setattr(transfer, "_wait_recovery_requests", fail)
    else:
        monkeypatch.setattr(store, failure, fail)
    with pytest.raises(RuntimeError) as raised:
        transfer.launch_async_segments(handle, {transfer.DONOR}, wave_sync_store=store, wave_sync_ranks=(0,))
    assert raised.value is error
    assert not handle._wait_complete
    # Sync waves own their staging buffers locally. Check the executor's
    # actual landing gate for direct receives and staged receives alike.
    landing = load_source(CORE / "nonuniform_parallel_recovery_landing.py", vars(transfer),
                          names={"land_recovered_model_optimizer"})
    with pytest.raises(RuntimeError, match="complete successfully before landing"):
        landing.land_recovered_model_optimizer(handle, [], None)
    with pytest.raises(RuntimeError) as waited:
        handle.wait()
    assert waited.value is error
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["wave"] for r in records if r["event"] == "WAVE_START"] == [0]
    assert records[-1]["event"] == "WAVE_ERROR"
    assert records[-1]["stage"] == ("align" if failure in ("set", "wait") else failure)
    assert not any(r["event"] == "WAVE_ALIGNED" for r in records)


def test_epoch_step_and_phase_keys_are_disjoint(monkeypatch, capsys, transfer, transport):
    monkeypatch.setenv("NU_RECOVERY_SYNC_WAVES", "1")
    sets = []
    for epoch, step, classes in ((1, 3, {transfer.DONOR}), (2, 3, {transfer.DONOR}),
                                 (1, 4, {transfer.DONOR}), (1, 3, {transfer.SELF, transfer.INTRA_REPLICA})):
        handle = make_handle(transfer, torch.device("cpu"))
        handle.context = dataclasses.replace(handle.context, epoch=epoch, step=step)
        store = RecordingStore()
        transfer.launch_async_segments(handle, classes, wave_sync_store=store, wave_sync_ranks=(0,))
        sets.append(set(store.keys))
    assert all(sets)
    assert len(set.union(*sets)) == sum(map(len, sets))


def test_sync_with_no_work_still_fences_device_before_store(
    monkeypatch, capsys, transfer, device_runtime
):
    monkeypatch.setenv("NU_RECOVERY_SYNC_WAVES", "1")
    monkeypatch.setattr(transfer, "RECOVERY_WAVE_MAX_OPS", 1)
    monkeypatch.setattr(transfer, "RECOVERY_CHUNK_NUMEL", 7)
    handle = make_handle(transfer, device_runtime.device)
    batch = transfer.dist.batch_isend_irecv

    def submit(ops):
        batch(ops)
        return []

    store = RecordingStore()
    write = store.set

    def acknowledge(key, value):
        assert not device_runtime.pending
        assert device_runtime.events[-1] == "device"
        write(key, value)

    monkeypatch.setattr(transfer.dist, "batch_isend_irecv", submit)
    monkeypatch.setattr(store, "set", acknowledge)
    transfer.launch_async_segments(handle, {transfer.DONOR}, wave_sync_store=store, wave_sync_ranks=(0,))
    assert len(store.keys) == 4 and not device_runtime.pending
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert all(r["work_count"] == 0 for r in records if r["event"] == "WAVE_SUBMITTED")
    for record in records:
        if record["event"] == "WAVE_START":
            assert [op["chunk_offset"] for op in record["ops"]] == [0, 7, 14, 21, 28]
            assert [op["numel"] for op in record["ops"]] == [7, 7, 7, 7, 4]


def test_real_store_timeout_never_submits_next_wave(monkeypatch, tmp_path, capsys, transfer, transport):
    monkeypatch.setenv("NU_RECOVERY_SYNC_WAVES", "1")
    handle = make_handle(transfer, torch.device("cpu"), rank=2)
    store = transfer.dist.FileStore(str(tmp_path / "missing-peer.store"), -1)

    def short_wait(keys, timeout):
        assert timeout == timedelta(seconds=600)
        store.wait(keys, timedelta(milliseconds=50))

    with pytest.raises(RuntimeError, match="Wait timeout"):
        transfer.launch_async_segments(
            handle, {transfer.DONOR}, wave_sync_store=NS(set=store.set, wait=short_wait),
            wave_sync_ranks=(0, 2, 3),
        )
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert records[-1]["event"] == "WAVE_ERROR" and records[-1]["stage"] == "align"
    assert all(r["wave"] in (None, 0) for r in records)
    assert not transport


@pytest.mark.parametrize("kwargs", [{}, {"wave_sync_store": RecordingStore()},
                                   {"wave_sync_store": RecordingStore(), "wave_sync_ranks": (2, 3)}])
def test_sync_requires_explicit_local_membership(monkeypatch, transfer, transport, kwargs):
    monkeypatch.setenv("NU_RECOVERY_SYNC_WAVES", "1")
    handle = make_handle(transfer, torch.device("cpu"))
    with pytest.raises(ValueError, match="wave_sync"):
        transfer.launch_async_segments(handle, {transfer.DONOR}, **kwargs)
    assert not transport
