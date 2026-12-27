"""CPU regression model: a completed caller stream need not drain RCCL's stream.

Run the real transfer planner, packing and landing code with delayed transport.
Only the device/transport boundary is simulated; this is not a DCU runtime test.
"""

from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest
import torch
from test_recovery_semantics import CORE, load_source


@pytest.fixture
def transfer():
    from experiments.e2e_eval.planner_cpu import nonuniform_parallel_migration as migration

    return load_source(
        CORE / "nonuniform_parallel_recovery_transfer.py",
        {**vars(migration), "nonuniform_parallel_distributed_rank": lambda rank: rank},
    )


@pytest.fixture
def device_runtime(monkeypatch, transfer):
    """Work.wait and caller events return while the transport still owns buffers."""
    pending = []
    events = []
    empty = torch.empty
    device = torch.device("cuda", 3)

    def allocate(*args, **kwargs):
        if kwargs.get("device") == device:
            kwargs["device"] = "cpu"
        return empty(*args, **kwargs)

    def synchronize(actual_device):
        assert actual_device == device
        events.append("device")
        while pending:
            pending.pop(0)()

    def batch(ops):
        events.append("batch")
        for op in ops:
            if op.op is transfer.dist.irecv:
                pending.append(lambda tensor=op.tensor: tensor.fill_(7))
            else:
                pending.append(lambda tensor=op.tensor: tensor.clone())
        return [NS(wait=lambda: events.append("wait"))]

    stream = NS(
        wait_stream=lambda other: None,
        synchronize=lambda: events.append("stream"),
    )
    monkeypatch.setattr(torch, "empty", allocate)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda **kwargs: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(
        torch.cuda, "Event",
        lambda: NS(record=lambda stream: None, synchronize=lambda: events.append("event")),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(transfer.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        transfer.dist, "P2POp",
        lambda op, tensor, peer, group: NS(op=op, tensor=tensor, peer=peer, group=group),
    )
    monkeypatch.setattr(transfer.dist, "batch_isend_irecv", batch)
    return NS(device=device, pending=pending, events=events)


def make_handle(transfer, device, *, rank=0, partition_dim=0, stride=1):
    def layout(ranks):
        return transfer.NonuniformParallelLayout.from_dict(
            {"version": 2, "replicas": [
                {"replica_id": i, "num_microbatches": 2, "stages": [
                    {"layers": [0, 1], "tp_size": len(rs), "ranks": rs}
                ]} for i, rs in enumerate(ranks)
            ]}
        )

    old, new = layout([[0, 1], [2, 3]]), layout([[0], [2, 3]])
    semantic = transfer.ParameterSemanticId("decoder", 0, "weight")
    spec = transfer.ParameterSpec(partition_dim, stride, (8, 8))
    schema = {semantic: spec}
    plan = transfer.build_migration_plan(old, new, schema, failed_ranks={1})
    context = transfer.RecoveryContext(old, new, plan, frozenset({1}), 1, 3, object())
    keys = tuple(transfer.RecoveryStateKey(semantic, kind, torch.float32)
                 for kind in transfer.RecoveryStateKind)
    old_entry = transfer.build_ownership_index(old, schema)[semantic, rank]
    sources = {key: torch.full(transfer.local_shard_shape(spec, old_entry), 7.0) for key in keys}
    return transfer.build_recovery_transfer_handle(
        context, schema, keys, sources, {}, rank=rank, device=device,
        allocate_local_targets=rank == 0,
    )


@pytest.mark.parametrize("partition_dim,stride", [(0, 1), (1, 1), (0, 2), (1, 2)])
@pytest.mark.parametrize("return_work", [True, False])
def test_transport_completes_before_payload_reads_and_host_return(
    monkeypatch, transfer, device_runtime, partition_dim, stride, return_work
):
    handle = make_handle(transfer, device_runtime.device, partition_dim=partition_dim, stride=stride)
    write = transfer._write_segment_payload

    def land(*args):
        assert not device_runtime.pending, "staged receive read before transport completed"
        return write(*args)

    monkeypatch.setattr(transfer, "_write_segment_payload", land)
    if not return_work:
        batch = transfer.dist.batch_isend_irecv

        def submit_without_work(ops):
            batch(ops)
            return []

        monkeypatch.setattr(transfer.dist, "batch_isend_irecv", submit_without_work)
    transfer.launch_async_segments(handle, {transfer.DONOR})
    assert device_runtime.pending
    handle.wait()
    assert not device_runtime.pending, "host returned before direct receive completed"
    assert handle._wait_complete
    assert not handle.requests and not handle.received_payloads
    transfer.launch_async_segments(handle, {transfer.SELF, transfer.INTRA_REPLICA})
    assert not handle._wait_complete
    handle.wait()
    for target in handle.local_targets.values():
        torch.testing.assert_close(target, torch.full_like(target, 7.0))


@pytest.mark.parametrize("axis,stride", [(0, 1), (0, 2), (1, 1), (1, 2)])
def test_full_shard_aliases_preserve_wire_order_and_partial_slices(transfer, axis, stride):
    source = torch.arange(32).reshape(4, 8)
    target = torch.empty_like(source)
    length = source.shape[axis] // stride
    entry = NS(reduced_range=lambda: (length, length * 2))
    segment = transfer.ShardSegment(None, 3, 0, transfer.DONOR, source.shape, axis, stride, length, length)
    payload = transfer._extract_segment_payload(segment, entry, source)
    receive = transfer._direct_target_view(segment, entry, target)
    assert payload is source and receive is target
    receive.copy_(payload)
    torch.testing.assert_close(target, source)
    part = transfer.ShardSegment(None, 3, 0, transfer.DONOR, source.shape, axis, stride,
                                 length + length // 2, length // 2)
    packed = transfer._extract_segment_payload(part, entry, source)
    expected = torch.cat([t.chunk(2, axis)[1] for t in source.chunk(stride, axis)], axis)
    torch.testing.assert_close(packed, expected)
    if axis != 0 or stride != 1:
        assert transfer._direct_target_view(part, entry, target) is None
    # Equal shape does not authorize aliasing a non-contiguous buffer.
    transposed = torch.empty(8, 4).t()
    assert transfer._direct_target_view(segment, entry, transposed) is None
    assert transfer._extract_segment_payload(segment, entry, transposed).is_contiguous()


@pytest.mark.parametrize("axis,stride", [(0, 1), (0, 2), (1, 1), (1, 2)])
def test_bounded_fragment_order_and_host_fence(monkeypatch, transfer, device_runtime, axis, stride):
    # 32 bytes is one row of the logical tensor. Every wire segment exceeds a wave.
    monkeypatch.setattr(transfer, "_recovery_wave_settings", lambda: (32, False))
    sender = make_handle(transfer, device_runtime.device, rank=3, partition_dim=axis, stride=stride)
    receiver = make_handle(transfer, device_runtime.device, partition_dim=axis, stride=stride)
    receiver.local_targets.clear()
    receiver.retire_source = True
    receiver.bounded_waves = sender.bounded_waves = True
    for handle in (sender, receiver):
        for tensor in handle.local_source_tensors.values():
            tensor.copy_(torch.arange(tensor.numel()).view_as(tensor) + handle.rank * 100)
    a = next(iter(receiver.local_source_tensors.values()))
    b = next(iter(sender.local_source_tensors.values()))
    expected = torch.cat([t for pair in zip(a.chunk(stride, axis), b.chunk(stride, axis))
                          for t in pair], dim=axis)
    wire = []

    def batch(ops):
        assert not device_runtime.pending
        assert sum(op.tensor.numel() * op.tensor.element_size() for op in ops) <= 32
        for op in ops:
            if op.op == transfer.dist.isend:
                device_runtime.pending.append(lambda t=op.tensor: wire.append(t.clone()))
            else:
                device_runtime.pending.append(lambda t=op.tensor: t.copy_(wire.pop(0)))
        return []

    monkeypatch.setattr(transfer.dist, "batch_isend_irecv", batch)
    for handle in (sender, receiver):
        transfer.launch_async_segments(handle, {transfer.DONOR})
        handle.wait()
    assert sender.local_source_tensors and receiver.local_source_tensors
    assert receiver.drained_waves > 1 and receiver.max_staging_bytes <= 32
    if axis == 1:
        assert receiver.max_staging_bytes > 0
    transfer.launch_async_segments(receiver, {transfer.SELF, transfer.INTRA_REPLICA})
    receiver.wait()
    assert not receiver.local_source_tensors and not device_runtime.pending and not wire
    assert len(receiver.local_targets) == 4
    for target in receiver.local_targets.values():
        torch.testing.assert_close(target, expected)


def test_intra_shift_never_coalesces_incident_edges(monkeypatch, transfer):
    # A rank can receive its new stage from one peer and send its old one
    # to another. Disjoint edges still run in the same wave.
    key = NS(semantic_id="s", dtype=torch.float32)
    edges = [(60, 56), (61, 57), (56, 52), (57, 53), (56, 52)]
    segments = [transfer.ShardSegment("s", src, dst, transfer.INTRA_REPLICA,
                                     (1, 8), 0, 1, 0, 1) for src, dst in edges]
    observed = {}

    def drain(handle, pieces, release):
        assert len(pieces) <= 1
        observed[handle.rank].append([(s.source_rank, s.target_rank) for _, s, *_ in pieces])

    monkeypatch.setattr(transfer, "_drain_local_wave", drain)
    for rank in {r for pair in edges for r in pair}:
        observed[rank] = []
        handle = NS(rank=rank, state_keys=[key], retire_source=False,
                    _segment_index={("s", transfer.INTRA_REPLICA): segments})
        transfer._bounded_phase(handle, {transfer.INTRA_REPLICA, transfer.SELF}, 1024)
        assert len(observed[rank]) == 3
    for wave, group in enumerate((edges[:2], edges[2:4], edges[4:])):
        for rank in observed:
            assert observed[rank][wave] == [edge for edge in group if rank in edge]


def test_bounded_failed_wave_keeps_unsent_source(monkeypatch, transfer, device_runtime):
    handle = make_handle(transfer, device_runtime.device, rank=3)
    handle.retire_source = handle.bounded_waves = True

    def fail(device):
        raise RuntimeError("wave failed")

    monkeypatch.setattr(torch.cuda, "synchronize", fail)
    with pytest.raises(RuntimeError, match="wave failed"):
        transfer.launch_async_segments(handle, {transfer.DONOR})
    assert handle.local_source_tensors and not handle._wait_complete
    with pytest.raises(RuntimeError, match="wave failed"):
        handle.wait()


def test_donor_keeps_send_buffers_until_device_completion(monkeypatch, transfer, device_runtime):
    handle = make_handle(transfer, device_runtime.device, rank=3)
    transfer.launch_async_segments(handle, {transfer.DONOR})
    assert handle.send_buffers and device_runtime.pending
    synchronize = torch.cuda.synchronize

    def drain(device):
        assert handle.send_buffers and handle.requests
        synchronize(device)

    monkeypatch.setattr(torch.cuda, "synchronize", drain)
    handle.wait()
    assert not device_runtime.pending
    assert not handle.send_buffers and not handle.requests


@pytest.mark.parametrize("stage", ["wait", "device", "copy", "stream"])
def test_failed_completion_retains_buffers_and_never_marks_ready(
    monkeypatch, transfer, device_runtime, stage
):
    handle = make_handle(transfer, device_runtime.device, partition_dim=1)
    transfer.launch_async_segments(handle, {transfer.DONOR})
    error = RuntimeError(f"failure at {stage}")
    attempts = []

    def fail(*args):
        attempts.append(stage)
        raise error

    if stage == "wait":
        handle.requests[0].wait = fail
    elif stage == "device":
        monkeypatch.setattr(torch.cuda, "synchronize", fail)
    elif stage == "copy":
        monkeypatch.setattr(transfer, "_write_segment_payload", fail)
    else:
        handle.recovery_stream.synchronize = fail
    for _ in range(2):
        with pytest.raises(RuntimeError) as raised:
            handle.wait()
        assert raised.value is error
    assert attempts == [stage]
    assert not handle._wait_complete
    assert handle.requests and handle.received_payloads


@pytest.mark.parametrize("phase", ["connect", "waves"])
def test_each_batch_drained_before_next_submission(monkeypatch, transfer, device_runtime, phase):
    handle = make_handle(transfer, device_runtime.device)
    batch = transfer.dist.batch_isend_irecv

    def submit(ops):
        assert not device_runtime.pending, "submitted a batch before previous host completion"
        return batch(ops)

    monkeypatch.setattr(transfer.dist, "batch_isend_irecv", submit)
    if phase == "connect":
        handle.context = NS(
            plan=NS(segments=(NS(source_rank=1, target_rank=0), NS(source_rank=0, target_rank=2))),
            recovery_group=object(),
        )
        transfer.connect_recovery_peers(handle)
    else:
        monkeypatch.setenv("NU_RECOVERY_SYNC_WAVES", "1")
        monkeypatch.setattr(transfer, "RECOVERY_WAVE_MAX_OPS", 1)
        transfer.launch_async_segments(
            handle, {transfer.DONOR},
            wave_sync_store=NS(set=lambda *a: None, wait=lambda *a: None),
            wave_sync_ranks=(handle.rank,),
        )
    assert not device_runtime.pending
    events = device_runtime.events
    assert events.count("batch") >= 2
    assert events == [item for _ in range(events.count("batch")) for item in ("batch", "wait", "device")]


def test_cpu_wait_does_not_use_cuda(monkeypatch, transfer):
    handle = make_handle(transfer, torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: pytest.fail("CPU used CUDA"))
    transfer.launch_async_segments(handle, {transfer.SELF})
    handle.wait()
    handle.wait()
    assert handle._wait_complete


def test_self_copy_completes_without_transport_requests(monkeypatch, transfer, device_runtime):
    handle = make_handle(transfer, device_runtime.device)
    copy_segment = transfer._copy_segment_slice

    def enqueue_copy(*args):
        device_runtime.pending.append(lambda: copy_segment(*args))

    monkeypatch.setattr(transfer, "_copy_segment_slice", enqueue_copy)
    transfer.launch_async_segments(handle, {transfer.SELF})
    assert device_runtime.pending and not handle.requests
    handle.wait()
    assert not device_runtime.pending and handle._wait_complete
