"""CPU contracts for the standalone DCU probe; these do not exercise RCCL."""

import hashlib
import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace as NS

import pytest
import torch

from multi.check_nodes import probe_recovery_wave122 as probe

# SHA256 of normalized original WAVE_START op arrays, independently extracted
# from run64_single_r13_e118075_try2.log's supplied excerpt, in rank 0..7 order.
# Rank 6 / wave 122 uses intact peer records plus the prior trace's op order.
CAPTURED = {
    121: (
        "fa45e0d19c55cdda25642e24673869e833723de82173248f47b488498b896119",
        "9c24166df5f4aff7d552f639f768fb90546cd0008aa183bc23dae7056c1d3bd7",
        "7e3d9b4f433b9f12e9249b67c8b183bfaf3be0458abfe24a5f15c840ac345f72",
        "2da241fe218c96954696d9f64d33b8de0d7111857a97e1145602e4708e13e392",
        "b1308cbb26e57286d9946fd257460a371ab9346df83f3f6ee3061398fe48d974",
        "870853adb60b0810aa0e9afe1d9552cfe6732905c68436b34d05916bf83cd8cd",
        "6fd115796de94174af7a32a4221ab1f5845a31b50678d315ecbed6ca2cb703de",
        "4a6533988d7fbbb446027cfceddb57c5b16e994a375a9f323fb704bf98182e3c",
    ),
    122: (
        "93b63d15beb2ef308aa2848c9c638cf3a8fbe1d2d41d9a9821a2e9ee98d75e70",
        "299c4616ee7c170260c451904c87a6dece68c329025d15b40f1b7766ea012967",
        "f9678f84c0c2b05617c951399d2b33e058c3a71e3aa1499dfae9181ddc6f2e25",
        "1d43ef96b638e9b3bc9edb894d538e5553d6a39e7b68e82d87303e1bf0d55ac0",
        "a91618415f28d52c80aa7bbefcbfe019047e17ed243c0ec47141ac31185921d7",
        "a6ebeeb8fd1e1d38fd9c06d70f510a2120e081277216255e64c8ec607ef68780",
        "5832b236f8cda5a20f41a1297b01b6c09c3efa6754b4460aadc12dc3af037780",
        "39c713ab73f593866440a4933dbb18dc5d93817cc69fd6b44f6cbd2e7c8ace32",
    ),
}


@pytest.mark.parametrize("wave", [121, 122])
@pytest.mark.parametrize("rank", range(8))
def test_manifest_matches_captured_log(wave, rank):
    local = [m for m in probe.build_waves("wave121-122")[wave] if rank in (m.source, m.target)]
    descriptions = [m.describe(rank, i) for i, m in enumerate(local)]
    assert hashlib.sha256(json.dumps(descriptions, sort_keys=True).encode()).hexdigest() == CAPTURED[wave][rank]


def test_wave122_counts_and_pair_order():
    messages = probe.build_waves("wave122")[122]
    assert len(messages) == len(set(messages)) == 40
    assert sum(m.nbytes for m in messages) == 251894784
    assert [sum(rank in (m.source, m.target) for m in messages) for rank in range(8)] == [9, 9, 9, 10, 35, 4, 3, 1]
    for source in range(8):
        for target in range(8):
            sent = [m.describe(source, 0) for m in messages if m.source == source and m.target == target]
            received = [m.describe(target, 0) for m in messages if m.target == target and m.source == source]
            assert len(sent) == len(received)
            for send, recv in zip(sent, received):
                assert send["op"] == "isend" and recv["op"] == "irecv"
                assert send["logical_peer"] == target and recv["logical_peer"] == source
                for key in ("dtype", "numel", "nbytes", "layer", "parameter", "state", "reduced_axis_offset"):
                    assert send[key] == recv[key]


def small_waves(case="wave121-122"):
    return {wave: [replace(m, numel=257) for m in messages]
            for wave, messages in probe.build_waves(case).items()}


def test_buffers_preserve_aliasing_and_detect_message_or_element_changes():
    waves = small_waves("wave122")
    buffers, _ = probe.prepare_buffers(waves, 4, torch.device("cpu"))
    norms = [m for m in waves[122] if m.parameter == "self_attention.q_layernorm.weight"]
    assert len({buffers[m].data_ptr() for m in norms[:4]}) == 1
    assert len({buffers[m].data_ptr() for m in norms}) == 4
    large = [m for m in buffers if m.parameter == "mlp.linear_fc1.weight"]
    assert len({buffers[m].data_ptr() for m in large}) == 2
    assert not torch.equal(buffers[large[0]], buffers[large[1]])
    assert not torch.equal(buffers[norms[0]], buffers[norms[0]].roll(1))
    receives, expected = probe.prepare_buffers(waves, 1, torch.device("cpu"))
    for message, reference in expected.items():
        assert torch.isnan(receives[message]).all()
        assert receives[message].data_ptr() != reference.data_ptr()
        assert torch.equal(reference.float().to(message.dtype), reference)
        assert torch.equal(reference, buffers[message])


class ThreadTransport:
    """Match actual CPU buffers in per-peer order; Work waits for the entire batch."""

    def __init__(self):
        self.condition = threading.Condition()
        self.sequences = {}
        self.pending = {}
        self.completed = set()

    def batch(self, ops):
        keys = []
        with self.condition:
            for op in ops:
                rank = op.group
                sending = op.op is probe.dist.isend
                counter = (rank, op.peer, sending)
                seq = self.sequences.get(counter, 0)
                self.sequences[counter] = seq + 1
                key = (rank, op.peer, seq) if sending else (op.peer, rank, seq)
                keys.append(key)
                endpoints = self.pending.setdefault(key, {})
                endpoints[sending] = op.tensor
                if len(endpoints) == 2:
                    assert endpoints[True].dtype == endpoints[False].dtype
                    endpoints[False].copy_(endpoints[True])
                    self.completed.add(key)
            self.condition.notify_all()

        def wait():
            with self.condition:
                assert self.condition.wait_for(lambda: all(k in self.completed for k in keys), 10)

        return [NS(wait=wait)]


def test_eight_ranks_replay_with_real_store_and_delayed_member(monkeypatch, tmp_path):
    transport = ThreadTransport()
    monkeypatch.setattr(probe.dist, "P2POp", lambda op, tensor, peer, group: NS(
        op=op, tensor=tensor, peer=peer, group=group))
    monkeypatch.setattr(probe.dist, "batch_isend_irecv", transport.batch)
    monkeypatch.setattr(probe.torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(probe.dist, "barrier", lambda *a, **k: pytest.fail("GPU barrier in replay"))
    delayed, release = threading.Event(), threading.Event()
    events = []

    class Log(probe.EventLog):
        def write(self, event, **fields):
            super().write(event, **fields)
            events.append(dict(self.context, event=event, **fields))

    class Store:
        def __init__(self, rank):
            self.rank = rank
            self.store = probe.dist.FileStore(str(tmp_path / "wave.store"), -1)

        def set(self, key, value):
            if key == "iteration/0/wave/122/done/7":
                delayed.set()
                assert release.wait(10)
            self.store.set(key, value)

        def wait(self, keys, timeout):
            self.store.wait(keys, timeout)

    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = [pool.submit(probe.replay, small_waves(), rank, torch.device("cpu"), rank,
                            Store(rank), 2, timedelta(seconds=10), Log(io.StringIO(), rank=rank))
                for rank in range(8)]
        try:
            assert delayed.wait(10)
            assert not any(e["event"] == "VERIFY_START" and e["wave"] == 122 for e in events)
            assert not any(e["event"] == "WAVE_START" and e["iteration"] == 1 for e in events)
        finally:
            release.set()
        for job in jobs:
            job.result(timeout=15)

    assert sum(e["event"] == "VERIFY_DONE" for e in events) == 32
    assert sum(e["event"] == "WAVE_ALIGNED" for e in events) == 32
    ready_keys = {e["key"] for e in events if e["event"] == "STORE_WAIT_START" and e["key"].endswith("/ready")}
    assert ready_keys == {f"iteration/{i}/wave/{w}/ready" for i in range(2) for w in (121, 122)}
    # Actual copies verified by replay, including BF16, both waves and both repetitions.
    assert len(transport.completed) == 9 + 2 * (24 + 40)


@pytest.mark.parametrize("failure,last_event", [
    ("batch", "BATCH_START"), ("work", "WORK_WAIT_START"),
    ("device", "DEVICE_WAIT_START"), ("store", "STORE_WAIT_START"),
    ("data", "VERIFY_START"),
])
def test_failure_stops_replay_without_next_iteration(monkeypatch, failure, last_event):
    waves = small_waves("wave122")
    buffers, expected = probe.prepare_buffers(waves, 1, torch.device("cpu"))
    monkeypatch.setattr(probe, "prepare_buffers", lambda *args: (buffers, expected))
    monkeypatch.setattr(probe.dist, "P2POp", lambda op, tensor, peer, group: NS(tensor=tensor))
    in_wave = False

    def batch(ops):
        nonlocal in_wave
        in_wave = ops[0].tensor.dtype != torch.uint8
        if in_wave and failure == "batch":
            raise RuntimeError("batch failed")

        def wait():
            if not in_wave:
                return
            if failure == "work":
                raise RuntimeError("work failed")
            for message, reference in expected.items():
                buffers[message].copy_(reference)
            if failure == "data":
                buffers[next(iter(expected))][0] += 1

        return [NS(wait=wait)]

    def synchronize(device):
        if in_wave and failure == "device":
            raise RuntimeError("device failed")

    class Store:
        def set(self, key, value):
            pass

        def wait(self, keys, timeout):
            if failure == "store" and "/done/" in keys[0]:
                raise RuntimeError("Wait timeout")

    monkeypatch.setattr(probe.dist, "batch_isend_irecv", batch)
    monkeypatch.setattr(probe.torch.cuda, "synchronize", synchronize)
    output = io.StringIO()
    log = probe.EventLog(output, rank=1)
    with pytest.raises(RuntimeError):
        probe.replay(waves, 1, torch.device("cpu"), None, Store(), 2, timedelta(seconds=60), log)
    assert log.last_event == last_event
    rows = [json.loads(line) for line in output.getvalue().splitlines()]
    assert [r["iteration"] for r in rows if r["event"] == "WAVE_START"] == [0]


def test_empty_batch_still_fences_device(monkeypatch):
    monkeypatch.setattr(probe.dist, "batch_isend_irecv", lambda ops: pytest.fail("empty batch"))
    calls = []
    monkeypatch.setattr(probe.torch.cuda, "synchronize", calls.append)
    device = torch.device("cpu")
    probe.submit_and_wait([], device, probe.EventLog(io.StringIO()))
    assert calls == [device]


def test_real_store_timeout_keeps_failed_stage(tmp_path):
    log = probe.EventLog(io.StringIO())
    store = probe.dist.FileStore(str(tmp_path / "missing.store"), -1)
    with pytest.raises(RuntimeError, match="[Tt]imeout"):
        probe.align(store, "missing-member", 0, timedelta(milliseconds=20), log)
    assert log.last_event == "STORE_WAIT_START"


def test_cli_defaults_and_long_timeout():
    args = probe.parse_args(["--log-dir", "fresh"])
    assert (args.case, args.repeat, args.timeout_seconds) == ("wave122", 1, 60)
    args = probe.parse_args(["--log-dir", "fresh", "--timeout-seconds", "600", "--repeat", "100"])
    assert (args.repeat, args.timeout_seconds) == (100, 600)


@pytest.mark.parametrize("flag", ["--repeat", "--timeout-seconds"])
@pytest.mark.parametrize("value", ["0", "-1", "bad"])
def test_invalid_limits_fail_before_device_access(flag, value):
    with pytest.raises(SystemExit) as error:
        probe.parse_args(["--log-dir", "fresh", flag, value])
    assert error.value.code == 2


@pytest.mark.parametrize("timeout_seconds", [60, 600])
@pytest.mark.parametrize("fail", [False, True])
def test_main_clones_store_propagates_timeout_and_preserves_failure_logs(
    monkeypatch, tmp_path, timeout_seconds, fail
):
    args = probe.parse_args(["--log-dir", str(tmp_path), "--timeout-seconds", str(timeout_seconds)])
    monkeypatch.setattr(probe, "parse_args", lambda: args)
    for key, value in (("RANK", "0"), ("LOCAL_RANK", "0"), ("WORLD_SIZE", "8")):
        monkeypatch.setenv(key, value)
    calls = []
    clone = object()
    original_store = NS(clone=lambda: (calls.append("clone"), clone)[1])
    monkeypatch.setattr(probe.dist.distributed_c10d, "_get_default_store", lambda: original_store)
    monkeypatch.setattr(probe.dist, "PrefixStore", lambda prefix, store: (
        calls.append(("prefix", prefix, store)), store)[1])
    monkeypatch.setattr(probe.dist, "init_process_group", lambda *a, **kw: calls.append(("init", kw)))
    group = object()
    monkeypatch.setattr(probe.dist, "new_group", lambda ranks, **kw: (
        calls.append(("group", ranks, kw)), group)[1])
    monkeypatch.setattr(probe.dist, "all_reduce", lambda *a, **kw: calls.append("warmup"))
    monkeypatch.setattr(probe.dist, "destroy_process_group", lambda *a: calls.append(("destroy", a)))
    monkeypatch.setattr(probe.torch, "ones", lambda *a, **kw: torch.tensor([1.0]))
    monkeypatch.setattr(probe.torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(probe.torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(probe.torch.cuda, "get_device_properties", lambda device: "test DCU")
    monkeypatch.setattr(probe.torch.cuda.nccl, "version", lambda: (2, 27, 7))
    monkeypatch.setattr(probe.torch.cuda, "Stream", lambda **kw: object())
    monkeypatch.setattr(probe.torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(probe.faulthandler, "enable", lambda: None)
    monkeypatch.setattr(probe.faulthandler, "dump_traceback_later", lambda *a, **kw: None)
    monkeypatch.setattr(probe.faulthandler, "cancel_dump_traceback_later", lambda: None)

    def replay(waves, rank, device, actual_group, store, repeat, timeout, log):
        assert actual_group is group and store is clone
        assert timeout == timedelta(seconds=timeout_seconds)
        assert "warmup" in calls
        log.write("WAVE_START")
        if fail:
            raise RuntimeError("diagnostic failure")

    monkeypatch.setattr(probe, "replay", replay)
    if fail:
        with pytest.raises(RuntimeError, match="diagnostic failure"):
            probe.main()
    else:
        probe.main()
    rows = [json.loads(line) for line in (tmp_path / "rank0.jsonl").read_text().splitlines()]
    assert rows[0]["timeout_seconds"] == timeout_seconds
    assert rows[-1]["event"] == ("RUN_ERROR" if fail else "RUN_PASS")
    if fail:
        assert rows[-1]["failed_after"] == "WAVE_START"
        assert "diagnostic failure" in rows[-1]["traceback"]
    assert sum(call[0] == "destroy" for call in calls if isinstance(call, tuple)) == (0 if fail else 2)
    assert calls.count("clone") == 1
    for call in calls:
        if isinstance(call, tuple) and call[0] in ("init", "group"):
            assert call[-1]["timeout"] == timedelta(seconds=timeout_seconds)
    before = (tmp_path / "rank0.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        probe.main()
    assert (tmp_path / "rank0.jsonl").read_bytes() == before
