"""CPU checks for the node 0 worker-exit probe."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Event
from types import SimpleNamespace

import pytest

from scripts import check_node0_agent as probe


def _identity(rank):
    return dict(pid=100 + rank, parent_pid=10, node=f"n{rank // 8}", pid_namespace=12)


def test_agent_roundtrip_after_worker_exit(tmp_path, monkeypatch):
    from torch.distributed import PrefixStore, TCPStore

    # The test owns the loopback listener. The probe only receives clients.
    options = dict(world_size=None, timeout=timedelta(seconds=10), use_libuv=sys.platform != "win32")
    server = TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False, **options)
    stores = [PrefixStore(probe.TEST, TCPStore("127.0.0.1", server.port, is_master=False, **options))
              for _ in range(16)]
    output = tmp_path / "agent.json"
    exited = Event()
    checks = []

    def check_pid(pid, signal):
        assert (pid, signal) == (107, 0)
        checks.append(exited.is_set())
        if checks[-1]:
            raise ProcessLookupError()

    def worker_exit(code):
        assert code == 0 and not output.exists()
        assert not stores[7].check(["challenge"])
        exited.set()
        raise SystemExit(code)

    # Do not call the system's kill or exit functions in the test process.
    monkeypatch.setattr(probe, "os", SimpleNamespace(name="posix", kill=check_pid, _exit=worker_exit))
    with ThreadPoolExecutor(max_workers=16) as pool:
        workers = [pool.submit(probe._worker, i, stores[i], output, _identity(i)) for i in range(16)]
        with pytest.raises(SystemExit) as exc:
            workers[7].result()
        assert exc.value.code == 0
        for rank in probe.SURVIVORS:
            workers[rank].result()
    assert checks[0] is False and checks[-1] is True
    receipt = json.loads(output.read_text())
    assert receipt["survivors"] == [r for r in range(16) if r != 7]
    assert receipt["store_roundtrip"] and receipt["pid_gone"]
    assert receipt["status"] == "ok" and receipt["test"] == probe.TEST
    assert "cleanup_verified" not in receipt


def test_reject_different_pid_namespace(monkeypatch):
    peer = dict(_identity(7), pid_namespace=999)
    store = SimpleNamespace(get=lambda key: json.dumps(peer))
    monkeypatch.setattr(probe, "os", SimpleNamespace(name="posix"))
    with pytest.raises(ValueError, match="PID namespace"):
        probe._retire_worker(store, _identity(0))


def test_timeout_until_reaped(monkeypatch):
    calls = []
    store = SimpleNamespace(get=lambda key: json.dumps(_identity(7)), set=lambda *args: calls.append(args))
    monkeypatch.setattr(probe, "os", SimpleNamespace(name="posix", kill=lambda *args: calls.append(args)))
    with pytest.raises(TimeoutError, match="not reaped"):
        probe._retire_worker(store, _identity(0), timeout=0)
    assert calls == [(107, 0), ("retire", "107")]


def test_reject_non_posix_pid_check(monkeypatch):
    monkeypatch.setattr(probe, "os", SimpleNamespace(name="nt"))
    with pytest.raises(RuntimeError, match="POSIX"):
        probe._retire_worker(None, _identity(0))
