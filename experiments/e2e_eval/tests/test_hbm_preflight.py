"""Exercise the all-rank admission barrier with CPU-only readings."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace

import hbm_preflight as gate
import launcher
import pytest
from entrypoint import Recorder
from evidence import validate_event
from torch.distributed import PrefixStore, TCPStore


@pytest.mark.parametrize("excess", [0, 1, None])
def test_all_workers_wait_for_one_decision(tmp_path, capsys, excess):
    directory = tmp_path / "attempts/0"
    directory.mkdir(parents=True)
    attempt = dict(nodes=["node-a", "node-b"], directory=str(directory))
    options = dict(world_size=None, timeout=timedelta(seconds=10), use_libuv=sys.platform != "win32")
    server = TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False, **options)
    stores = [PrefixStore("soft-hbm-preflight", TCPStore("127.0.0.1", server.port, is_master=False, **options))
              for _ in range(16)]
    (directory / "hbm-host-1.json").write_text('{"source":"kfd","processes":[{"pid":42,"vram_bytes":100}]}')
    gib = 2**30

    def run(rank):
        def measure(device):
            assert device == rank % 8
            if rank == 15 and excess is None:
                raise RuntimeError("device unavailable")
            return 51 * gib - (excess if rank == 15 else 0), 64 * gib

        cuda = SimpleNamespace(set_device=lambda _: None, memory_reserved=lambda _: 3 * gib,
                               mem_get_info=measure)
        rec = Recorder(directory / "events", rank, 0)
        with rec.handle:
            return gate.admit(rec, attempt, cuda, stores[rank])

    with ThreadPoolExecutor(max_workers=16) as pool:
        assert list(pool.map(run, range(16))) == [excess == 0] * 16
    if excess == 0:
        assert not gate.report_blocked(tmp_path)
        return
    assert launcher.finish(tmp_path, 0, [], 0)["status"] == "blocked"
    log = capsys.readouterr().out
    assert "BLOCKED node-b" in log and "node-a GPU 0" in log and log.count(" outside=") == 16
    rows = list(map(json.loads, (tmp_path / "measurements/events.jsonl").read_text().splitlines()))
    assert len(rows) == 16
    for i, row in enumerate(rows):
        validate_event(row, 0, i)
    assert rows[8]["host_gpu_processes"]["processes"][0]["pid"] == 42
    assert rows[0]["outside_allocator_bytes"] == 10 * gib and not rows[0]["blocked"]
    if excess is None:
        assert rows[15]["probe_error"] and "device unavailable" in log
    else:
        assert rows[15]["external_budget_exceeded"] and rows[15]["outside_allocator_bytes"] == 10 * gib + 1
