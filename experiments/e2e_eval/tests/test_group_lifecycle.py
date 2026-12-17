"""CPU regressions for registration, lazy initialization and fault evidence."""
import sys
from types import SimpleNamespace

import entrypoint
import pytest
from group_lifecycle import NativeLifetimes


def test_native_handles_are_not_registry_counts(tmp_path):
    path = tmp_path / "rank-120.log"
    native = NativeLifetimes(path)
    assert native.sample()["live_comm_count"] is None
    path.write_bytes(b"[PG ID 0] ProcessGroupNCCL initialization options: ...\n"
                     b"NCCL INFO ncclCommInitRankConfig_impl comm 0xabc rank 1 - Init START\n"
                     b"NCCL INFO comm 0xabc rank 1 - Init COM")
    first = native.sample()
    assert first["live_comm_count"] is None and first["pending_comm_count"] == first["live_pg_count"] == 1
    with path.open("ab") as f:
        f.write(b"PLETE\n")
    assert native.sample()["live_comm_count"] == native.sample()["comm_init_count"] == 1
    with path.open("ab") as f:
        f.write(b"NCCL INFO comm 0xabc rank 1 - Abort COMPLETE\n")
    after = native.sample()
    assert after["live_comm_count"] == 0 and after["live_pg_count"] == 1
    with path.open("ab") as f:
        f.write(b"[PG ID 0] ProcessGroupNCCL destructor entered.\n"
                b"NCCL INFO comm 0xabc rank 1 - Init COMPLETE\n"
                b"NCCL INFO comm 0xabc rank 1 - Destroy COMPLETE\n")
    last = native.sample()
    assert last["live_pg_count"] == last["live_comm_count"] == 0
    assert last["comm_close_count"] == last["comm_init_count"] == 2


@pytest.fixture
def worker(monkeypatch):
    rows = []
    cuda = SimpleNamespace(is_available=lambda: True, memory_reserved=lambda: 300,
                           memory_allocated=lambda: 200, mem_get_info=lambda: (100, 900))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    native = SimpleNamespace(sample=lambda: dict(live_comm_count=11, live_pg_count=20))
    rec = SimpleNamespace(rank=120, external_budget=499, native=native,
                          emit=lambda event, **kw: rows.append(dict(event=event, **kw)))
    return rec, rows, cuda


@pytest.mark.parametrize("phase", ["training_ready", "groups_ready"])
def test_warn_only_above_external_budget(worker, phase, capsys):
    rec, rows, _ = worker
    entrypoint.record_hbm(rec, phase, 87)
    assert rows[-1]["external_budget_exceeded"] and rows[-1]["outside_allocator_bytes"] == 500
    assert "WARNING external_budget_exceeded rank=120" in capsys.readouterr().err
    rec.external_budget = 500
    entrypoint.record_hbm(rec, phase, 87)
    assert not rows[-1]["external_budget_exceeded"] and not capsys.readouterr().err


def test_registration_progress_and_failed_warmup(worker):
    rec, rows, cuda = worker
    marks = entrypoint.GroupProgress(rec, 87)
    for i in range(19):
        marks("creating", (i, 120), "tp")
        marks("created", (i, 120), "tp")
    marks("registered", ())
    marks("warming", (0, 120))
    assert [row["created_groups"] for row in rows] == [0, 8, 16, 19, 19]
    assert all(row["iteration"] == 87 and row["live_comm_count"] == 11 for row in rows)
    assert rows[-1]["logical_members"] == (0, 120)
    error = RuntimeError("ncclUnhandledCudaError")
    entrypoint.capture_failure(rec, error, 87, marks)
    assert rows[-1]["phase"] == "recovery_error" and rows[-1]["free_bytes"] == 100

    def poisoned():
        raise RuntimeError("HIP failed")
    cuda.mem_get_info = poisoned
    entrypoint.capture_failure(rec, error, 87, marks)
    row = rows[-1]
    assert row["event"] == "recovery_hbm_error" and "HIP failed" in row["hbm_error"]
    assert row["failure"] == str(error) and row["live_pg_count"] == 20
    assert row["operation"] == "warming" and row["warmup_index"] == 1


def test_error_is_recorded_before_unwind_and_rethrown(worker, monkeypatch):
    rec, rows, _ = worker
    chain = SimpleNamespace(number=12, table=dict(recovery_external_bytes=499))
    monkeypatch.setitem(sys.modules, "chain_observer", SimpleNamespace(ChainObserver=lambda *a: chain))
    error = RuntimeError("ncclUnhandledCudaError: Failed to CUDA calloc 2818048 bytes")
    space = dict(error=error)
    exec("""
def train(): pass
def train_step(): pass
def training_log(): pass
def _maybe_setup_nonuniform_parallel_prototype_fault_injection(event): pass
def get_or_create_nonuniform_parallel_group(): pass
def launch_async_segments(): pass
def reconfigure_nonuniform_parallel_process_groups(progress):
    progress("registered", ())
    progress("warming", (0, 120))
    raise error
def _run_nonuniform_parallel_prototype_elastic_recovery():
    reconfigure_nonuniform_parallel_process_groups()
""", space)
    spec = dict(mode="chain", method="soft", faults=[], case_id="A-11-w128")
    entrypoint.install_hooks(space, spec, dict(physical_ranks=list(range(128)), next_event=0), rec)
    space["_maybe_setup_nonuniform_parallel_prototype_fault_injection"](SimpleNamespace(iteration=86, kill_ranks=[67]))
    with pytest.raises(RuntimeError) as caught:
        space["_run_nonuniform_parallel_prototype_elastic_recovery"]()
    assert caught.value is error
    phases = [r["phase"] for r in rows if r["event"] == "recovery_hbm"]
    assert phases == ["recovery_begin", "groups_begin", "groups_registered", "groups_warming", "recovery_error"]
    assert rows[-1]["iteration"] == 87 and rows[-1]["logical_members"] == (0, 120)
    assert rows[-1]["failure"] == str(error)
