"""Track storage lifetime without retaining the first DDP gradient buffer."""
from types import SimpleNamespace

import torch
from megatron.core import nonuniform_parallel_recovery_landing as landing

from experiments.e2e_eval.recovery_diagnostics import RecoveryDiagnostics


def test_first_ddp_storage_lifetime(monkeypatch):
    events = []
    trace = RecoveryDiagnostics(SimpleNamespace(emit=lambda name, **row: events.append(row)))
    trace.rebuild_step = 4
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 64)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 80)
    monkeypatch.setattr(landing, "_clear_old_wrapper_references", lambda chunks: chunks.clear())
    monkeypatch.setattr(landing, "_rebuild_ddp_wrappers", lambda: None)

    def wrap():
        buffer = SimpleNamespace(grad_data=torch.empty(16, dtype=torch.float32))
        return [SimpleNamespace(buffers=[buffer, buffer], expert_parallel_buffers=[])]

    space = dict(wrap_model_chunks_with_ddp=wrap, get_megatron_optimizer=lambda: None,
                 land_recovered_model_optimizer=lambda: None)
    trace.install_build_memory(space)
    chunks = space["wrap_model_chunks_with_ddp"]()
    space["get_megatron_optimizer"]()
    view = chunks[0].buffers[0].grad_data[:2]
    landing._clear_old_wrapper_references(chunks)
    assert events[-1]["ddp1_live_bytes"] == 64
    del view
    landing._rebuild_ddp_wrappers()
    space["land_recovered_model_optimizer"]()
    trace.memory_mark("first_ordinary_step")
    assert [e["phase"] for e in events] == [
        "model", "ddp1", "optimizer", "ddp1_cleared", "ddp2", "landed", "first_ordinary_step"]
    assert [e["ddp1_live_bytes"] for e in events] == [None, 64, 64, 64, 0, 0, 0]
    assert all((e["allocated"], e["reserved"]) == (64, 80) for e in events)
