"""Exercise the actual chain hooks with synthetic allocator high-water marks."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest


@pytest.mark.parametrize("prebound", [True, False])
@pytest.mark.parametrize("pre,install,post", [
    ((300, 600), (200, 900), (100, 400)),
    ((100, 900), (300, 600), (200, 400)),
    ((100, 400), (200, 600), (300, 900)),
])
def test_chain_rebuild_peaks(tmp_path, monkeypatch, prebound, pre, install, post):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import chain_observer
    import entrypoint
    from evidence import validate_event
    from parse_logs import read_events

    peaks = iter([pre, install, post])
    cuda = NS(is_available=lambda: True, memory_reserved=lambda: 200, memory_allocated=lambda: 100,
              mem_get_info=lambda: (600, 1000), max_memory_allocated=lambda: peak[0],
              max_memory_reserved=lambda: peak[1])
    peak = next(peaks)

    def reset():
        nonlocal peak
        peak = next(peaks)

    cuda.reset_peak_memory_stats = reset
    torch = NS(cuda=cuda)
    monkeypatch.setitem(sys.modules, "torch", torch)
    cfg = NS(nonuniform_parallel_rank=NS(replica_id=1, stage_id=0, tp_rank=0), padded_vocab_size=152576,
             consumed_train_samples=5120)
    monkeypatch.setitem(sys.modules, "megatron.training", NS(get_args=lambda: cfg))
    chain = NS(number=1, idle=False, setup=lambda cfg: None, commit=lambda *args: None)
    monkeypatch.setattr(chain_observer, "ChainObserver", lambda *args: chain)
    monkeypatch.setattr(entrypoint, "observe_forward", lambda fn, samples: fn)
    spec = dict(mode="chain", method="soft", gbs=256, case_id="smoke", faults=[],
                contract=dict(recompute=None, padded_vocab_size=152576, rank_mapping=[None, [1, 0, 0]]))
    param = type("Parameter", (), {"numel": lambda self: 10, "requires_grad": True})()
    frozen = type("Parameter", (), {"numel": lambda self: 2, "requires_grad": False})()
    space = dict(torch=torch, model=[NS(parameters=lambda: [param, frozen])] * 2)
    exec("""
def train(): pass
def train_step(forward_step_func, iteration): return {}, False
def training_log(iteration): pass
def _maybe_setup_nonuniform_parallel_prototype_fault_injection(event): pass
def reconfigure_nonuniform_parallel_process_groups(): pass
def get_or_create_nonuniform_parallel_group(): pass
def launch_async_segments(handle): pass
def _run_nonuniform_parallel_prototype_elastic_recovery(): pass
def setup_model_and_optimizer(): return model
def land_recovered_model_optimizer(target_model, *, prebound): return target_model, None
""", space)
    setup, land = space["setup_model_and_optimizer"], space["land_recovered_model_optimizer"]
    rec = entrypoint.Recorder(tmp_path / "attempts/0/events", 1, 0)
    with rec.handle:
        entrypoint.install_hooks(space, spec, dict(physical_ranks=[0, 1], next_event=0, attempt=0), rec)
        space["_maybe_setup_nonuniform_parallel_prototype_fault_injection"](NS(iteration=20, kill_ranks=[0]))
        handle = NS(launched_source_classes={"donor"}, bounded_waves=True, wait=lambda: None,
                    drained_waves=1, max_staging_bytes=128, reused_self_bytes=0, retire_source=True,
                    local_source_tensors={}, phase_has_local_work=True)
        space["launch_async_segments"](handle)
        handle.wait()
        model = space["setup_model_and_optimizer"]()
        assert space["land_recovered_model_optimizer"](model, prebound=prebound) == (model, None)
        assert space["setup_model_and_optimizer"] is setup and space["land_recovered_model_optimizer"] is land
        for i in (20, 21):
            space["train_step"](None, i)
            space["training_log"](i + 1)

    rows, errors = read_events(tmp_path)
    assert not errors
    install_row, = [r for r in rows if r["event"] == "recovery_install"]
    assert (install_row["iteration"], install_row["num_params"]) == (21, 12)
    assert install_row["prebound"] is prebound
    with pytest.raises(ValueError, match="prebound"):
        validate_event(dict(install_row, prebound=1), 0, 1)
    with pytest.raises(ValueError, match="num_params"):
        validate_event(dict(install_row, num_params=0), 0, 1)
    assert [r["phase"] for r in rows if r["event"] == "recovery_hbm"][:6] == [
        "intra_begin", "intra_launched", "intra_drained", "install_begin", "optimizer_ready", "install_end"]
    first, second = [r for r in rows if r["event"] == "commit"]
    for i, key in enumerate(("peak_allocated_bytes", "peak_reserved_bytes")):
        assert [install_row[p + key] for p in ("pre_", "", "post_")] == [pre[i], install[i], post[i]]
        assert first[key] == max(pre[i], install[i], post[i])
        assert second[key] == post[i]
