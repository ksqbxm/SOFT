"""CPU validation of the RCCL probe's pass criteria and remapped registry."""
import json
from types import SimpleNamespace

import pytest

from multi.check_nodes import probe_recovery_groups as probe


def write_records(path, mode, size=8):
    victim = min(13, size - 2)
    survivors, retained, _, changed = probe.memberships(size, victim)
    def timing(rank, members):
        if rank not in members:
            return None
        span = dict(logical_rank=rank, host="test", pid=rank + 100, clock="perf_counter_ns",
                    operation="all_reduce_sum", logical_members=members, bytes=16384,
                    dtype="torch.float32", start_ns=10, end_ns=30_000_010)
        return dict(first_span=span, first_s=30_000_000 * 1e-9, warm_s=[0.01] * 5, warm_median_s=0.01)
    for rank in survivors:
        data = dict(mode=mode, logical_rank=rank, mapped_rank=survivors.index(rank), victim=victim,
                    host="test", pid=rank + 100, clock="perf_counter_ns", survivor_count=len(survivors),
                    replacement_world=timing(rank, survivors), retained_logical=retained,
                    retained_mapped=[survivors.index(r) for r in retained],
                    reused_original_handle=(mode in ("reuse", "both")) if rank in retained else None,
                    abort_start_monotonic_s=3 if mode in ("defer-abort", "both") else 1,
                    simulated_commit_monotonic_s=2, retained_membership=timing(rank, retained),
                    changed_membership=timing(rank, changed))
        (path / f"rank-{rank}.json").write_text(json.dumps(data))


@pytest.mark.parametrize("mode", probe.MODES)
def test_complete_run_and_incorrect_evidence(tmp_path, mode):
    write_records(tmp_path, mode)
    assert probe.check(tmp_path, mode, 8)["survivors"] == 7
    member = tmp_path / "rank-7.json"
    data = json.loads(member.read_text())
    for key, bad in (("retained_mapped", [0, 7]), ("mapped_rank", 7), ("retained_membership", None),
                     ("reused_original_handle", not data["reused_original_handle"]),
                     ("abort_start_monotonic_s", 4 - data["abort_start_monotonic_s"])):
        member.write_text(json.dumps(dict(data, **{key: bad})))
        with pytest.raises(ValueError):
            probe.check(tmp_path, mode, 8)
    member.unlink()
    with pytest.raises(ValueError, match="incomplete survivor evidence"):
        probe.check(tmp_path, mode, 8)


def test_reregister_preserves_handle_and_local_rank_but_remaps_world_ranks(monkeypatch):
    world = SimpleNamespace(pg_names={}, pg_map={}, pg_backend_config={}, pg_group_ranks={},
                            pg_to_tag={}, tags_to_pg={})
    names = iter(["7", "8"])
    seen = []
    c10d = SimpleNamespace(_world=world, _process_group_name=lambda ranks, hashed: next(names),
                           _register_process_group=lambda name, group: seen.append((name, group)))
    monkeypatch.setattr(probe.dist, "distributed_c10d", c10d)

    class Handle:
        def _set_group_name(self, name):
            self.name = name

    handle = Handle()
    probe.register_retained(handle, (("nccl", object()), "cuda:nccl"), (0, 14))
    assert seen == [("7", handle)]
    assert handle.name == world.pg_names[handle] == "7"
    assert world.pg_group_ranks[handle] == {0: 0, 14: 1}
    assert world.tags_to_pg[world.pg_to_tag[handle]] == [handle]
    probe.register_retained(None, None, (0, 14))
    assert list(names) == []
    assert seen == [("7", handle)]

def test_first_sample_span_captures_host_clock_and_excludes_event_writes(capsys, monkeypatch):
    ticks = iter([10, 40, 70, 80])
    monkeypatch.setattr(probe.time, "perf_counter_ns", lambda: next(ticks))

    def collective():
        start = json.loads(capsys.readouterr().out)
        assert start["boundary"] == "begin" and start["anchor_monotonic_ns"] == 10
        assert start["dtype"] == "torch.float32" and start["bytes"] == 16384

    _, span = probe.timed("target-new", 7, "all_reduce_sum", collective, dtype="torch.float32", bytes=16384)
    end = json.loads(capsys.readouterr().out)
    assert end["boundary"] == "end" and end["anchor_monotonic_ns"] == 80
    assert span["start_ns"] == 40 and span["end_ns"] == 70 and span["end_ns"] - span["start_ns"] == 30
    assert span["label"] == "target-new" and span["logical_rank"] == 7
    assert span["host"] and span["pid"] == probe.os.getpid() and span["clock"] == "perf_counter_ns"
