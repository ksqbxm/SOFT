"""CPU validation of the RCCL probe's pass criteria and remapped registry."""
import json
from threading import Barrier
from types import SimpleNamespace

import pytest

from multi.check_nodes import probe_group_construction as construction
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
        spans = [dict(namespace=ns, members=members, start_ns=3, end_ns=4)
                 for ns, members in (("old-retained", retained), ("old-obsolete", (0, victim, size - 1)))
                 if rank in members and not (ns == "old-retained" and mode in ("reuse", "both"))]
        data = dict(mode=mode, logical_rank=rank, mapped_rank=survivors.index(rank), victim=victim,
                    full_layout=False, parallel_abort=mode in probe.PARALLEL, abort_spans=spans,
                    abort_s=0.1, abort_with_peer_wait_s=0.2,
                    host="test", pid=rank + 100, clock="perf_counter_ns", survivor_count=len(survivors),
                    replacement_world=timing(rank, survivors), retained_logical=retained,
                    retained_mapped=[survivors.index(r) for r in retained],
                    reused_original_handle=(mode in ("reuse", "both")) if rank in retained else None,
                    abort_start_monotonic_s=3 if mode in probe.DEFERRED else 1,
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

def test_parallel_abort_all_handles_and_propagate_failure(monkeypatch):
    barrier = Barrier(3, timeout=5)
    monkeypatch.setattr(probe.torch.cuda, "set_device", lambda device: None)

    class Handle:
        def abort(self):
            barrier.wait()

    handles = [Handle() for _ in range(3)]
    metadata = {pg: (f"group-{i}", [i]) for i, pg in enumerate(handles)}
    spans = probe.abort_all(handles, metadata, None, parallel=True)
    assert len(spans) == len(handles)
    assert max(s["start_ns"] for s in spans) <= min(s["end_ns"] for s in spans)

    class Failed:
        def abort(self):
            raise RuntimeError("probe error")

    bad = Failed()
    with pytest.raises(RuntimeError, match="probe error"):
        probe.abort_all([bad], {bad: ("test", [1])}, None, parallel=True)


@pytest.mark.parametrize("size", [32, 64])
def test_full_abort_inventory_has_one_handle_per_group_and_rank(size):
    specs = probe.old_specs(size)
    assert len(specs) == len(set(specs))
    for rank in range(size):
        mine = [group for _, group in specs if rank in group]
        assert (rank,) in mine and len(mine) > 1


def test_topology_dump_and_reuse_require_matching_host_files(tmp_path, monkeypatch):
    monkeypatch.setenv("PROBE_TOPO_DIR", str(tmp_path))
    monkeypatch.setenv("NCCL_TOPO_FILE", "stale")
    for name in ("NCCL_TOPO_DUMP_FILE", "NCCL_TOPO_DUMP_FILE_RANK"):
        monkeypatch.setenv(name, "stale")
    xml = construction.configure_topology("topo-dump", 11, 3, "host2")
    assert construction.os.environ["NCCL_TOPO_DUMP_FILE_RANK"] == "8"
    assert "NCCL_TOPO_FILE" not in construction.os.environ
    xml.write_text("<system><pci><gpu/></pci></system>")
    with pytest.raises(FileExistsError):
        construction.configure_topology("topo-dump", 11, 3, "host2")
    with pytest.raises(FileNotFoundError):
        construction.configure_topology("topo-reuse", 0, 0, "host1")
    assert construction.configure_topology("topo-reuse", 11, 3, "host2") == xml
    assert construction.os.environ["NCCL_TOPO_FILE"] == str(xml)
    assert "NCCL_TOPO_DUMP_FILE" not in construction.os.environ
    xml.write_text("<system/>")
    with pytest.raises(ValueError, match="incomplete"):
        construction.configure_topology("topo-reuse", 11, 3, "host2")


def test_topology_reuse_checks_rccl_evidence(tmp_path, monkeypatch):
    monkeypatch.setenv("PROBE_TOPO_DIR", str(tmp_path))
    xml = tmp_path / "node.xml"
    xml.write_text("<system><gpu/></system>")
    monkeypatch.setattr(construction, "specs", lambda *a: [("local", (0,))])
    for rank in range(8):
        row = dict(mode="topo-reuse", rank=rank, host="node", topo_sha256=construction.topo_hash(xml),
                   object_s=0.1, warm_wall_s=0.3, groups=[dict(namespace="local", members=[0])] if rank == 0 else [])
        (tmp_path / f"rank-{rank}.json").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="did not confirm"):
        construction.check(tmp_path, "topo-reuse", 8, None, False)
    (tmp_path / "rank-0.rccl.log").write_text(
        f"NCCL_TOPO_FILE set by environment to {xml}\nInit timings - sample: rank 0 nranks 1 total 0.15 (topo 0.12)"
    )
    result = construction.check(tmp_path, "topo-reuse", 8, None, False)
    assert result["init_timings"][0] == [dict(width=1, init_s=0.15, topo_s=0.12)]
    assert result["max_local_setup_s"] == 0.4
