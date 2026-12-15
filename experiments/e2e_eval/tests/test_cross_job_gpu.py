"""CPU checks of the two-job GPU smoke gate and its launch plan."""
import tarfile
from types import SimpleNamespace as NS

import pytest

from experiments.e2e_eval.config import ENV, IMAGE, read_json, write_json
from scripts import chain_run
from scripts import cross_job_gpu as gpu


@pytest.fixture
def suite(tmp_path):
    nodes = ["a", "z"]
    pool = dict(nodes=nodes, by_node={"a": "22", "z": "11"}, jobids=["11", "22"],
                remaining_s={"11": 4000, "22": 4500})
    job = chain_run.batch.Collection(NS(
        only=("t0-14b",), output=tmp_path / "out", dry_run=True, jobid="22",
        preview_nodes=nodes, preview_pool=pool))
    job.dry = False
    return job


@pytest.mark.parametrize("bad", [None, "world", "subgroup", "duration", "host", "job", "missing", "training"])
def test_cross_job_smoke(suite, monkeypatch, capsys, bad):
    import chain_report
    import launcher

    root = suite.root / "smoke"
    folder = root / "gpu"
    spec = root / "config/spec.json"
    write_json(spec, dict(world_size=16))
    monkeypatch.setattr(chain_run, "manifest", lambda *args: spec)
    trained = []

    def launch(pool, commands, cids, stream, timeout, record, endpoint):
        assert list(cids) == ["a", "z"] and len(commands) == 2
        assert endpoint == folder / "nccl.log.rdzv.json"
        allocation = []
        for host, job in (("a", "22"), ("z", "11")):
            cmd = commands[job]
            assert f"--jobid={job}" in cmd and f"--nodelist={host}" in cmd
            assert "BATCH4_HOSTS=a,z" in cmd and f"SOFT_STORE_ENDPOINT={endpoint}" in cmd
            assert cmd[-3:] == ["torchrun", "scripts/cross_job_gpu.py", str(folder)]
            assert IMAGE in cmd and "--device=/dev/kfd" in cmd and "--gres=none" not in cmd
            assert all(f"{k}={v}" in cmd for k, v in ENV.items())
            allocation.append(dict(node=host, jobid=job, step_id="0", exit_code=0))
        if bad == "job":
            allocation[1]["jobid"] = "22"
        write_json(record, dict(allocation=allocation))
        write_json(endpoint, dict(transport="tcp", nodes=2, port=12345, all_ack_s=.3,
                                  received_s={"0": .1, "1": .2}))
        for i in range(16):
            row = dict(rank=i, host=suite.nodes[i // 8], local_rank=i % 8,
                       world=dict(value=136, ms=i+1), subgroup=dict(value=10, ms=i+2) if i in (0, 8) else None)
            if bad == "host" and i == 8:
                row["host"] = "a"
            if bad == "subgroup" and i == 8:
                row["subgroup"]["value"] = 9
            if bad == "world" and i == 15:
                row["world"]["value"] = 135
            if bad == "duration" and i == 12:
                row["world"]["ms"] = 0
            if bad != "missing" or i != 4:
                write_json(folder / f"rank-{i}.json", row)
        return 0

    def train(*args, **kwargs):
        if not kwargs.get("dry_run"):
            assert (folder / "summary.json").is_file()
            trained.append(True)
        return dict(status="exited")

    monkeypatch.setattr(launcher, "launch_steps", launch)
    monkeypatch.setattr(launcher, "run_spec", train)
    monkeypatch.setattr(chain_run, "verify_smoke_exchange", lambda run: None)
    monkeypatch.setattr(chain_report, "aggregate", lambda *args: dict(status="failed" if bad == "training" else "ok"))
    monkeypatch.setattr(chain_report, "verify", lambda run: None)
    if bad:
        if bad == "missing":
            monkeypatch.setattr(gpu, "wait_files", lambda paths, timeout: all(p.exists() for p in paths))
        with pytest.raises((ValueError, RuntimeError)):
            chain_run.measure(suite, "smoke", {}, None)
        assert "Verified cross-job smoke" not in capsys.readouterr().out
        assert bool(trained) == (bad == "training")
        assert (suite.root / "smoke.tar.gz.sha256").is_file()
        return
    chain_run.measure(suite, "smoke", {}, None)
    assert trained
    out = capsys.readouterr().out
    assert "SUM=136 max_ms=16.000" in out and "SUM=10 max_ms=10.000" in out
    assert out.index("PACKAGE") < out.index("Verified cross-job smoke")
    with tarfile.open(suite.root / "smoke.tar.gz") as archive:
        assert "smoke/gpu/summary.json" in archive.getnames()
    assert read_json(folder / "summary.json")["subgroup"]["members"] == [0, 8]


@pytest.mark.parametrize("rank,corrupt", [(0, False), (8, False), (15, False), (8, True)])
def test_worker_reductions(tmp_path, monkeypatch, rank, corrupt):
    torch = pytest.importorskip("torch")
    import torch.distributed as dist

    for k, v in dict(ENV, LOCAL_RANK=str(rank % 8), LOCAL_WORLD_SIZE="8", BATCH4_HOSTS="a,z",
                     SLURMD_NODENAME="az"[rank // 8]).items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(gpu, "ELEMENTS", 4)
    monkeypatch.setattr(gpu, "publish_marker", write_json)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(torch.cuda, "set_device", lambda i: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    full = torch.full
    monkeypatch.setattr(torch, "full", lambda shape, value, device, dtype: full(shape, value, dtype=dtype))
    calls = []

    def group(ranks, backend, timeout):
        assert ranks == [0, 8] and backend == "nccl"
        return "pair"

    def reduce(data, op, group):
        assert op == dist.ReduceOp.SUM and data.eq(rank + 1).all()
        calls.append(group)
        data.fill_(10 if group == "pair" else 136)
        if corrupt and group == "pair":
            data[-1] = -1

    monkeypatch.setattr(dist, "init_process_group", lambda backend, timeout: None)
    monkeypatch.setattr(dist, "get_rank", lambda: rank)
    monkeypatch.setattr(dist, "get_world_size", lambda: 16)
    monkeypatch.setattr(dist, "new_group", group)
    monkeypatch.setattr(dist, "all_reduce", reduce)
    monkeypatch.setattr(dist, "barrier", lambda device_ids: None)
    monkeypatch.setattr(dist, "destroy_process_group", lambda *args: None)
    if corrupt:
        with pytest.raises(RuntimeError, match="expected 10"):
            gpu.worker(tmp_path)
        assert not (tmp_path / f"rank-{rank}.json").exists()
    else:
        gpu.worker(tmp_path)
        assert calls == [dist.group.WORLD] + (["pair"] if rank in (0, 8) else [])
        assert read_json(tmp_path / f"rank-{rank}.json")["world"]["value"] == 136
