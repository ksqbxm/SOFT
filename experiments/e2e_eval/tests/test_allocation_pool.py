"""CPU-only Slurm selection fixtures. No scheduler or node is contacted."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from allocation_pool import parse_jobs, read_job, select_pool


@pytest.fixture
def fake(monkeypatch):
    table = {"11": "11|RUNNING|01:30:00|3|n[04-06]", "22": "22|RUNNING|1-02:45:00|2|n[01-02]"}
    nodes = {"n[04-06]": ["n06", "n04", "n05"], "n[01-02]": ["n02", "n01"]}
    states = {"n05": "BUSY"}
    probes = []

    def command(argv, **kwargs):
        if argv[0] == "squeue":
            assert argv == ["squeue", "-h", argv[2], "-o", "%i|%T|%L|%D|%N"]
            assert argv[2].startswith("--jobs=")
            return table[argv[2].split("=")[1]]
        assert argv[:3] == ["scontrol", "show", "hostnames"]
        return "\n".join(nodes[argv[3]])

    def probe(argv, **kwargs):
        assert argv[0] == "srun" and argv[-1].endswith("/check_idle.py")
        assert kwargs["stdin"] == subprocess.DEVNULL
        job = next(a.split("=")[1] for a in argv if a.startswith("--jobid="))
        probes.append(job)
        assigned = nodes[argv[argv.index("-w") + 1]]
        output = "\n".join(f"{node} {states.get(node, 'TRUE_IDLE')}" for node in assigned)
        return subprocess.CompletedProcess(argv, 0, stdout=output, stderr="")

    monkeypatch.setattr(subprocess, "check_output", command)
    monkeypatch.setattr(subprocess, "run", probe)
    return table, nodes, states, probes


@pytest.mark.parametrize("value", ["", "11,11", "11,", "11.2", "-1", "11-12", "0", "11,--all"])
def test_bad_job_list(value):
    with pytest.raises(ValueError):
        parse_jobs(value)


@pytest.mark.parametrize("row", ["99|RUNNING|2-00:00:00|2|n[01-02]",
                                 "11|PENDING|12:00:00|3|n[04-06]",
                                 "11|RUNNING|01:29:59|3|n[04-06]",
                                 "11|RUNNING|N/A|3|n[04-06]"])
def test_not_listed_running_or_long_enough(fake, row, tmp_path):
    table, _, _, probes = fake
    table["11"] = row
    with pytest.raises(ValueError, match="insufficient"):
        select_pool(tmp_path, ["11"], 1, 60, 30)
    assert not probes


def test_cross_job_busy_and_deterministic_global_rank(fake, tmp_path):
    _, nodes, _, probes = fake
    pool = select_pool(tmp_path, parse_jobs("11,22"), 3, 60, 30)
    assert probes == ["11", "22"]
    assert pool["nodes"] == ["n01", "n04", "n06"]
    assert pool["by_node"] == {"n01": "22", "n04": "11", "n06": "11"}
    assert pool["remaining_s"] == {"11": 5400, "22": 96300}
    assert json.loads((tmp_path / "preflight/pool.json").read_text())["nodes"] == pool["nodes"]
    nodes["n[04-06]"].reverse()
    nodes["n[01-02]"].reverse()
    assert select_pool(tmp_path, ["11", "22"], 3, 60, 30)["nodes"] == pool["nodes"]


def test_single_job_priority_reuse_and_split_smoke(fake, tmp_path):
    table, _, states, _ = fake
    table["22"] = table["22"].replace("1-02:45:00", "UNLIMITED")
    jobs = ["11", "22"]
    assert select_pool(tmp_path, jobs, 1, 20, 30, preferred=["n06"])["nodes"] == ["n06"]
    states["n04"] = "BUSY"
    pool = select_pool(tmp_path, jobs, 2, 20, 30)
    assert pool["nodes"] == ["n01", "n02"] and pool["remaining_s"]["22"] is None
    assert select_pool(tmp_path, jobs, 2, 20, 30, split_smoke=True)["by_node"] == {"n01": "22", "n06": "11"}
    states["n06"] = "BUSY"
    with pytest.raises(ValueError, match="insufficient"):
        select_pool(tmp_path, jobs, 2, 20, 30, split_smoke=True)


def test_duplicate_physical_host_cannot_count_twice(fake, tmp_path):
    _, nodes, _, _ = fake
    nodes["n[01-02]"] = ["n04", "n02"]
    with pytest.raises(ValueError, match="insufficient"):
        select_pool(tmp_path, ["11", "22"], 4, 20, 30)


def test_budget_rechecked_after_probes(fake, monkeypatch, tmp_path):
    import allocation_pool

    times = iter([0, 2, 3, 4])
    monkeypatch.setattr(allocation_pool, "time", type("Clock", (), {"monotonic": times.__next__}))
    assert select_pool(tmp_path, ["11", "22"], 2, 60, 30)["nodes"] == ["n01", "n02"]


def test_recheck_job_before_launch(fake):
    table, _, _, probes = fake
    assert read_job("11") == (5400, ["n06", "n04", "n05"])
    table["11"] = table["11"].replace("RUNNING", "COMPLETING")
    with pytest.raises(ValueError, match="COMPLETING"):
        read_job("11")
    assert not probes
