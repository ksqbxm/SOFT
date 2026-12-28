"""No live scheduler calls. Exercise the two scheduler views and each native adapter."""

import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import mistral_guard as guard


def test_snapshot(monkeypatch):
    calls = []

    def read(argv, **options):
        assert options["stdin"] is subprocess.DEVNULL
        calls.append(argv)
        if argv[0] == "squeue":
            job = argv[argv.index("-j")+1]
            assert job in ("17", "18")
            if "--steps" in argv:
                return "17.batch n1\n17.extern n1\n17.9 n2"
            return "17" if job == "17" else ""
        if "step" in argv:
            assert argv[-1] == "17"
            return "StepId=17.10 State=RUNNING NodeList=n3\nStepId=17.11 State=COMPLETED NodeList=n4"
        assert argv[:3] == ("scontrol", "show", "hostnames")
        return argv[-1]

    monkeypatch.setattr(guard.subprocess, "check_output", read)
    monkeypatch.setattr(guard.shutil, "disk_usage", lambda _: SimpleNamespace(free=30*10**9))
    assert guard.snapshot("17,18") == (["17"], guard.BAD | {"n2", "n3"})
    calls.clear()
    for jobs in ("", "17.2", "17,17", "0", "--all", "17,"):
        with pytest.raises(ValueError):
            guard.snapshot(jobs)
    monkeypatch.setattr(guard.shutil, "disk_usage", lambda _: SimpleNamespace(free=29*10**9))
    with pytest.raises(ValueError, match="30 GB"):
        guard.snapshot("17")
    assert not calls


@pytest.mark.parametrize("system", ["rh", "ch", "soft", "nx"])
def test_filter_before_probe(monkeypatch, system):
    hosts = ["n1", "n2", "n3", *guard.BAD]
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(guard, "_hosts", lambda _: hosts)
    monkeypatch.setattr(guard, "active", lambda job: {"n2"})
    native = SimpleNamespace(_probe=lambda *argv: argv, read_job=lambda *a, **kw: (100, hosts), BAD=set())
    monkeypatch.setitem(sys.modules, "resihp", SimpleNamespace(chain_nodes=native))
    monkeypatch.setitem(sys.modules, "chameleon", SimpleNamespace(chain_slurm=native))
    monkeypatch.setitem(sys.modules, "allocation_pool", native)
    monkeypatch.setitem(sys.modules, "launch", native)
    guard._install(system, ["17"], guard.BAD | {"n3"})
    if system == "soft":
        record = {}
        assert native.read_job("17", record=record) == (100, ["n1"])
        assert record["hosts"] == "n1"
        with pytest.raises(ValueError, match="unexpected job"):
            native.read_job("18")
    elif system == "rh":
        assert native._probe("17", len(hosts), "", []) == ("17", 1, "n1", [])
    elif system == "ch":
        assert native._probe("17", "", len(hosts), {}) == ("17", "n1", 1, {})
    else:
        assert native.BAD == guard.BAD | {"n3"}


def test_missing_controller_fails_closed(monkeypatch):
    monkeypatch.setattr(guard, "_read", lambda *args: "")
    with pytest.raises(ValueError, match="no controller"):
        guard.active("17")


def test_stop_owned_children_only(monkeypatch):
    stop = lambda children, steps, *args: steps
    soft = SimpleNamespace(_stop=stop)
    ch = SimpleNamespace(cancel_running=stop)
    rh = SimpleNamespace(_cancel=stop)
    monkeypatch.setitem(sys.modules, "slurm_steps", soft)
    monkeypatch.setitem(sys.modules, "resihp", SimpleNamespace(chain_steps=rh))
    monkeypatch.setitem(sys.modules, "launch_chain", ch)
    for system in ("rh", "soft", "ch"):
        guard.children_only(system)
    assert soft._stop({}, {"17": "8"}) == {}
    assert rh._cancel({}, {"17": "8"}, None) == {}
    assert ch.cancel_running({}, {"17": "8"}) == {}
