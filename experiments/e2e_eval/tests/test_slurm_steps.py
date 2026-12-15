"""Exercise the Slurm step controller with local receipts and simulated srun children."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import slurm_steps as steps


@pytest.fixture
def pool():
    return dict(jobids=["11", "22"], by_node={"a": "22", "b": "11", "c": "22"},
                remaining_s={"11": 5200, "22": 5300})


def test_each_step_has_its_own_hosts_and_the_same_worker_world(pool):
    payload = ["bash", "run_node.sh", "node", "--attempt", "all/attempt.json"]
    commands = steps.commands(pool, ["a", "b", "c"], payload)
    assert set(commands) == {"11", "22"}
    for job, hosts in {"11": ["b"], "22": ["a", "c"]}.items():
        cmd = commands[job]
        assert cmd[0] == "srun" and f"--jobid={job}" in cmd
        assert "--nodelist=" + ",".join(hosts) in cmd and "--ntasks-per-node=1" in cmd
        assert cmd[cmd.index("-N") + 1] == cmd[cmd.index("-n") + 1] == str(len(hosts))
        assert cmd[-len(payload):] == payload
    for nodes in ([], ["c", "a"], ["a", "a"]):
        with pytest.raises(ValueError):
            steps.commands(pool, nodes, payload)


def test_record_owned_step_before_docker(monkeypatch, tmp_path):
    monkeypatch.setattr(steps, "publish_marker", steps.write_json)
    cid = tmp_path / "a.cid"
    path = cid.with_suffix(".step.json")
    monkeypatch.delenv("SOFT_STEP_NONCE", raising=False)
    steps.record_step(cid)
    assert not path.exists()
    monkeypatch.setenv("SOFT_STEP_NONCE", "token")
    monkeypatch.setenv("SOFT_STEP_JOB", "22")
    monkeypatch.setenv("SLURM_JOB_ID", "22")
    monkeypatch.setenv("SLURMD_NODENAME", "a")
    monkeypatch.delenv("SLURM_STEP_ID", raising=False)
    monkeypatch.setenv("SLURM_STEPID", "7")
    steps.record_step(cid)
    assert steps.read_json(path) == dict(nonce="token", job="22", node="a", step="7")
    for job, step in [("11", "7"), ("22", "batch"), ("22", ""), ("22", "99.4")]:
        monkeypatch.setenv("SLURM_JOB_ID", job)
        monkeypatch.setenv("SLURM_STEP_ID", step)
        with pytest.raises(RuntimeError):
            steps.record_step(tmp_path / "bad.cid")
        assert not (tmp_path / "bad.step.json").exists()


@pytest.fixture
def sim(pool, tmp_path, monkeypatch):
    """Produce the same nonce-bound files as the host wrappers without timers or subprocesses."""
    provenance = tmp_path / "provenance.json"
    steps.write_json(provenance, {"source": {"commit": "existing"}})
    state = SimpleNamespace(children={}, cancelled=[], terminated=[], receipts={}, fail_launch=None,
                            result={"11": 0, "22": 0}, provenance=provenance)

    def start(cmd, **kw):
        job = kw["env"]["SOFT_STEP_JOB"]
        assert kw["stdin"] == subprocess.DEVNULL and kw["start_new_session"]
        assert f"--jobid={job}" in cmd and "--export=ALL" in cmd
        if state.fail_launch == job:
            raise OSError("partial launch")
        for host, cid in state.cids.items():
            if pool["by_node"][host] != job or state.receipts.get(host) == "missing":
                continue
            row = dict(nonce=kw["env"]["SOFT_STEP_NONCE"], job=job, step="7", node=host)
            row.update(state.receipts.get(host, {}))
            steps.write_json(cid.with_suffix(".step.json"), row)
        child = state.children[job] = SimpleNamespace(returncode=None)

        def poll():
            if child.returncode is None:
                child.returncode = state.result[job]
            return child.returncode

        def terminate():
            state.terminated.append(job)
            child.returncode = -15

        child.poll = poll
        child.terminate = terminate
        child.wait = lambda timeout=None: child.returncode
        return child

    def cancel(cmd, **kw):
        assert kw["stdin"] == subprocess.DEVNULL and cmd[0] == "scancel" and len(cmd) == 2
        job, step = cmd[1].split(".")
        assert step == "7" and state.children[job].returncode is None
        state.cancelled.append(cmd[1])
        if getattr(state, "cancel_fails", False):
            raise subprocess.CalledProcessError(1, cmd)
        state.children[job].returncode = -15

    def run(nodes=("a", "b", "c"), timeout=60):
        state.cids = {node: tmp_path / f"{node}.cid" for node in nodes}
        argv = steps.commands(pool, list(nodes), ["worker"])
        return steps.supervise(pool, argv, state.cids, None, timeout, provenance)

    state.run = run
    monkeypatch.setattr(steps.subprocess, "Popen", start)
    monkeypatch.setattr(steps.subprocess, "run", cancel)
    monkeypatch.setattr(steps, "wait_files", lambda files, **kw: all(p.is_file() for p in files))
    monkeypatch.setattr(steps, "time", SimpleNamespace(monotonic=iter(range(100)).__next__, sleep=lambda _: None))
    return state


@pytest.mark.parametrize("nodes", [("a", "c"), ("a", "b", "c")])
def test_success_preserves_provenance_and_global_rank_order(sim, pool, nodes):
    assert sim.run(nodes) == 0
    assert not sim.cancelled and not sim.terminated
    data = steps.read_json(sim.provenance)
    assert data["source"]["commit"] == "existing"
    assert data["allocation"] == [
        dict(node=node, node_rank=i, jobid=job, step_id="7", remaining_s=pool["remaining_s"][job], exit_code=0)
        for i, node in enumerate(nodes) for job in [pool["by_node"][node]]
    ]


def test_partial_launch_reaps_only_started_step(sim):
    sim.fail_launch = "11"
    sim.result["22"] = None
    with pytest.raises(OSError, match="partial launch"):
        sim.run()
    assert sim.cancelled == ["22.7"] and not sim.terminated
    assert steps.read_json(sim.provenance)["allocation"][1]["step_id"] is None


def test_nonzero_exit_cancels_only_other_owned_step(sim):
    sim.result.update({"11": 134, "22": None})
    assert sim.run() == 134
    assert sim.cancelled == ["22.7"] and not sim.terminated
    assert [n["exit_code"] for n in steps.read_json(sim.provenance)["allocation"]] == [-15, 134, -15]


@pytest.mark.parametrize("forgery", [{"nonce": "stale"}, {"job": "99"}, {"node": "elsewhere"},
                                     {"step": "batch"}, {"step": "7.8"}, {"step": "8"}])
def test_untrusted_or_inconsistent_sibling_receipt_never_authorizes_scancel(sim, forgery):
    sim.result.update({"11": 1, "22": None})
    sim.receipts["c"] = forgery
    assert sim.run() == 1
    assert not sim.cancelled and sim.terminated == ["22"]


def test_missing_receipt_blocks_success(sim):
    sim.receipts["a"] = "missing"
    with pytest.raises(RuntimeError, match="receipts"):
        sim.run()
    assert not sim.cancelled and not sim.terminated


def test_timeout_cancels_only_verified_step_and_stops_other_local_child(sim):
    sim.result.update({"11": None, "22": None})
    sim.receipts["b"] = "missing"
    with pytest.raises(TimeoutError):
        sim.run(timeout=.5)
    assert sim.cancelled == ["22.7"] and sim.terminated == ["11"]


def test_cancel_failure_falls_back_to_local_child_only(sim):
    sim.result.update({"11": 137, "22": None})
    sim.cancel_fails = True
    assert sim.run() == 137
    assert sim.cancelled == ["22.7"] and sim.terminated == ["22"]


def test_controller_interruption_stops_verified_steps(sim, monkeypatch):
    sim.result.update({"11": None, "22": None})

    def interrupt(_seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(steps.time, "sleep", interrupt)
    with pytest.raises(KeyboardInterrupt):
        sim.run()
    assert sorted(sim.cancelled) == ["11.7", "22.7"]


def test_pool_membership_cannot_expand_the_job_allowlist(sim, pool):
    pool["jobids"] = ["22"]
    with pytest.raises(ValueError, match="allocation"):
        sim.run()
    assert not sim.children


@pytest.mark.parametrize("tamper", ["job", "host", "missing"])
def test_step_must_match_the_selected_job_and_hosts_before_any_launch(sim, pool, tmp_path, tamper):
    nodes = ["a", "b", "c"]
    argv = steps.commands(pool, nodes, ["worker"])
    if tamper == "missing":
        del argv["11"]
    elif tamper == "job":
        argv["11"][argv["11"].index("--jobid=11")] = "--jobid=99"
    else:
        argv["11"][argv["11"].index("--nodelist=b")] = "--nodelist=x"
    with pytest.raises(ValueError):
        steps.supervise(pool, argv, {n: tmp_path / f"{n}.cid" for n in nodes}, None, 60, sim.provenance)
    assert not sim.children and not sim.cancelled
