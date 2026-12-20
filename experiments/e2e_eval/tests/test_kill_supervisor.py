"""CPU-only tests. Dispatch never sends a real signal in these fixtures."""
import functools
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import kill_supervisor as ks
import launcher
from config import read_json


def test_supervisor_requires_opt_in(monkeypatch, tmp_path):
    monkeypatch.setattr(launcher, "train_argv", lambda *a, **kw: [])
    spec = dict(method="soft", mode="chain", env={}, output_dir=str(tmp_path))
    attempt = dict(endpoint="ep", nodes=["n0", "n1"], attempt=0)

    def entry():
        cmd = launcher.torch_command(spec, attempt, tmp_path / "spec", "attempt", 1, "python")
        assert cmd[cmd.index("--max-restarts") + 1] == "0"
        return cmd[cmd.index("--spec") - 1]

    assert entry().endswith("entrypoint.py")
    spec["env"]["SOFT_KILL_PLAN"] = "{}"
    assert entry().endswith("kill_supervisor.py")
    attempt["attempt"] = 1
    with pytest.raises(ValueError, match="fresh"):
        entry()


def test_proof_needs_same_operation_and_causal_clock():
    op = ks._op(1, [8, 2], "all_reduce", 1, 20)
    record = dict(target=8, operation=op, after_signal_s=10., reaped_s=11.)
    peer = dict(notification_s=110., entries=[dict(operation=op, entry_s=100.)])
    # Clock skew does not make a cross-node pre-notification submission a witness.
    assert not ks._witness(record, {2: peer}, 10.)
    assert not ks._witness(record, {}, 15.)
    assert ks._witness(record, {}, 10.1)["kind"] == "target_work_incomplete"
    peer["entries"][0]["entry_s"] = 111.
    assert ks._witness(record, {2: peer}, 0.)["rank"] == 2
    peer["entries"][0]["operation"] = dict(op, ordinal=2)
    assert not ks._witness(record, {2: peer}, 0.)


class Store(dict):
    def set(self, key, value):
        self[key] = value.encode()

    def wait(self, keys, timeout):
        if not all(k in self for k in keys):
            raise TimeoutError(keys)


@pytest.fixture
def attempt(monkeypatch, tmp_path):
    store = Store()
    child = NS(pid=55, poll=lambda: None, returncode=-9, wait=lambda **kw: -9)
    monkeypatch.setattr(ks, "os", NS(kill=Mock()))
    monkeypatch.setattr(ks, "signal", NS(SIGKILL=9))
    monkeypatch.setattr(ks, "_clock", lambda: 100.)
    event = dict(index=1, domain="tp", step=21, target=1, survivors=[0])
    op = ks._op(1, [0, 1], "all_reduce", 1, 100)
    msg = dict(kind="pending", pid=55, operation=op, pending_s=99.)
    for rank in (0, 1):
        store.set(f"1/peer/{rank}", json.dumps(dict(notification_s=100.2, entries=[dict(operation=op, entry_s=100.1)])))
    store.set("commit/21/0", "1")
    store.set("commit/24/0", "1")

    def run():
        return ks._dispatch(child, store, event, msg, {0, 1}, bytearray(8), tmp_path)

    return NS(run=run, msg=msg, child=child, store=store, event=event, path=tmp_path / "event-1.json")


def test_authorized_signal_and_both_deadlines(attempt):
    assert attempt.run() == "hit"
    ks.os.kill.assert_called_once_with(attempt.child.pid, 9)
    result = read_json(attempt.path)
    assert result["returncode"] == -9 and result["witness"]["rank"] == 0
    assert result["recovery_ack_s"] == result["steady_ack_s"] == 100.


@pytest.mark.parametrize("case", ["wrong_group", "stale", "wrong_exit", "missing_replay", "missing_steady"])
def test_fail_closed(attempt, case):
    if case == "wrong_group":
        attempt.msg["operation"]["members"] = [1, 9]
    elif case == "stale":
        attempt.msg["pending_s"] = 95.
    elif case == "wrong_exit":
        attempt.child.returncode = 137
    else:
        del attempt.store["commit/21/0" if case == "missing_replay" else "commit/24/0"]
    with pytest.raises((ValueError, RuntimeError, TimeoutError)):
        attempt.run()
    assert read_json(attempt.path)["status"] == "failed"
    if case in ("wrong_group", "stale"):
        ks.os.kill.assert_not_called()


def test_miss_and_uncertain_have_distinct_exit_points(attempt):
    attempt.store.set("1/peer/0", json.dumps(dict(entries=[])))
    assert attempt.run() == "uncertain"
    record = read_json(attempt.path)
    assert record["last_pending_start_s"] is None and record["peer_evidence"]["0"]["entries"] == []
    ks._validate_done(attempt.event, 0, 21, 3, "uncertain")
    ks.os.kill.reset_mock()
    attempt.msg.update(kind="miss", reason="already complete")
    assert attempt.run() == "miss"
    ks.os.kill.assert_not_called()
    ks._validate_done(attempt.event, 0, 20, 3, "miss")
    with pytest.raises(RuntimeError):
        ks._validate_done(attempt.event, 0, 21, 3, "miss")


def test_active_survivor_cannot_retire_early(attempt):
    ks._validate_done(attempt.event, 0, 26, 1, "hit")
    with pytest.raises(RuntimeError, match="unexpected retirement"):
        ks._validate_done(attempt.event, 0, 26, 3, "hit")


def test_terminal_decision_waits_for_acknowledged_exits(attempt, tmp_path):
    messages = [dict(kind="commit", step=i) for i in range(1, 27)]
    messages.insert(20, dict(kind="arm", index=1))
    messages.append(dict(kind="done"))
    channel = Mock()
    channel.recv.side_effect = [json.dumps(dict(m, pid=55)).encode() for m in messages]
    store = attempt.store
    for key, value in [("1/status", "hit"), ("1/scored", "hit"), ("1/reason", "ok"), ("exited/1", "1")]:
        store.set(key, value)
    child = NS(pid=55, returncode=0, wait=lambda **kw: 0)
    ks._supervise(dict(world_size=2, events=[attempt.event]), 0, child, channel, store, None, {}, tmp_path)
    decision = read_json(tmp_path / "decision.json")
    assert decision["status"] == "passed" and decision["all_exits_verified"]


def test_child_control_path_no_process_group(monkeypatch):
    import torch.distributed as dist
    # Connect through the same kernel-selected port and static bootstrap as store_launch.
    from torch.distributed.elastic.rendezvous import \
        static_tcp_rendezvous as static

    if sys.platform == "win32":
        factory = functools.partial(dist.TCPStore, use_libuv=False)
        monkeypatch.setattr(static, "TCPStore", factory)
        monkeypatch.setattr(dist, "TCPStore", factory)
    host = "127.0.0.1"
    listener = dist.TCPStore(host, 0, world_size=None, is_master=True, wait_for_workers=False, multi_tenant=True)
    agent = static.StaticTCPRendezvous(host, listener.port, 0, 1, "job", 5).next_rendezvous()
    endpoint = agent.bootstrap_store_info
    monkeypatch.setenv("MASTER_ADDR", endpoint.master_addr)
    monkeypatch.setenv("MASTER_PORT", str(endpoint.master_port))
    owner, client = [ks._control(dict(run_id="attempt1")) for _ in range(2)]
    notify = Mock()
    monkeypatch.setattr(ks, "_worker", NS(store=client, on_kill=notify, channel=Mock(), verdict=None))
    monkeypatch.setenv("RANK", "2")
    ks.arm(1)
    ks.entered(1, [2, 9], "all_reduce", 1, 128)
    owner.set("1/signal", "kill")
    owner.set("1/status", "hit")
    assert ks.seal(1) == "hit"
    peer = json.loads(owner.get("1/peer/2"))
    assert peer["entries"][0]["operation"]["members"] == [2, 9]
    notify.assert_called_once_with(1, peer["notification_s"])
    assert ks.commit(21) == "hit"
    ks.done()


@pytest.mark.parametrize("status,rank,timeout", [("hit", 0, 1200), ("uncertain", 0, 1200),
                                                  ("miss", 0, 120), ("hit", 2, 120)])
def test_only_parked_controller_gets_extended_exit_wait(attempt, tmp_path, status, rank, timeout):
    store = attempt.store
    channel = Mock()
    child = NS(pid=55, returncode=0, wait=Mock(return_value=0))
    messages = [dict(kind="commit", step=i) for i in range(1, 21)]
    messages.extend([dict(kind="arm", index=1), dict(kind="done")])
    channel.recv.side_effect = [json.dumps(dict(m, pid=55)).encode() for m in messages]
    for key, value in [("1/status", status), ("1/scored", status), ("1/reason", "test"),
                       ("exited/1", "1"), ("exited/2", "1"), ("release", "1")]:
        store.set(key, value)
    event = dict(attempt.event, survivors=[3])
    store.set("exited/3", "1")
    ks._supervise(dict(world_size=4, events=[event]), rank, child, channel, store, None, {}, tmp_path)
    child.wait.assert_called_once_with(timeout=timeout)


def test_unexpected_exit_overrides_miss(attempt, tmp_path):
    messages = [dict(kind="commit", step=i) for i in range(1, 21)]
    messages.extend([dict(kind="arm", index=1), dict(kind="done")])
    channel = Mock()
    channel.recv.side_effect = [json.dumps(dict(m, pid=55)).encode() for m in messages]
    attempt.store.set("1/status", "miss")
    with pytest.raises(RuntimeError, match="training process exited"):
        ks._supervise(dict(world_size=2, events=[attempt.event]), 0, attempt.child, channel, attempt.store, None, {}, tmp_path)
    assert "exited/0" not in attempt.store and not (tmp_path / "decision.json").exists()


@pytest.mark.parametrize("recovery,steady", [(120.01, 150.), (100., 180.01)])
def test_deadlines_are_absolute_from_kill(attempt, monkeypatch, recovery, steady):
    clock = NS(now=100.)
    monkeypatch.setattr(ks, "_clock", lambda: clock.now)

    def wait(keys, timeout):
        if keys[0].startswith("commit/"):
            clock.now = 100. + (recovery if keys[0].startswith("commit/21/") else steady)

    attempt.store.wait = wait
    with pytest.raises(TimeoutError):
        attempt.run()
    assert read_json(attempt.path)["status"] == "failed"


def test_uncertain_cannot_advance_to_another_kill(attempt, tmp_path):
    messages = [dict(kind="commit", step=i) for i in range(1, 27)]
    messages.insert(20, dict(kind="arm", index=1))
    messages.append(dict(kind="arm", index=2))
    channel = Mock()
    channel.recv.side_effect = [json.dumps(dict(m, pid=55)).encode() for m in messages]
    attempt.store.set("1/scored", "uncertain")
    plan = dict(world_size=3, events=[dict(attempt.event, survivors=[0, 2]),
                                      dict(attempt.event, index=2, target=2, step=27)])
    with pytest.raises(RuntimeError, match="previous fault"):
        ks._supervise(plan, 0, attempt.child, channel, attempt.store, None, {}, tmp_path)
