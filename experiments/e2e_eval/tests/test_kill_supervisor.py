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


def test_tp_smoke_signal_window():
    # 81c0750, 16 GPUs, fault 1 on rank 7. Times in the target host's monotonic clock.
    op = ks._op(1, [4, 5, 6, 7], "all_reduce", 1, 20971520)
    event = dict(target=7, operation=op, pending_s=1984788.642227425, signal_s=1984788.642427157,
                 after_signal_s=1984788.642598728, reaped_s=1984788.957171467, returncode=-9)
    starts = (1984788.641873193, 1984788.642118825, 1984788.642334266)
    notices = (1984788.643232413, 1984788.643474485, 1984788.643025502)
    peers = {r: dict(entries=[dict(operation=op, entry_s=s)], notification_s=n)
             for r, (s, n) in enumerate(zip(starts, notices), 4)}
    query = 1984788.642591828
    assert ks._witness(event, peers, query) is None  # Historical verdict is unchanged.
    event["witness_version"] = 2
    assert ks._witness(event, peers, query) == dict(kind="target_pending_at_trigger", before_query_s=query)
    assert ks._witness(event, peers, event["after_signal_s"] + .000001)["kind"] == "target_work_incomplete"
    assert ks._witness(dict(event, returncode=0), peers, query) is None
    for peer in peers.values():
        peer["entries"][0]["work_status"] = "pending"
    for t in (0., event["signal_s"] - .000001, event["signal_s"], event["reaped_s"] + .000001):
        assert ks._witness(event, peers, t) is None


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

    last = bytearray(8)

    def run():
        return ks._dispatch(child, store, event, msg, {0, 1}, last, tmp_path)

    return NS(run=run, msg=msg, last=last, child=child, store=store, event=event, path=tmp_path / "event-1.json")


def test_trigger_hit_requires_steady_receipt(attempt, monkeypatch):
    clock = NS(now=100.)
    monkeypatch.setattr(ks, "_clock", lambda: clock.now)

    def issue(*args):
        ks.c_uint64.from_buffer(attempt.last).value = 100_000_050_000
        clock.now = 100.0001

    ks.os.kill.side_effect = issue
    attempt.store.set("1/peer/0", json.dumps(dict(entries=[], notification_s=100.1)))
    del attempt.store["commit/24/0"]
    with pytest.raises(TimeoutError):
        attempt.run()
    record = read_json(attempt.path)
    assert record["witness"]["kind"] == "target_pending_at_trigger"
    assert record["hit_status"] == "hit" and record["status"] == "failed"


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


def test_dp_below_planned_size_cannot_trigger_signal(attempt):
    attempt.event.update(domain="dp", min_nbytes=20 * 1024**2)
    with pytest.raises(ValueError, match="unexpected target"):
        attempt.run()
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


@pytest.mark.parametrize("status", ["pending", "completed", "query_error", "not_sampled"])
def test_peer_observation_does_not_block_or_infer_abort(monkeypatch, status):
    state = NS(entries=[], peer_work=[], notification=None)
    monkeypatch.setattr(ks, "_worker", state)
    work = Mock()
    work.is_completed.return_value = status == "completed"
    if status == "query_error":
        work.is_completed.side_effect = RuntimeError("RCCL transport failed")
    entry = ks.entered(1, [0, 1], "all_reduce", 1, 64)
    if status == "not_sampled":
        state.notification = ks._clock()
    ks.submitted(entry, work, coalesced=False)
    state.notification = ks._clock()
    ks.sample_peer_work()
    assert entry["work_status"] == status
    assert ("query_error" in entry) == (status == "query_error")
    assert work.is_completed.call_count == int(status != "not_sampled")
    work.wait.assert_not_called()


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
    notify = Mock(side_effect=lambda *_: ks.sample_peer_work())
    monkeypatch.setattr(ks, "_worker", NS(store=client, on_kill=notify, channel=Mock(), verdict=None))
    monkeypatch.setenv("RANK", "2")
    ks.arm(1)
    entry = ks.entered(1, [2, 9], "all_reduce", 1, 128)
    work = Mock()
    work.is_completed.return_value = False
    ks.submitted(entry, work, coalesced=False)
    owner.set("1/signal", "kill")
    owner.set("1/status", "hit")
    assert ks.seal(1) == "hit"
    peer = json.loads(owner.get("1/peer/2"))
    assert peer["entries"][0]["operation"]["members"] == [2, 9]
    assert peer["entries"][0]["work_status"] == "pending"
    assert entry["entry_s"] <= entry["submitted_s"] <= peer["notification_s"] <= entry["query_start_s"]
    assert entry["query_start_s"] <= entry["query_end_s"]
    work.is_completed.assert_called_once_with()
    assert not ks._worker.peer_work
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
