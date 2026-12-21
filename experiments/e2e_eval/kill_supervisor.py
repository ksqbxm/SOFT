"""Opt-in torchrun worker wrapper. Only the wrapper can kill its single owned child."""
import json
import mmap
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from ctypes import c_uint64
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

from config import write_json

_clock = time.perf_counter
_worker = SimpleNamespace()


def _control(plan):
    # New connection to the existing agent's listener, independent of old RCCL WORLD.
    import torch.distributed as dist

    client = dist.TCPStore(os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]),
                           world_size=None, is_master=False, timeout=timedelta(seconds=120))
    return dist.PrefixStore("soft-kill/" + plan["run_id"], client)


def _send(kind, **fields):
    _worker.channel.sendall(json.dumps(dict(kind=kind, pid=os.getpid(), **fields)).encode())


def start(on_kill):
    """Training process only. The watcher can notify training even if the main thread blocks."""
    w = _worker
    w.channel = socket.socket(fileno=int(os.environ.pop("SOFT_KILL_FD")))
    w.channel.settimeout(5)
    fd = int(os.environ.pop("SOFT_PENDING_FD"))
    w.last = mmap.mmap(fd, 8)
    os.close(fd)
    w.store = _control(json.loads(os.environ["SOFT_KILL_PLAN"]))
    w.on_kill, w.verdict, w.index = on_kill, None, 0


def arm(index):
    """Subscribe before entering any selected collective."""
    w = _worker
    _send("arm", index=index)
    w.index, w.entries, w.notification, w.error = index, [], None, None
    w.peer_work = []
    watch = w.store.clone()

    def listen():
        try:
            signal_type = watch.get(f"{index}/signal")
            if signal_type == b"kill":
                w.notification = _clock()
                w.on_kill(index, w.notification)
            elif signal_type != b"miss":
                raise RuntimeError("invalid kill notification")
        except BaseException as exc:
            w.error = exc

    w.listener = threading.Thread(target=listen, daemon=True)
    w.listener.start()


def _op(index, members, op, ordinal, nbytes):
    return dict(index=index, members=sorted(members), op=op, ordinal=ordinal, nbytes=nbytes)


def entered(index, members, op, ordinal, nbytes) -> dict:
    """Observe peer API entry. No store access or injected wait on the peer's critical path."""
    at = _clock()
    entry = dict(entry_s=at, operation=_op(index, members, op, ordinal, nbytes))
    _worker.entries.append(entry)
    return entry


def submitted(entry: dict, work, *, coalesced: bool) -> None:
    """Hold only the first matching native Work per group, until the listener joins."""
    entry.update(submitted_s=_clock(), coalesced=coalesced, work_status="not_sampled")
    if _worker.notification is None:
        _worker.peer_work.append((entry, work))


def sample_peer_work() -> None:
    """Query once on the local device after notification and before any local abort."""
    for entry, work in tuple(_worker.peer_work):
        entry["query_start_s"] = _clock()
        try:
            entry["work_status"] = "completed" if work.is_completed() else "pending"
        except RuntimeError as exc:
            # Transport failure is not proof of a pending operation. Still abort the old groups.
            entry.update(work_status="query_error", query_error=repr(exc))
        entry["query_end_s"] = _clock()


def pending(index, members, op, ordinal, nbytes, work=None):
    """Request one signal after the target has observed its own queued Work incomplete."""
    _send("pending", operation=_op(index, members, op, ordinal, nbytes), pending_s=_clock())
    deadline = _clock() + 5
    while work is not None and _clock() < deadline:
        before = time.perf_counter_ns()
        if work.is_completed():
            break
        # Timestamp the START of each negative query. Writing the timestamp
        # after the query instead could turn a pre-trigger poll into a hit.
        c_uint64.from_buffer(_worker.last).value = before
    time.sleep(max(0., deadline - _clock()))
    raise TimeoutError("target survived an authorized SIGKILL request")


def miss(index, reason):
    """No target signal. Allow all workers to drain the uncommitted prefix."""
    _send("miss", index=index, reason=reason)


def seal(index):
    """Present the outstanding-operation evidence before starting recovery."""
    w = _worker
    w.listener.join(timeout=120)
    if w.listener.is_alive() or w.error:
        raise RuntimeError("kill notification failed") from w.error
    w.peer_work.clear()
    w.store.set(f"{index}/peer/{os.environ['RANK']}", json.dumps(
        dict(entries=w.entries, notification_s=w.notification, pid=os.getpid())))
    w.verdict = w.store.get(f"{index}/status").decode()
    return w.verdict


def commit(step):
    """Let the supervisor timestamp receipt of real commits, including the replay."""
    _send("commit", step=step)
    return _worker.verdict


def done():
    """The training endpoint has reached its scheduled retirement or final commit."""
    _send("done")


def _witness(event, peers, last_pending):
    op = event["operation"]
    if event["after_signal_s"] < last_pending <= event["reaped_s"]:
        return dict(kind="target_work_incomplete", before_query_s=last_pending)
    for rank, proof in peers.items():
        if rank not in op["members"] or rank == event["target"]:
            continue
        for entry in proof["entries"]:
            if entry["operation"] != op:
                continue
            # Monotonic epochs are shared only inside one physical host. For a
            # remote peer, receipt of a post-kill message is a causal lower bound.
            same_host = rank // 8 == event["target"] // 8
            bound = event["after_signal_s"] if same_host else proof["notification_s"]
            if bound is not None and entry["entry_s"] > bound:
                return dict(kind="late_peer", rank=rank, same_host=same_host, **entry,
                            notification_s=proof["notification_s"])
    # signal_s is the supervisor's injection trigger, also used for the deadlines.
    # A target killed inside kill(2) may never poll again after the caller returns.
    # Preserve the stronger proofs above and never infer local progress from a
    # peer's Work, an abort, a successful replay or an arbitrary time tolerance.
    if (event.get("witness_version") == 2 and event["returncode"] == -9
            and event["pending_s"] <= event["signal_s"] < last_pending
            <= event["after_signal_s"] <= event["reaped_s"]):
        return dict(kind="target_pending_at_trigger", before_query_s=last_pending)
    return None


def _wait(store, keys, deadline, stage):
    left = deadline - _clock()
    if left <= 0:
        raise TimeoutError(stage)
    store.wait(keys, timedelta(seconds=left))
    now = _clock()
    if now > deadline:
        raise TimeoutError(stage)
    return now


def _authorize(event, rank, operation, active):
    members = operation["members"]
    pp = event["domain"] == "pp"
    if (rank != event["target"] or event["index"] != operation["index"]
            or operation["op"] != ("recv_send" if pp else "all_reduce")
            or rank not in members or not set(members) <= active
            or len(members) != len(set(members)) or len(members) < 2
            or (pp and len(members) != 2) or operation["ordinal"] != 1
            or operation["nbytes"] < event.get("min_nbytes", 1)):
        raise ValueError("unexpected target, communication or generation")


def _dispatch(child, store, event, request, active, last, path):
    """Only the target supervisor issues the signal and scores its deadlines."""
    i, target = event["index"], event["target"]
    fired = request["kind"] == "pending"
    record = dict(event, **request, status="failed")
    try:
        if fired:
            _authorize(event, target, request["operation"], active)
            if child.poll() is not None or not 0 <= _clock() - request["pending_s"] < 5:
                raise RuntimeError("target already exited or stale operation")
            record["signal_s"] = _clock()
            os.kill(child.pid, signal.SIGKILL)
            record["after_signal_s"] = _clock()
            store.set(f"{i}/signal", "kill")
            record["returncode"] = child.wait(timeout=15)
            record["reaped_s"] = _clock()
            if child.returncode != -signal.SIGKILL:
                raise RuntimeError("target did not exit by SIGKILL")
            peers = active - {target}
        else:
            store.set(f"{i}/signal", "miss")
            peers = active
        deadline = record.get("signal_s", _clock()) + 120
        keys = {r: f"{i}/peer/{r}" for r in peers}
        _wait(store, list(keys.values()), deadline, "evidence or communication drain")
        if fired:
            # Preserve negative as well as positive evidence for independent review.
            proof = {r: json.loads(store.get(k)) for r, k in keys.items() if r in request["operation"]["members"]}
            last_pending = c_uint64.from_buffer(last).value / 1e9
            record.update(witness_version=2, peer_evidence=proof, last_pending_start_s=last_pending or None)
            record["witness"] = _witness(record, proof, last_pending)
            record["status"] = "hit" if record["witness"] else "uncertain"
            record["reason"] = ("confirmed outstanding work" if record["witness"]
                                else "no causal witness at signal")
            if record["witness"] and record["witness"]["kind"] == "target_pending_at_trigger":
                record["reason"] = "target pending at kill request; no post-return proof"
        else:
            record["status"] = "miss"
        record["hit_status"] = record["status"]
        store.set(f"{i}/status", record["status"])
        if fired:
            for stage, offset, limit in [("recovery", 0, 120), ("steady", 3, 180)]:
                step = event["step"] + offset
                keys = [f"commit/{step}/{rank}" for rank in event["survivors"]]
                ack = _wait(store, keys, record["signal_s"] + limit, stage)
                record[f"{stage}_ack_s"] = ack
                record[f"{stage}_elapsed_s"] = ack - record["signal_s"]
                if record["status"] != "hit":
                    break
        store.set(f"{i}/reason", record["reason"])
        store.set(f"{i}/scored", record["status"])
        return record["status"]
    except BaseException as exc:
        record.update(status="failed", reason=repr(exc))
        raise
    finally:
        write_json(path / f"event-{i}.json", record, fsync=True)


def _validate_done(event, rank, step, n, status):
    if event is None or status not in ("hit", "uncertain", "miss"):
        raise RuntimeError("unexpected exit before fault verdict")
    if status == "miss" or rank not in event["survivors"]:
        expected = event["step"] - 1
    elif status == "uncertain":
        expected = event["step"]
    elif event["index"] == n:
        expected = event["step"] + 5
    else:
        raise RuntimeError("unexpected retirement of an active worker")
    if step != expected:
        raise RuntimeError(f"exit at step {step}, expected {expected}")


def _supervise(plan, rank, child, channel, store, last, receipt, path):
    events = plan["events"]
    step = i = 0
    active = set(range(plan["world_size"]))
    event = status = None
    channel.settimeout(1)
    deadline = _clock() + 600
    while True:
        if _clock() > deadline:
            raise TimeoutError(f"no progress after step {step}")
        try:
            data = channel.recv(8192)
        except socket.timeout:
            if child.poll() is not None:
                raise RuntimeError(f"unannounced child exit {child.returncode}")
            continue
        if not data:
            raise RuntimeError("training channel closed without an authorized exit")
        msg = json.loads(data)
        if msg["pid"] != child.pid:
            raise RuntimeError("unexpected child identity")
        kind = msg["kind"]
        if kind == "arm":
            if i and store.get(f"{i}/scored") != b"hit":
                raise RuntimeError("previous fault not confirmed and recovered")
            active = set(events[i-1]["survivors"]) if i else active
            i += 1
            receipt["index"] = i
            event = events[i-1]
            if (msg["index"] != i or event["index"] != i or step != event["step"] - 1
                    or event["target"] not in active or event["target"] == 0 or rank not in active
                    or not set(event["survivors"]) <= active - {event["target"]}
                    or not event["survivors"]):
                raise RuntimeError("unexpected fault order or training membership")
            deadline = _clock() + 240
        elif kind in ("miss", "pending"):
            if (event is None or event["target"] != rank or step + 1 != event["step"]
                    or msg.get("index", i) != i or status is not None):
                raise RuntimeError("unauthorized kill request")
            status = _dispatch(child, store, event, msg, active, last, path)
            if kind == "pending":
                receipt["exit_kind"] = "target"
                break
        elif kind == "commit":
            if msg["step"] != step + 1:
                raise RuntimeError("non-contiguous worker commits")
            step += 1
            receipt["last_commit"] = step
            if event and step in (event["step"], event["step"] + 3):
                store.set(f"commit/{step}/{rank}", "1")
            deadline = _clock() + 180
        elif kind == "done":
            status = store.get(f"{i}/status").decode() if i else None
            _validate_done(event, rank, step, len(events), status)
            # A retired rank zero keeps the training-side control plane alive until
            # the final commit. This allowance never changes either recovery deadline.
            parked = rank == 0 and rank not in event["survivors"] and status != "miss"
            if child.wait(timeout=1200 if parked else 120) != 0:
                raise RuntimeError(f"training process exited {child.returncode}")
            receipt["exit_kind"] = "controlled"
            break
        else:
            raise RuntimeError(f"invalid worker message {kind}")

    receipt["returncode"] = child.returncode
    receipt["verified_s"] = _clock()
    write_json(path / f"supervisor-{rank}.json", receipt)
    store.set(f"exited/{rank}", str(i))
    # A killed worker can be on node zero. Keep every agent alive through the
    # training endpoint, never wait for host-side aggregation.
    if rank == 0:
        keys = [f"exited/{r}" for r in range(plan["world_size"])]
        _wait(store, keys, _clock() + 1800, "training endpoints")
        final = max(int(store.get(k)) for k in keys)
        status = store.get(f"{final}/scored").decode()
        if status not in ("hit", "miss", "uncertain") or (status == "hit" and final != len(events)):
            raise RuntimeError("invalid terminal status or short successful chain")
        result = dict(index=final, status="passed" if status == "hit" else status,
                      reason=store.get(f"{final}/reason").decode(), all_exits_verified=True)
        write_json(path / "decision.json", result, fsync=True)
        store.set("release", "1")
    _wait(store, ["release"], _clock() + 1800, "supervisor release")


def main():
    """Torchrun entrypoint. Never instantiate a training group or restart a child."""
    plan = json.loads(os.environ["SOFT_KILL_PLAN"])
    rank = int(os.environ["RANK"])
    path = Path(plan["directory"])
    if (os.environ["LAUNCH_BACKEND"] != "torchrun" or int(os.environ["TORCHELASTIC_RESTART_COUNT"])
            or int(os.environ["WORLD_SIZE"]) != plan["world_size"]):
        raise RuntimeError("invalid supervisor launch")
    receipt = dict(rank=rank, index=0, hostname=socket.gethostname(), supervisor_pid=os.getpid(),
                   run_id=plan["run_id"], started_s=_clock())
    child = store = None

    def terminate(*_):
        raise InterruptedError("torchrun terminated supervisor")

    signal.signal(signal.SIGTERM, terminate)
    try:
        store = _control(plan)
        left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        with left, right, tempfile.TemporaryFile() as pending_file:
            pending_file.truncate(8)
            fd = pending_file.fileno()
            env = dict(os.environ, SOFT_KILL_FD=str(right.fileno()), SOFT_PENDING_FD=str(fd))
            with mmap.mmap(fd, 8) as last:
                argv = [sys.executable, str(Path(__file__).with_name("entrypoint.py")), *sys.argv[1:]]
                child = subprocess.Popen(argv, pass_fds=(right.fileno(), fd), env=env, stdin=subprocess.DEVNULL)
                right.close()
                stat = Path(f"/proc/{child.pid}/stat").read_text().rsplit(")", 1)[1].split()
                receipt.update(pid=child.pid, start_ticks=int(stat[19]))
                write_json(path / f"supervisor-{rank}.json", receipt)
                _supervise(plan, rank, child, left, store, last, receipt, path)
    except BaseException as exc:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        receipt.update(status="failed", reason=repr(exc), traceback=traceback.format_exc(), all_exits_verified=False)
        if child is not None:
            if child.poll() is None:
                child.kill()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    receipt["cleanup_timeout"] = True
            receipt["returncode"] = child.returncode
        write_json(path / f"failure-{rank}.json", receipt)
        if store is not None and store.add("failures", 1) == 1:
            write_json(path / "decision.json", receipt, fsync=True)
        raise


if __name__ == "__main__":
    main()
