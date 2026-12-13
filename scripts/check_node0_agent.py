"""Check that the torchrun agent's TCPStore outlives a nonzero worker on node 0."""

import argparse
import json
import os
import secrets
import sys
import time
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.e2e_eval.config import IMAGE, write_json

TEST = "agent-survives-nonzero-worker-exit-v1"
VICTIM = 7
SURVIVORS = [r for r in range(16) if r != VICTIM]


def _retire_worker(store, identity, timeout=30):
    # Only POSIX interprets signal 0 as a non-destructive existence check.
    if os.name != "posix":
        raise RuntimeError("worker PID check requires POSIX")
    peer = json.loads(store.get(f"joined/{VICTIM}"))
    pid = peer["pid"]
    if (pid <= 1 or pid == identity["pid"]
            or any(identity[k] != peer[k] for k in ("node", "pid_namespace", "parent_pid"))):
        raise ValueError("rank 7 must be a distinct sibling in rank 0's PID namespace")
    os.kill(pid, 0)  # Check the peer exists while blocked on the handshake.
    store.set("retire", str(pid))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return pid
        time.sleep(0.1)
    raise TimeoutError("rank 7 was not reaped by its torchrun agent")


def _worker(rank, store, output, identity):
    store.set(f"joined/{rank}", json.dumps(identity))
    if rank == VICTIM:
        if int(store.get("retire")) != identity["pid"]:
            raise ValueError("unexpected PID in rank 7 handshake")
        os._exit(0)  # Matches SOFT's scheduled worker exit under torchrun.

    if rank == 0:
        if output.exists():
            raise FileExistsError(output)
        store.wait([f"joined/{r}" for r in range(16)])
        pid = _retire_worker(store, identity)
        store.set("challenge", secrets.token_hex(16))

    # Every reply must include a token generated only after PID disappearance.
    token = store.get("challenge")
    store.set(f"reply/{rank}", token + str(rank).encode())
    if rank == 0:
        store.wait([f"reply/{r}" for r in SURVIVORS])
        for peer in SURVIVORS:
            if store.get(f"reply/{peer}") != token + str(peer).encode():
                raise ValueError(f"invalid post-exit reply from rank {peer}")
        write_json(output, dict(status="ok", test=TEST, image=IMAGE, agents=2, workers_per_agent=8,
                                excluded_rank=VICTIM, survivors=SURVIVORS, store_roundtrip=True,
                                excluded_pid=pid, pid_gone=True, coordinator=identity), fsync=True)
        store.set("done", token)
    elif store.get("done") != token:
        raise ValueError("unexpected coordinator response")


def main() -> None:
    """Join the existing agent store as a client, without opening a process group."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    env = os.environ
    rank = int(env["RANK"])
    if (sys.platform != "linux" or env.get("TORCHELASTIC_USE_AGENT_STORE", "").lower() != "true"
            or env.get("LAUNCH_BACKEND") != "torchrun" or env.get("TORCHELASTIC_RESTART_COUNT") != "0"
            or (env["GROUP_WORLD_SIZE"], env["LOCAL_WORLD_SIZE"], env["WORLD_SIZE"]) != ("2", "8", "16")
            or not 0 <= rank < 16 or divmod(rank, 8) != (int(env["GROUP_RANK"]), int(env["LOCAL_RANK"]))):
        raise ValueError("expected two static Linux torchrun agents with eight workers each")
    from torch.distributed import PrefixStore, TCPStore

    store = TCPStore(env["MASTER_ADDR"], int(env["MASTER_PORT"]), world_size=None,
                     is_master=False, timeout=timedelta(seconds=120))
    identity = dict(pid=os.getpid(), parent_pid=os.getppid(), pid_namespace=os.stat("/proc/self/ns/pid").st_ino,
                    node=env.get("SLURMD_NODENAME", os.uname().nodename))
    _worker(rank, PrefixStore(TEST, store), args.output, identity)


if __name__ == "__main__":
    main()
