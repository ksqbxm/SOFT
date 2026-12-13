"""Hold the kernel-assigned TCPStore listener across static torchrun startup."""
import os
import sys
import time
from pathlib import Path

if __package__:
    from .config import read_json, write_json
else:
    from config import read_json, write_json


def agent_command(executable, endpoint, host, nodes, rank, training):
    return [executable, str(Path(__file__).resolve()), str(endpoint),
            "--nnodes", str(nodes), "--nproc-per-node", "8", "--node-rank", str(rank),
            "--master-addr", host, "--master-port", "0", "--max-restarts", "0", *training]


def wait_endpoint(path, host, nodes, timeout=600):
    deadline = time.monotonic() + timeout
    while True:
        try:
            info = read_json(path)
        except FileNotFoundError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"waiting for TCPStore at {path}")
            time.sleep(0.1)
            continue
        if (info["host"] != host or info["nodes"] != nodes or not 0 < info["port"] <= 65535):
            raise ValueError(f"invalid TCPStore endpoint at {path}")
        return info["port"]


def launch(path, argv):
    from torch.distributed import TCPStore
    from torch.distributed.run import main

    os.environ["LAUNCH_BACKEND"] = "torchrun"
    host = argv[argv.index("--master-addr") + 1]
    nodes = int(argv[argv.index("--nnodes") + 1])
    rank = int(argv[argv.index("--node-rank") + 1])
    index = argv.index("--master-port") + 1
    if argv[index] != "0":
        raise ValueError("only kernel-assigned rendezvous ports are supported")
    if rank == 0:
        if path.exists():
            raise FileExistsError(path)
        # The static agent opens a multi-tenant store in THIS process. Keep
        # the original server alive. An uncounted owner must not count as a node.
        owner = TCPStore(host, 0, world_size=None, is_master=True,
                         wait_for_workers=False, multi_tenant=True)
        port = owner.port
        write_json(path, dict(host=host, nodes=nodes, port=port), fsync=True)
        print(f"TCPStore listening at {host}:{port}", flush=True)
    else:
        port = wait_endpoint(path, host, nodes)
    argv[index] = str(port)
    # exec or a subprocess here would discard the listener or bind it twice.
    main(argv)


if __name__ == "__main__":
    launch(Path(sys.argv[1]), sys.argv[2:])
