"""Hold the kernel-assigned TCPStore listener across static torchrun startup."""
import errno
import hashlib
import os
import socket
import sys
import time
from datetime import timedelta
from pathlib import Path

if __package__:
    from .nfs import publish_marker
else:
    from nfs import publish_marker


def agent_command(executable, endpoint, host, nodes, rank, training):
    return [executable, str(Path(__file__).resolve()), str(endpoint),
            "--nnodes", str(nodes), "--nproc-per-node", "8", "--node-rank", str(rank),
            "--master-addr", host, "--master-port", "0", "--max-restarts", "0", *training]


def _channel(path, host, nodes):
    # Only hash the unique launch argument. Never resolve or look up a shared
    # filename to discover the store. The same arguments reach all agents.
    token = hashlib.sha256(f"{path}\0{host}\0{nodes}".encode()).hexdigest()
    ports = [15000 + int(token[i:i+8], 16) % 16000 for i in range(0, 32, 8)]
    return token, ports


def _listener(host, ports, store_port):
    for port in ports:
        if port == store_port:
            continue
        try:
            return socket.create_server((host, port), backlog=128)
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            print(f"TCP bootstrap {host}:{port} busy, trying next candidate", flush=True)
    raise RuntimeError(f"TCP bootstrap ports exhausted on {host}: {ports}")


def _receive(host, token, ports, rank, timeout):
    start = time.monotonic()
    deadline = start + timeout
    while time.monotonic() < deadline:
        for candidate in ports:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            try:
                with socket.create_connection((host, candidate), timeout=min(.25, left)) as conn:
                    # Only answer a banner identifying this exact launch.
                    with conn.makefile("rb") as stream:
                        banner = stream.readline(128).split()
                    if len(banner) != 2 or banner[0] != token.encode():
                        continue
                    port = int(banner[1])
                    elapsed = time.monotonic() - start
                    if 0 < port <= 65535 and elapsed <= timeout:
                        conn.sendall(f"{token} {rank} {elapsed}\n".encode())
                        print(f"node={rank} received TCPStore {host}:{port} in {elapsed:.3f}s", flush=True)
                        return port
            except (OSError, ValueError):
                continue
        time.sleep(.05)
    raise TimeoutError(f"TCP bootstrap node={rank} host={host} candidates={ports} timeout={timeout}s")


def _announce(host, token, ports, nodes, port, timeout, *, started=None):
    start = time.monotonic() if started is None else started
    received = {"0": time.monotonic() - start}
    info = dict(transport="tcp", host=host, nodes=nodes, port=port, received_s=received, all_ack_s=received["0"])
    if nodes == 1:
        return info
    with _listener(host, ports, port) as server:
        info["bootstrap_port"] = server.getsockname()[1]
        while len(received) < nodes:
            remaining = timeout - (time.monotonic() - start)
            if remaining <= 0:
                break
            server.settimeout(remaining)
            try:
                conn, _ = server.accept()
            except socket.timeout:
                break
            with conn:
                conn.settimeout(min(1., remaining))
                try:
                    conn.sendall(f"{token} {port}\n".encode())
                    with conn.makefile("rb") as stream:
                        launch, rank, elapsed = stream.readline(128).split()
                    rank, elapsed = int(rank), float(elapsed)
                except (ValueError, OSError):
                    continue
                if launch == token.encode() and 0 < rank < nodes and 0 <= elapsed <= timeout:
                    received[str(rank)] = elapsed
        info["all_ack_s"] = time.monotonic() - start
        missing = [i for i in range(nodes) if str(i) not in received]
        if missing or info["all_ack_s"] > timeout:
            raise TimeoutError(f"TCP bootstrap host={host} missing={missing} timeout={timeout}s receipt={info}")
    return info


def check_exchange(info: dict, nodes: int, timeout: float) -> None:
    """Require all agent-local receive times and the publisher's full ACK round within budget."""
    received = info.get("received_s", {})
    if (info.get("transport") != "tcp" or info["nodes"] != nodes or not 0 < info["port"] <= 65535
            or set(received) != {str(i) for i in range(nodes)}
            or not 0 <= info["all_ack_s"] <= timeout or not all(0 <= t <= timeout for t in received.values())):
        raise ValueError(f"TCPStore exchange failed: expected {nodes} nodes within {timeout}s, got {info}")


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
    timeout = float(os.environ.get("SOFT_EXCHANGE_TIMEOUT_S", "60"))
    token, ports = _channel(path, host, nodes)
    if rank == 0:
        started = time.monotonic()
        # The static agent opens a multi-tenant store in THIS process. Keep
        # the original server alive. An uncounted owner must not count as a node.
        owner = TCPStore(host, 0, world_size=None, is_master=True,
                         wait_for_workers=False, multi_tenant=True, timeout=timedelta(seconds=timeout))
        port = owner.port
        print(f"TCPStore listening at {host}:{port}, expecting {nodes} agents", flush=True)
        info = dict(transport="tcp", host=host, nodes=nodes, port=port, status="failed")
        try:
            info = _announce(host, token, ports, nodes, port, timeout, started=started)
            check_exchange(info, nodes, timeout)
        finally:
            # Audit and release evidence only, even when a peer timed out.
            if path.exists():
                raise FileExistsError(path)
            publish_marker(path, info)
        print(f"TCPStore all nodes confirmed: {info}", flush=True)
    else:
        port = _receive(host, token, ports, rank, timeout)
    argv[index] = str(port)
    # exec or a subprocess here would discard the listener or bind it twice.
    main(argv)


if __name__ == "__main__":
    launch(Path(sys.argv[1]), sys.argv[2:])
