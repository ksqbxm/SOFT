"""Local TCPStore and node-exit checks. No Slurm or Docker daemon required."""
import functools
import socket
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import launcher
import store_launch
from config import read_json, write_json


def test_static_agent_shares_live_listener_and_releases_it(tmp_path, monkeypatch):
    import torch.distributed as dist
    import torch.distributed.run as run
    from torch.distributed.elastic.rendezvous import \
        static_tcp_rendezvous as static

    # Some Windows CPU builds lack libuv. Use the real socket backend there.
    if sys.platform == "win32":
        factory = functools.partial(dist.TCPStore, use_libuv=False)
        monkeypatch.setattr(static, "TCPStore", factory)
        monkeypatch.setattr(dist, "TCPStore", factory)
    host = "127.0.0.1"
    paths = [tmp_path / f"{i}.json" for i in range(2)]
    ports = []

    def start(i):
        cmd = store_launch.agent_command("python", paths[i], host, 1, 0, ["worker.py"])
        store_launch.launch(paths[i], cmd[3:])

    def agent(args):
        i = len(ports)
        port = int(args[args.index("--master-port")+1])
        assert port == store_launch.wait_endpoint(paths[i], host, 1, timeout=0)
        # Another process can already connect before the static agent starts.
        client = dist.TCPStore(host, port, is_master=False)
        client.set("job/key", str(i))
        handler = static.StaticTCPRendezvous(host, port, 0, 1, "job", 5)
        info = handler.next_rendezvous()
        assert info.store.get("key") == str(i).encode()
        assert info.bootstrap_store_info.master_port == port
        ports.append(port)
        if i == 0:
            start(1)
            assert info.store.get("key") == b"0"

    monkeypatch.setattr(run, "main", agent)
    start(0)
    assert len(set(ports)) == 2
    for port in ports:
        with pytest.raises(ConnectionRefusedError):
            socket.create_connection((host, port), timeout=6)
    with pytest.raises(FileExistsError):
        start(0)


def test_endpoint_requires_matching_launch(tmp_path):
    path = tmp_path / "endpoint.json"
    with pytest.raises(TimeoutError):
        store_launch.wait_endpoint(path, "host0", 4, timeout=0)
    for host, nodes, port in [("host1", 4, 40234), ("host0", 2, 40234), ("host0", 4, 0)]:
        write_json(path, dict(host=host, nodes=nodes, port=port))
        with pytest.raises(ValueError):
            store_launch.wait_endpoint(path, "host0", 4, timeout=0)


def test_exit_gate_requires_all_nodes_and_actual_port(tmp_path, monkeypatch):
    endpoint = tmp_path / "rendezvous.json"
    cids = [tmp_path / f"node-{i}.cid" for i in range(2)]
    write_json(endpoint, dict(port=40234))
    first, second = [cid.with_suffix(".cleanup.json") for cid in cids]
    write_json(first, dict(exited=True, port=40234, released=True))
    clock = iter([0, 16])
    with monkeypatch.context() as patch:
        patch.setattr(launcher.time, "monotonic", lambda: next(clock))
        with pytest.raises(launcher.CleanupError, match="missing"):
            launcher.verify_cleanup(cids, endpoint, True)
    write_json(second, dict(exited=True))
    launcher.verify_cleanup(cids, endpoint, True)
    for exited, port, released in [(False, 40234, True), (True, 40300, True), (True, 40234, False)]:
        write_json(first, dict(exited=exited, port=port, released=released))
        with pytest.raises(launcher.CleanupError):
            launcher.verify_cleanup(cids, endpoint, True)


def test_node_cleanup_only_stops_its_label_and_checks_listener(tmp_path, monkeypatch):
    cid = tmp_path / "node-0.cid"
    endpoint = tmp_path / "rendezvous.json"
    write_json(endpoint, dict(port=43210))
    seen = []
    listing = iter(["only-our-id", ""])
    command = ["docker", "run", "--rm", "image"]
    monkeypatch.setattr(launcher.signal, "signal", lambda *args: None)
    monkeypatch.setattr(launcher.subprocess, "call", lambda *a, **kw: 0)
    monkeypatch.setattr(launcher.subprocess, "run", lambda argv, **kw: seen.append(argv))

    def query(argv, **kw):
        assert argv[-1] == "label=" + command[command.index("--label")+1]
        return next(listing)

    monkeypatch.setattr(launcher.subprocess, "check_output", query)
    monkeypatch.setattr(launcher, "port_listening", lambda p: p == 43210)
    with pytest.raises(launcher.CleanupError, match="still listening"):
        launcher.run_owned_container(command, cid, endpoint)
    assert seen == [["docker", "stop", "-t", "10", "only-our-id"]]
    assert read_json(cid.with_suffix(".cleanup.json"))["released"] is False


def test_listeners_ignore_time_wait_and_include_ipv6(monkeypatch):
    monkeypatch.setattr(Path, "exists", lambda path: True)
    monkeypatch.setattr(Path, "read_text", lambda p: "header\n" + (
        "0: 0000:AB12 0000:0000 0A\n" if p.name == "tcp6" else "1: 0000:AB11 0000:0000 06\n"))
    assert launcher.port_listening(0xAB12)
    assert not launcher.port_listening(0xAB11)
