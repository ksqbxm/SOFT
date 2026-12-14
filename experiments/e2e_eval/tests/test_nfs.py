"""Exercise stale negative dentries without Slurm or a mounted NFS server."""

from pathlib import Path
from types import SimpleNamespace

from experiments.e2e_eval import nfs
from experiments.e2e_eval.config import read_json


def fake_time(monkeypatch):
    now = [0.]
    monkeypatch.setattr(nfs, "time", SimpleNamespace(
        monotonic=lambda: now[0], sleep=lambda delay: now.__setitem__(0, now[0] + delay)))
    return now


def test_publish_durable_before_delayed_directory_pulse(tmp_path, monkeypatch):
    path = tmp_path / "ready.json"
    timers, synced = [], []
    monkeypatch.setattr(nfs.os, "fsync", synced.append)

    def timer(delay, fn, args):
        assert synced and read_json(path) == {"iteration": 5}
        assert delay > 1.1 and args == (tmp_path,)
        return SimpleNamespace(start=lambda: timers.append((fn, args)))

    monkeypatch.setattr(nfs, "threading", SimpleNamespace(Timer=timer))
    nfs.publish_marker(path, {"iteration": 5})
    fn, args = timers.pop()
    fn(*args)
    assert list(tmp_path.iterdir()) == [path]


def test_every_delayed_retry_invalidates_once_per_directory(tmp_path, monkeypatch):
    now = fake_time(monkeypatch)
    paths = [tmp_path / f"node-{i}.cleanup.json" for i in range(2)]
    for path in paths:
        path.write_text("published")
    created = []
    original = nfs.tempfile.NamedTemporaryFile

    def new_file(**kw):
        assert now[0] >= 2 and kw["dir"] == tmp_path
        tmp = original(**kw)
        created.append(tmp.name)
        return tmp

    monkeypatch.setattr(nfs.tempfile, "NamedTemporaryFile", new_file)
    visible = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda p: (len(created) >= 3 or p not in paths) and visible(p))
    assert nfs.wait_files(paths, timeout=4)
    assert len(set(created)) == len(created) == 3
    assert set(tmp_path.iterdir()) == set(paths)
    assert nfs.wait_file(paths[0], timeout=0)


def test_readonly_source_times_out_without_touching_it(tmp_path, monkeypatch, capsys):
    now = fake_time(monkeypatch)
    monkeypatch.setattr(nfs, "refresh_directory", lambda _: (_ for _ in ()).throw(AssertionError()))
    assert not nfs.wait_file(tmp_path / "not-ready", timeout=3, readonly=True)
    assert now[0] == 3 and not list(tmp_path.iterdir())
    err = capsys.readouterr().err
    assert "NFS timeout" in err and "not-ready" in err
