"""Bounded handoff of SOFT markers on shared NFSv3 output directories."""

import os
import sys
import tempfile
import threading
import time
from pathlib import Path

if __package__:
    from .config import write_json
else:
    from config import write_json


def refresh_directory(directory: Path) -> None:
    """Change the parent mtime without touching any existing file."""
    try:
        with tempfile.NamedTemporaryFile(prefix=".soft-nfs-", dir=directory):
            pass
    except OSError as exc:
        # A read-only export cannot be forced. Keep the bounded read retries.
        print(f"NFS directory refresh failed for {directory}: {exc}", file=sys.stderr, flush=True)


def publish_marker(path: Path, data: dict) -> None:
    """Publish durably, then signal across an NFSv3 one-second mtime boundary."""
    write_json(path, data, fsync=True)
    # Do not block a measured step or teardown. Readers also refresh locally
    # if the writer is killed or exits before this callback runs.
    timer = threading.Timer(1.2, refresh_directory, args=(path.parent,))
    timer.daemon = True
    timer.start()


def wait_files(paths, timeout: float = 30, *, readonly: bool = False) -> bool:
    """Wait for a set with one deadline and at most one nudge per directory per retry."""
    missing = {Path(p) for p in paths if not Path(p).is_file()}
    if not missing:
        return True
    start = time.monotonic()
    notified = False
    while True:
        elapsed = time.monotonic() - start
        if elapsed >= 2 and not notified:
            print(f"NFS visibility delay {elapsed:.2f}s, readonly={readonly}: {sorted(missing)}",
                  file=sys.stderr, flush=True)
            notified = True
        for directory in {p.parent for p in missing}:
            if elapsed >= 2 and not readonly:
                refresh_directory(directory)
            try:
                os.listdir(directory)
            except FileNotFoundError:
                pass
        missing = {p for p in missing if not p.is_file()}
        if not missing:
            return True
        if elapsed >= timeout:
            print(f"NFS timeout after {elapsed:.2f}s: {sorted(missing)}", file=sys.stderr, flush=True)
            return False
        time.sleep(min(.1, timeout - elapsed))


def wait_file(path: Path, timeout: float = 30, *, readonly: bool = False) -> bool:
    """Wait for a single published marker outside the measured training step."""
    return wait_files([path], timeout, readonly=readonly)
