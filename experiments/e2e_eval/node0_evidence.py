"""Validate the two-agent TCPStore check without importing any training libraries."""

from pathlib import Path

from .config import IMAGE, read_json


def checked_probe(path: Path | None) -> bool:
    """Accept a successful node-zero nonzero-worker exit test for this image."""
    if path is None:
        return False
    validate_receipt(read_json(path))
    return True


def validate_receipt(data: dict) -> None:
    """Reject partial worker evidence before publishing or accepting a receipt."""
    expected = dict(status="ok", test="agent-survives-nonzero-worker-exit-v1", image=IMAGE, agents=2,
                    workers_per_agent=8, excluded_rank=7, survivors=[i for i in range(16) if i != 7])
    if (any(data.get(k) != v for k, v in expected.items()) or data.get("store_roundtrip") is not True
            or data.get("pid_gone") is not True or type(data.get("excluded_pid")) is not int
            or data["excluded_pid"] <= 1 or data.get("cleanup_verified") is not True):
        raise ValueError("incompatible or failed node 0 verification")
