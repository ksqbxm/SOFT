"""Generate or verify the frozen physical fault traces shared by four systems."""

import argparse
import hashlib
import json
from pathlib import Path

WORLD, GPUS_PER_NODE = 256, 8
NAMES = ("A-11", "A-22", "A-33", "B-11", "B-22", "B-33", "A-11-short")
FROZEN = Path(__file__).resolve().parent


def generate(name: str) -> dict:
    """Draw victims without replacement, independent of the step offsets."""
    import numpy as np

    if name not in NAMES:
        raise ValueError(f"unknown fault sequence: {name}")
    family, seed_text, *short = name.split("-")
    seed = int(seed_text)
    victims = np.random.Generator(np.random.PCG64(seed))
    offsets = np.random.Generator(np.random.PCG64([seed, 1]))
    node_events = set()
    if family == "B":
        timing = np.random.Generator(np.random.PCG64([seed, 2]))
        node_events = set(timing.choice(18, size=2, replace=False))

    nodes = [list(range(i, i + GPUS_PER_NODE)) for i in range(0, WORLD, GPUS_PER_NODE)]
    alive = set(range(WORLD))
    events = []
    for index in range(4 if short else 18 if family == "B" else 32):
        if index in node_events:
            intact = [node for node in nodes if alive.issuperset(node)]
            failed = intact[victims.integers(len(intact))]
        else:
            failed = [sorted(alive)[victims.integers(len(alive))]]
        alive.difference_update(failed)
        lost = WORLD - len(alive)
        events.append(dict(
            fault_index=index + 1,
            kind="node_failure" if index in node_events else "single_gpu",
            failed_ranks=failed,
            positions=[dict(node_index=r // GPUS_PER_NODE, local_gpu=r % GPUS_PER_NODE) for r in failed],
            offset=float(offsets.random()),
            cumulative_lost=lost,
            lost_fraction=lost / WORLD,
        ))
    return dict(schema_version=1, sequence_id=name, seed=seed, rng="PCG64", world_size=WORLD,
                gpus_per_node=GPUS_PER_NODE, repair=False, events=events)


def _manifest(root: Path) -> dict:
    return {name: digest for digest, name in (
        line.split() for line in (root / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    )}


def read_sequence(path: Path) -> dict:
    """Check a trace against the repository's frozen manifest before use."""
    path = Path(path)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != _manifest(FROZEN).get(path.name):
        raise ValueError(f"unknown or altered fault sequence: {path}")
    return json.loads(raw)


def check(root: Path) -> None:
    """Check all seven traces using only the Python standard library."""
    if _manifest(root) != _manifest(FROZEN):
        raise ValueError(f"unexpected SHA256SUMS in {root}")
    for name in NAMES:
        data = read_sequence(root / f"{name}.json")
        print(name, "OK", len(data["events"]), "events,", data["events"][-1]["cumulative_lost"], "lost")


def write_sequences(root: Path) -> None:
    """Generate a new set of traces without overwriting an existing directory."""
    root.mkdir(parents=True, exist_ok=False)
    sums = []
    for name in NAMES:
        path = root / f"{name}.json"
        raw = (json.dumps(generate(name), indent=2, allow_nan=False) + "\n").encode("utf-8")
        path.write_bytes(raw)
        sums.append(f"{hashlib.sha256(raw).hexdigest()}  {path.name}\n")
    (root / "SHA256SUMS").write_bytes("".join(sums).encode("ascii"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", type=Path, help="directory containing frozen traces and SHA256SUMS")
    mode.add_argument("--output", type=Path, help="fresh directory for regenerated traces and SHA256SUMS")
    args = parser.parse_args()
    if args.output:
        write_sequences(args.output)
    check(args.output or args.check)
