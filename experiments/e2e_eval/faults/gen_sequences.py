"""Generate or verify the frozen v2 fault streams and legacy physical traces shared by four systems."""

import argparse
import hashlib
import json
from pathlib import Path

WORLD, GPUS_PER_NODE = 256, 8
NAMES = ("A-11", "A-22", "A-33", "B-11", "B-22", "B-33", "A-11-short")
FROZEN = Path(__file__).resolve().parent
V2 = FROZEN / "v2"
# world size, seed, single GPU count, node count
STREAMS = {
    "A-11": (256, 11, 32, 0),
    "A-22": (256, 22, 32, 0),
    "A-33": (256, 33, 32, 0),
    "B-11": (256, 11, 16, 2),
    "A-11-w64": (64, 11, 8, 0),
    "B-11-w64": (64, 11, 4, 1),
    "A-11-w128": (128, 11, 16, 0),
    "B-11-w128": (128, 11, 8, 1),
    "A-11-short": (256, 11, 4, 0),
    "smoke": (16, 33, 2, 0),
}


BURSTS = {64: "S8", 128: "S16", 256: "S32"}
BURST_SHA256 = "bf979c56c70a57901f44a4284173369f3a4de90086f9146075d28984e05bfa39"
BURST_V3_SHA256 = "950458fe107e4dd042fd9561421a8767c1956a66698a703bcddc53f41d5061e4"
BURST_NAMES = ("S1", "S2", "S4", "S8", "S16", "S32")


BURST_V4_SHA256 = "40296e4206ee42e3209c67ccff5756e9e9a2b5afc1e6d43e5b55dcbac0a71439"


def _burst_contract(grid: bool, mistral=False) -> dict:
    if mistral:
        raw = (FROZEN / "burst_v4.json").read_bytes()
        if not grid or hashlib.sha256(raw).hexdigest() != BURST_V4_SHA256:
            raise ValueError("wrong Mistral burst contract")
        return json.loads(raw)
    raw = (FROZEN / ("burst_v3.json" if grid else "burst_v2.json")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != (BURST_V3_SHA256 if grid else BURST_SHA256):
        raise ValueError("changed burst contract")
    return json.loads(raw)


def burst_cases(world: int) -> dict:
    """Return the frozen one-event cases for this scale."""
    return _burst_contract(True)["scales"].get(str(world), {}).get("cases", {})


def burst_trace(world: int, model: str, case: str | None = None) -> dict:
    """Load a single synchronized physical loss. No case keeps the original 12.5% contract."""
    mistral = model in ("m7b", "m12b", "m24b")
    doc = _burst_contract(case is not None, mistral)
    if mistral and doc["model_specs"][model]["world_size"] != world:
        raise ValueError("wrong Mistral scale")
    if world not in BURSTS or model not in doc["models"]:
        raise ValueError("unknown burst scale or model")
    config = doc["scales"][str(world)]
    if case is not None:
        if case not in config["cases"]:
            raise ValueError(f"invalid burst {case} at world size {world}")
        return dict(schema_version=4 if mistral else 3, sequence_id=case, world_size=world, model=model, burst_case=case,
                    mtti_s=config["mtti_s"], events=config["cases"][case])
    name, = config["cases"]
    if name != BURSTS[world]:
        raise ValueError("unexpected burst size")
    return dict(schema_version=3, sequence_id=name, world_size=world, model=model,
                mtti_s=config["mtti_s"], events=doc["cases"][name])


def registered_burst(record: dict) -> dict:
    """Bind overlapping case names to the exact frozen contract recorded by T3."""
    sha = record.get("sequence_sha256")
    if (sha == BURST_V4_SHA256) != (record["model"] in ("m7b", "m12b", "m24b")):
        raise ValueError("wrong model for frozen contract")
    if sha not in (BURST_SHA256, BURST_V3_SHA256, BURST_V4_SHA256):
        raise ValueError("wrong burst contract hash")
    case = record["sequence_id"] if sha in (BURST_V3_SHA256, BURST_V4_SHA256) else None
    trace = burst_trace(record["world_size"], record["model"], case)
    if record["sequence_id"] != trace["sequence_id"] or record["mtti_s"] != trace["mtti_s"]:
        raise ValueError("wrong burst case or MTTI")
    return trace


def generate_stream(name: str) -> dict:
    """Freeze one uniform draw and offset per event, independently of the layout."""
    import numpy as np

    world, seed, singles, nodes = STREAMS[name]
    count = singles + nodes
    choices = np.random.Generator(np.random.PCG64(seed))
    offsets = np.random.Generator(np.random.PCG64([seed, 1]))
    timing = np.random.Generator(np.random.PCG64([seed, 2]))
    node_events = set(timing.choice(count, size=nodes, replace=False))
    events = [dict(fault_index=i + 1, kind="node_failure" if i in node_events else "single_gpu",
                   u=float(choices.random()), offset=float(offsets.random())) for i in range(count)]
    return dict(schema_version=2, sequence_id=name, seed=seed, rng="PCG64", world_size=world,
                gpus_per_node=GPUS_PER_NODE, repair=False, events=events)


def map_fault(active_ranks, kind: str, u: float) -> list[int]:
    """Return the full physical target using the last committed training layout."""
    if not 0 <= u < 1:
        raise ValueError("invalid selection value")
    active = set(active_ranks)
    if kind == "single_gpu":
        candidates = sorted(active - {0})
    elif kind == "node_failure":
        candidates = sorted({r // 8 for r in active} - {0})
    else:
        raise ValueError("unknown fault kind")
    if not candidates:
        raise ValueError("no eligible fault target")
    selected = candidates[int(u * len(candidates))]
    if kind == "single_gpu":
        return [selected]
    return list(range(selected * 8, selected * 8 + 8))


def resolve_event(event: dict, active, alive, world_size: int, *, burst=False) -> dict:
    """Resolve a frozen draw or one physical burst against current training membership."""
    active, alive = set(active), set(alive)
    if not active <= alive <= set(range(world_size)) or world_size % GPUS_PER_NODE:
        raise ValueError("inconsistent physical membership")
    if burst:
        targets = event["target_ranks"]
        if active != set(range(world_size)) or [event] not in burst_cases(world_size).values():
            raise ValueError("burst requires the frozen targets and healthy initial membership")
    else:
        targets = map_fault(active, event["kind"], event["u"])
    failed = [r for r in targets if r in alive]
    lost = world_size - len(alive) + len(failed)
    return dict(event, target_ranks=targets, failed_ranks=failed,
                previously_failed_ranks=sorted(set(targets) - alive), active_count_before=len(active),
                positions=[dict(node_index=r // 8, local_gpu=r % 8) for r in failed],
                active_victims=sorted(active.intersection(failed)), idle_victims=sorted(set(failed) - active),
                cumulative_lost=lost, lost_fraction=lost / world_size)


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


def read_sequence(path: Path, *, v2: bool = False) -> dict:
    """Check a trace against the repository's frozen manifest before use."""
    path = Path(path)
    raw = path.read_bytes()
    root = V2 if v2 or path.parent.resolve() == V2 else FROZEN
    if hashlib.sha256(raw).hexdigest() != _manifest(root).get(path.name):
        raise ValueError(f"unknown or altered fault sequence: {path}")
    return json.loads(raw)


def check(root: Path, *, v2: bool = False) -> None:
    """Check a complete set of traces using only the Python standard library."""
    v2 = v2 or root.resolve() == V2
    if _manifest(root) != _manifest(V2 if v2 else FROZEN):
        raise ValueError(f"unexpected SHA256SUMS in {root}")
    for name in STREAMS if v2 else NAMES:
        data = read_sequence(root / f"{name}.json", v2=v2)
        print(name, "OK", len(data["events"]), "events")


def write_sequences(root: Path, *, v2: bool = False) -> None:
    """Generate a new set of traces without overwriting an existing directory."""
    root.mkdir(parents=True, exist_ok=False)
    sums = []
    for name in STREAMS if v2 else NAMES:
        path = root / f"{name}.json"
        data = generate_stream(name) if v2 else generate(name)
        raw = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8")
        path.write_bytes(raw)
        sums.append(f"{hashlib.sha256(raw).hexdigest()}  {path.name}\n")
    (root / "SHA256SUMS").write_bytes("".join(sums).encode("ascii"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", type=Path, help="directory containing frozen traces and SHA256SUMS")
    mode.add_argument("--output", type=Path, help="fresh directory for regenerated traces and SHA256SUMS")
    parser.add_argument("--v2", action="store_true", help="select layout-dependent streams")
    args = parser.parse_args()
    if args.output:
        write_sequences(args.output, v2=args.v2)
    check(args.output or args.check, v2=args.v2)
