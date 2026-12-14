"""Bind the shared iter-2 snapshot to its producing run and committed inputs."""

from config import digest, read_json, snapshot_dir, validate_spec
from nfs import publish_marker, wait_file, wait_files


def training_contract(spec):
    return {k: v for k, v in spec["contract"].items() if k not in ("steady_window", "fault_trace_hash")}


def prefix(events, gbs):
    samples = {}
    for event in events:
        if event["attempt"] == 0 and event["event"] == "commit" and event["iteration"] in (1, 2):
            for index, tokens, content in event["samples"]:
                if index in samples:
                    raise ValueError("duplicate warmup sample")
                samples[index] = (tokens, content)
    if set(samples) != set(range(2 * gbs)):
        raise ValueError("incomplete warmup sample evidence")
    return digest([samples[i] for i in range(2 * gbs)])


def inventory(root, model, *, readonly=True):
    path = root / "latest_checkpointed_iteration.txt"
    if not wait_file(path, timeout=5, readonly=readonly):
        raise FileNotFoundError(path)
    tracker = path.read_text().strip()
    try:
        latest = int(tracker)
    except ValueError as error:
        raise ValueError(f"invalid checkpoint tracker: {tracker!r}") from error
    if latest < 2:
        raise ValueError(f"checkpoint tracker has not reached iteration 2: {latest}")
    expected = {
        root / "iter_0000002" / f"mp_rank_{tp:02d}_{pp:03d}" / "model_optim_rng.pt"
        for tp in range(model["tp"])
        for pp in range(model["pp"])
    }
    if not wait_files(expected, timeout=3, readonly=readonly):
        raise ValueError("missing TP/PP model, optimizer and RNG shards")
    files = sorted((root / "iter_0000002").rglob("*.pt"))
    if set(files) != expected or any(not p.is_file() or p.stat().st_size <= 0 for p in files):
        raise ValueError("incomplete TP/PP model, optimizer and RNG shards")
    return digest([(str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns) for p in files])


def publish_snapshot(spec, measured, events):
    root = snapshot_dir(spec)
    receipt = dict(
        iteration=2,
        producer=spec["config_id"],
        inventory=inventory(root, spec["model"], readonly=False),
        workload=digest(training_contract(spec)),
        prefix=prefix(events, spec["gbs"]),
        input_sha256=measured["evidence_identity"]["input_sha256"],
        effective_model=measured["evidence_identity"]["effective_model"],
        save_s=measured["stages"][0]["save_s"],
    )
    file = root / "snapshot.json"
    if file.exists() and read_json(file) != receipt:
        raise ValueError("shared checkpoint receipt changed")
    if not file.exists():
        publish_marker(file, receipt)
    return receipt


def producer_receipt(spec):
    root = snapshot_dir(spec)
    if not wait_files([root / "snapshot.json", root.parent / "measurements/measurements.json"],
                      timeout=5, readonly=True):
        raise FileNotFoundError(f"missing producer records in {root}")
    receipt = read_json(root / "snapshot.json")
    producer = read_json(root.parent / "spec.json")
    validate_spec(producer)
    measured = read_json(root.parent / "measurements/measurements.json")
    if (
        measured.get("status") != "ok"
        or measured.get("snapshot") != receipt
        or producer["method"] != "ckpt_restart"
        or producer["case_id"] != "no_fault"
        or receipt["producer"] != producer["config_id"]
        or receipt["iteration"] != 2
        or receipt["workload"] != digest(training_contract(spec))
        or receipt["inventory"] != inventory(root, spec["model"])
    ):
        raise ValueError("shared iter-2 snapshot is incomplete or differs from the workload")
    return receipt


def verify_snapshot(spec, run):
    from parse_logs import read_events

    receipt = producer_receipt(spec)
    identity = read_json(run / "evidence.json")
    events, issues = read_events(run)
    if (
        issues
        or receipt["prefix"] != prefix(events, spec["gbs"])
        or any(receipt[k] != identity[k] for k in ("input_sha256", "effective_model"))
    ):
        raise ValueError("checkpoint source or warmup differs from consumer")
    return receipt


def check_receipt(spec, run, attempt):
    root = snapshot_dir(spec)
    path = run / "attempts" / str(attempt) / "snapshot.json"
    if not wait_file(path, timeout=5, readonly=True):
        raise FileNotFoundError(path)
    receipt = read_json(path)
    if (
        receipt != read_json(root / "snapshot.json")
        or receipt["iteration"] != 2
        or receipt["workload"] != digest(training_contract(spec))
    ):
        raise ValueError("restart source differs from published iter-2 snapshot")
