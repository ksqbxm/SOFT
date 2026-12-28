"""CPU-only reduction of no-overlap DP synchronization evidence for t0 and T4."""

import math
import re
import statistics

_STEPS = range(1, 21)
_WINDOW = range(4, 21)


def _contract(world, model="14b", tp=4, pp=8):
    if __package__:
        from .config import MISTRAL, mistral_shape, vocabulary
    else:
        from config import MISTRAL, mistral_shape, vocabulary
    if model in MISTRAL:
        mistral_shape(model, world, tp, pp)
    elif (model not in ("8b", "14b", "32b") or (tp, pp) != (4, 8)):
        raise ValueError("unexpected model or topology")
    if world not in (64, 128, 256):
        raise ValueError("invalid t0 world size")
    dp = world // (tp * pp)
    return dict(schema=f"soft-dp{dp}-v1", tp=tp, pp=pp, dp=dp, gbs=4 * world, padded_vocab_size=vocabulary(model))


def _reduce(samples, sizes, bandwidth, *, dp=None):
    world = len(sizes)
    if dp is None:
        dp = _contract(world)["dp"]
    if dp < 2 or world % dp or any(type(n) is not int or n <= 0 for n in sizes):
        raise ValueError("invalid DP gradient byte counts")
    if [row["iteration"] for row in samples] != list(_STEPS):
        raise ValueError("DP evidence must cover steps 1..20")
    for row in samples:
        ready, done = row["ready_s"], row["done_s"]
        if (not 0 <= ready < done or not math.isfinite(done)
                or row["exposed_s"] != done - ready
                or any(row[key] not in range(world) for key in ("ready_rank", "done_rank"))):
            raise ValueError(f"invalid DP exposure at step {row['iteration']}")
    size = max(sizes)
    traffic = size * 2 * (dp - 1) / dp
    observed = statistics.median(row["exposed_s"] for row in samples if row["iteration"] in _WINDOW)
    result = dict(dp=dp, max_grad_bytes=size, mean_grad_bytes=statistics.mean(sizes),
                  max_grad_ranks=[r for r, n in enumerate(sizes) if n == size], grad_bytes_by_rank=sizes,
                  window=list(_WINDOW), samples=samples, exposed_s=observed)
    if bandwidth is None:
        bandwidth = traffic / observed
    else:
        if not math.isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError("invalid t0 DP bandwidth")
        predicted = traffic / bandwidth
        result.update(predicted_s=predicted, relative_error=(predicted - observed) / observed)
    result["bandwidth_bytes_per_s"] = bandwidth
    return result


def exposure(commits, world, bandwidth=None, *, dp=None):
    """Subtract the last ready from the last done, using local offsets from step start."""
    samples, sizes = [], None
    for i in _STEPS:
        ranks = commits.get(i, {})
        if set(ranks) != set(range(world)):
            raise ValueError(f"incomplete DP rank evidence at step {i}")
        rows = [ranks[r].get("dp_sync") for r in range(world)]
        for rank, row in enumerate(rows):
            if (not row or not 0 <= row["ready_s"] <= row["done_s"]
                    or not math.isfinite(row["done_s"])):
                raise ValueError(f"invalid DP evidence at step {i} rank {rank}")
        current = [row["grad_bytes"] for row in rows]
        if sizes is not None and current != sizes:
            raise ValueError(f"DP gradient bytes changed at step {i}")
        sizes = current
        ready_rank = max(range(world), key=lambda r: rows[r]["ready_s"])
        done_rank = max(range(world), key=lambda r: rows[r]["done_s"])
        ready, done = rows[ready_rank]["ready_s"], rows[done_rank]["done_s"]
        samples.append(dict(iteration=i, ready_rank=ready_rank, done_rank=done_rank,
                            ready_s=ready, done_s=done, exposed_s=done - ready))
    return _reduce(samples, sizes, bandwidth, dp=dp)


def validate_dp_sync(record, world=None, *, model="14b"):
    """Recompute bandwidth from all 20 step observations and the physical per-rank sizes."""
    for field, length in (("commit", 40), ("cache_sha256", 64), ("execution_contract_digest", 64)):
        if not re.fullmatch("[0-9a-f]{%d}" % length, str(record.get(field, ""))):
            raise ValueError(f"invalid DP {field}")
    if world is None:
        world = len(record.get("rank_mapping") or ())
    tp, pp = record.get("tp", 4), record.get("pp", 8)
    if (record.get("model", "14b") != model or len(record.get("grad_bytes_by_rank", ())) != world
            or any(record.get(k) != v for k, v in _contract(world, model, tp, pp).items())
            or record.get("rank_mapping") != [[r // (tp * pp), r // tp % pp, r % tp] for r in range(world)]):
        raise ValueError("wrong DP execution contract")
    try:
        expected = _reduce(record["samples"], record["grad_bytes_by_rank"], bandwidth=None, dp=record["dp"])
    except (TypeError, KeyError) as exc:
        raise ValueError("malformed DP evidence") from exc
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError("inconsistent DP calibration")
    return record


def calibrate_dp(commits, world, *, commit, cache_sha256, rank_mapping, execution_contract_digest, model="14b", tp=4, pp=8):
    """Fit the ring bandwidth on the heaviest card at the measured world size."""
    record = dict(_contract(world, model, tp, pp), commit=commit, cache_sha256=cache_sha256, rank_mapping=rank_mapping,
                  execution_contract_digest=execution_contract_digest)
    record.update(exposure(commits, world, dp=record["dp"]))
    if model != "14b":
        record["model"] = model
    return validate_dp_sync(record, world, model=model)


def calibrate_dp8(commits, **kwargs):
    """Preserve the original 256-card entry point."""
    return calibrate_dp(commits, 256, **kwargs)
