"""CPU-only one-fault projections from matched SOFT and native checkpoint runs."""

import hashlib
import json
import math
from statistics import median


def _period(available: float, step: float, save: float) -> tuple[int, float, float]:
    """Choose an integer period, averaging over the interrupted step's phase.

    A complete write cycle occupies k steps and one save. Uniform phase within
    the k training steps gives 0..k-1 discarded commits, independent of the
    interrupted step prefix. Expected write count includes fractional cycles.
    """
    periods = range(1, math.floor((available - save) / step) + 1)
    if not periods:
        raise ValueError("no complete checkpoint period fits")
    k = min(periods, key=lambda i: available * save / (i * step + save) + (i - 1) / 2 * step)
    return k, available * save / (k * step + save), (k - 1) / 2 * step


def _branch(row: dict, name: str, gbs: int, interval: float) -> dict:
    q0, post = row["q0"], row["q_post"]
    prefix, wall, samples = row["prefix_s"], row["r_wall_s"], row["g_rec"]
    after = row["aftershock_s"]
    save = row["save_s"] if name != "soft" else None
    positive = [q0, post, wall, *after] + ([save] if name != "soft" else [])
    if len(after) != 2 or not all(math.isfinite(x) and x > 0 for x in positive):
        raise ValueError("missing positive rates, wall, two aftershocks or checkpoint save")
    if not math.isfinite(prefix) or prefix < 0 or not 0 <= samples <= gbs:
        raise ValueError("invalid prefix or recovery credit")
    if prefix + wall + sum(after) > interval:
        raise ValueError("next fault overlaps measured recovery or aftershocks")
    base = max(0.0, wall - samples / post)
    extra = sum(max(0.0, duration - gbs / post) for duration in after)
    fixed = prefix + base + extra
    result = dict(q0=q0, q_post=post, prefix_s=prefix, r_eq_base_s=base, aftershock_excess_s=extra,
                  r_eq_s=base + extra, fixed_s=fixed, save_s=save)
    # Keep the measured restart rate in the raw calculation. For the paper's
    # capped view, hot replacement restores q0 and no branch gets a speed bonus.
    for key, rate in (("", post), ("display_", q0 if name == "hot" else min(post, q0))):
        step = gbs / rate
        k, write, rollback = _period(interval - fixed, step, save) if save else (None, 0.0, 0.0)
        remaining = interval - fixed - write - rollback
        loss = fixed + write + rollback + remaining * (1 - rate / q0)
        values = dict(period_steps=k, write_s=write, rollback_s=rollback, rollback_steps=rollback / step,
                      q_post_ratio=rate / q0, slowdown_s=remaining * (1 - rate / q0), loss_s=loss,
                      retention=1 - loss / interval, throughput=remaining * rate / interval)
        result.update({key + field: value for field, value in values.items()})
    return result


def simulate_pair(measured: dict, interval_s: float) -> dict:
    """Compute both ratios of absolute samples/s, retaining unavailable branches.

    Each branch needs q0, q_post (samples/s), prefix_s, r_wall_s through the
    first recovery commit, g_rec and the two raw aftershock_s durations.
    Both restart branches also need a measured synchronous save_s.
    """
    if (not math.isfinite(interval_s) or interval_s <= 0
            or not isinstance(measured["gbs"], int) or measured["gbs"] <= 0):
        raise ValueError("positive interval and integer GBS required")
    result = dict(interval_s=interval_s, gbs=measured["gbs"], unavailable={})
    for name in ("soft", "hot", "half"):
        try:
            result[name] = _branch(measured[name], name, measured["gbs"], interval_s)
        except (KeyError, TypeError, ValueError) as exc:
            result[name] = None
            result["unavailable"][name] = str(exc)
    for prefix in ("", "display_"):
        key = prefix + "throughput"
        result[prefix + "speedup"] = {
            name: result["soft"][key] / result[name][key] if result["soft"] and result[name] else None
            for name in ("hot", "half")
        }
    result["status"] = "unavailable" if result["unavailable"] else "ok"
    return result


def _digest(value: dict) -> str:
    canonical = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _mechanism(plan: dict) -> tuple[str, bool]:
    axis = plan["case"].split("-")[0]
    return ("dp" if axis == "alt" else axis, plan["default"]["dp"] != plan["dp"])


def _scenario(target: dict, anchors: dict, plans: dict, sources: dict, direction: int) -> dict:
    """Median corrections, or component extremes in opposite directions for SOFT and CKPT."""
    model, scale, axis = sources["model"], sources["scale"], sources["mechanism"]
    gbs, chosen = target["gbs"], target["default"]
    inputs = dict(gbs=gbs)
    for name in ("soft", "hot", "half"):
        def stat(keys, fn, *, rate=False):
            sign = direction if (name == "soft") == rate else -direction
            reduce = {0: median, -1: min, 1: max}[sign]
            return reduce(fn(anchors[k][name], plans[k]) for k in keys)

        q0 = target["Q0"] * stat(model, lambda r, p: r["q0"] / p["Q0"], rate=True)
        prefix = gbs / q0 * stat(scale, lambda r, p: r["prefix_s"] * r["q0"] / p["gbs"])
        if name == "soft":
            ratio = chosen["Q"] / target["Q0"] * stat(
                axis, lambda r, p: (r["q_post"] / r["q0"]) / (p["default"]["Q"] / p["Q0"]), rate=True)
            # Split R into the transfer term and the residual (including any overlap).
            planned = chosen["R_components"]["transfer_s"]
            transfer = planned * stat(
                axis, lambda r, p: r["transfer_s"] / p["default"]["R_components"]["transfer_s"])
            other = (chosen["R"] - planned) * stat(
                axis, lambda r, p: (r["r_wall_s"] - p["gbs"] / r["q_post"] - r["transfer_s"])
                / (p["default"]["R"] - p["default"]["R_components"]["transfer_s"]))
            components = dict(transfer_s=transfer)
            excess = transfer + other
        else:
            ratio = stat(scale, lambda r, p: r["q_post"] / r["q0"], rate=True)
            load = stat(model, lambda r, p: r["load_s"])
            other = stat(scale, lambda r, p: r["r_wall_s"] - p["gbs"] / r["q_post"] - r["load_s"])
            components = dict(load_s=load, save_s=stat(model, lambda r, p: r["save_s"]))
            excess = load + other
        step = gbs / (q0 * ratio)
        after = [step * stat(axis if name == "soft" else scale,
                             lambda r, p: r["aftershock_s"][i] * r["q_post"] / p["gbs"]) for i in range(2)]
        inputs[name] = dict(q0=q0, q_post=q0 * ratio, prefix_s=prefix, g_rec=gbs, r_wall_s=step + excess,
                            aftershock_s=after, other_excess_s=other, **components)
    simulation = simulate_pair(inputs, target["mtti"])
    if simulation["unavailable"]:
        raise ValueError(str(simulation["unavailable"]))
    return dict(inputs=inputs, simulation=simulation)


def _estimate(target: dict, anchors: dict, plans: dict) -> dict:
    """Bound sensitivity to measured corrections only, without assigning confidence levels."""
    if not target["safe_headroom"]:
        raise ValueError("insufficient memory headroom")
    sources = dict(
        model=sorted(k for k in anchors if plans[k]["model"] == target["model"]),
        scale=sorted(k for k in anchors if plans[k]["world"] == target["world"]),
        mechanism=sorted(k for k in anchors if _mechanism(plans[k]) == _mechanism(target)),
    )
    for key, keys in sources.items():
        if not keys:
            raise ValueError("no measured anchor for " + key)
    single = [key for key, keys in sources.items() if len(keys) == 1]
    sensitivity = dict(single_source=single, basis="component_extremes_not_ci")
    center = _scenario(target, anchors, plans, sources, 0)
    variants = [center]
    if len(single) < len(sources):
        variants.extend(_scenario(target, anchors, plans, sources, direction) for direction in (-1, 1))
    for branch in ("hot", "half"):
        values = [v["simulation"]["speedup"][branch] for v in variants]
        lo, hi = (min(values), max(values)) if len(values) > 1 else (None, None)
        if single:
            verdict = "insufficient_range"
        elif lo <= 1 <= hi:
            verdict = "crosses_parity"
        else:
            verdict = "soft_faster" if lo > 1 else "ckpt_faster"
        sensitivity[branch] = dict(lower=lo, upper=hi, verdict=verdict)
    return dict(status="estimate", sources=sources, sensitivity=sensitivity, **center)


def freeze(anchors: dict, previews: dict) -> dict:
    """Freeze blind estimates and source digests before collecting PP 8B."""
    primary = {"tp-8b", "tp-14b", "pp-32b"}
    if set(anchors) not in (primary | {"dp-14b"}, primary | {"alt-14b-128-t4"}):
        raise ValueError("only training anchors allowed, use one DP 14B anchor and exclude PP 8B")
    for key, plan in previews.items():
        if key != plan["case"]:
            raise ValueError("preview key differs from case")
    for key, sample in anchors.items():
        p = previews[key]
        if (sample.get("case", key) != key or sample["gbs"] != p["gbs"]
                or simulate_pair(sample, p["mtti"])["status"] != "ok"
                or any(sample[n]["g_rec"] != p["gbs"] for n in ("soft", "hot", "half"))):
            raise ValueError("incomplete or incompatible training pair " + key)
        for branch, field in (("soft", "transfer_s"), ("hot", "load_s"), ("half", "load_s")):
            row = sample[branch]
            if not 0 < (row.get(field) or 0) <= row["r_wall_s"]:
                raise ValueError(f"{key} missing or invalid {branch} {field}")
    names = ["pp-8b", "pp-14b", "tp-32b", "alt-32b-128-p16",
             "alt-8b-128-p16" if "alt-14b-128-t4" in anchors else "dp-8b"]
    targets = {}
    for key in names:
        try:
            targets[key] = _estimate(previews[key], anchors, previews)
        except (KeyError, ValueError, TypeError, ZeroDivisionError) as exc:
            targets[key] = dict(status="unavailable", reason=str(exc))
    frozen = dict(anchor_sha256=_digest(anchors), preview_sha256=_digest(previews), targets=targets)
    return dict(frozen, sha256=_digest(frozen))


def validate_holdout(frozen: dict, measured: dict) -> dict:
    """Require both uncapped speedups within 10% and on the right side of parity."""
    if _digest({k: v for k, v in frozen.items() if k != "sha256"}) != frozen["sha256"]:
        raise ValueError("frozen predictions changed")
    prediction = frozen["targets"]["pp-8b"]
    if prediction["status"] != "estimate":
        raise ValueError("missing blind PP 8B prediction")
    expected = prediction["simulation"]
    if measured.get("case", "pp-8b") != "pp-8b" or measured["gbs"] != expected["gbs"]:
        raise ValueError("wrong holdout case or GBS")
    observed = simulate_pair(measured, expected["interval_s"])
    errors = {}
    passed = True
    for branch, value in observed["speedup"].items():
        estimate = expected["speedup"][branch]
        errors[branch] = abs(estimate / value - 1) if value else None
        if not value or errors[branch] > 0.1 or (estimate - 1) * (value - 1) < 0:
            passed = False
    return dict(passed=passed, relative_error=errors, frozen_sha256=frozen["sha256"],
                measured=measured, observed=observed)


def project(frozen: dict, validation: dict) -> dict:
    """Release estimates only after rechecking the blind run against its freeze."""
    if validation != validate_holdout(frozen, validation["measured"]) or not validation["passed"]:
        raise ValueError("blind PP 8B verification failed")
    return {k: v for k, v in frozen["targets"].items() if k != "pp-8b"}
