"""Pair independently archived runs, freeze projections, then reveal PP 8B only once."""
import argparse
import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.e2e_eval import supplement_sim as sim
from experiments.e2e_eval.config import digest, read_json, write_json
from experiments.e2e_eval.shared_samples import sha
from scripts.supplement_run import CASES, check_measurement, contract


def historical_tp14(path, preview):
    """Only the first event of the audited 64-card run matches this start."""
    doc = contract(CASES["tp-14b"])
    record, = [r for r in read_json(path) if r["model"] == "14b" and r["world_size"] == 64]
    fault = record["focus"][0]
    params = record["training"]
    optim = params["optimizer"]
    if (record["commit"] != "724f6da0e84a70986f1671e9d101ac910a33c644"
            or record["sha256"]["chain_summary.json"] != "677abce7b98ed1fc4c244f31a5d068c719191d2cfe231d53224c9886a0f9d4ee"
            or record["initial_layout"] != doc["source"] or record["gbs"] != doc["gbs"]
            or record["cache_sha256"] != doc["cache_sha256"] or record["error_events"]
            or params["diagnostics"] or params["overlap_grad_reduce"]
            or any(params[k] != doc[k] for k in ("mbs", "seq_length", "seed", "padded_vocab", "lr_decay_iters"))
            or not optim["attention_dropout"] == optim["hidden_dropout"] == doc["dropout"]
            or fault["iteration"] != 21 or fault["offset"] != doc["offset"]
            or fault["failed_ranks"] != doc["failed"] or fault["layout"] != preview["default"]["layout"]):
        raise ValueError("historical TP 14B mismatch")
    return dict(q0=record["t0_from_4"]["samples_per_s"], q_post=fault["Q_post"],
                r_wall_s=fault["R_wall_s"], prefix_s=fault["prefix_wall_s"], g_rec=fault["G_rec"],
                aftershock_s=fault["aftershock_s"], transfer_s=fault["phases"]["state_transfer_s"],
                historical_commit=record["commit"], contaminated=None, online_budget_ms=100)


def pair(roots, history=None):
    """Check the case and the real input sequence before using either rate."""
    records = {}
    for root in roots:
        meta = read_json(root / "pairing.json")
        arm = meta["arm"]
        key = meta["contract"]["case"]
        spec = contract(CASES[key])
        if (arm in records or arm not in ("soft", "ckpt") or meta["dry_run"] or meta["source"]["dirty"]
                or meta["contract"] != spec or meta["digest"] != digest(spec)
                or (root / "failure.json").exists()
                or read_json(root / "completed.json") != dict(status="ok", contract=digest(spec))):
            raise ValueError(f"invalid, duplicate or unfinished arm {root}")
        records[arm] = (root, meta)
    if "ckpt" not in records or (not history and "soft" not in records):
        raise ValueError("paired measurements require a native restart and a matching SOFT run")
    ckpt, cm = records["ckpt"]
    native = read_json(ckpt / "ckpt/ckpt_pair.json")
    native_plan = read_json(ckpt / "ckpt/plan.json")
    if (native["status"] != "ok" or native["plan_sha256"] != digest(native_plan)
            or native_plan["initial_layout"] != spec["source"] or native_plan["cache_sha256"] != spec["cache_sha256"]
            or native_plan["fault_step"] != 21 or native_plan["offset"] != spec["offset"]
            or native_plan["victims"] != spec["failed"] or native["gbs"] != spec["gbs"]):
        raise ValueError("wrong native pairing")
    if any(native[k]["contaminated_nodes"] or not native[k]["hbm_complete"] for k in ("prefix", "hot", "half")):
        raise ValueError("native HBM evidence missing or contaminated, keep for audit only")
    if history:
        if set(records) != {"ckpt"} or key != "tp-14b":
            raise ValueError("history is limited to TP 14B in place of a new SOFT run")
        plan = read_json(ckpt / "preview.json")
        soft = historical_tp14(history, plan)
        different_nodes = None
    else:
        root, sm = records["soft"]
        if sm["digest"] != cm["digest"] or sm["source"] != cm["source"]:
            raise ValueError("different cases or commits")
        plan = read_json(root / "decision.json")
        soft = read_json(root / "chain/soft.json")
        report = read_json(root / "chain/run/chain_summary.json")
        fault, = report["faults"]
        if (report["status"] != "ok" or report["errors"] or fault["iteration"] != 21
                or fault["failed_ranks"] != spec["failed"] or fault["offset"] != spec["offset"]
                or report["initial_layout"] != spec["source"] or fault["layout"] != plan["default"]["layout"]
                or report["cache_sha256"] != spec["cache_sha256"] or fault["contaminated"] is not False
                or soft["case"] != key or soft["gbs"] != spec["gbs"]):
            raise ValueError("wrong or contaminated SOFT measurement")
        hashes = {s["iteration"]: s["batch_sha256"] for s in report["steps"]}
        if not set(range(1, 27)) <= hashes.keys():
            raise ValueError("missing SOFT commits")
        for branch in ("prefix", "hot", "half"):
            steps = native[branch]["steps"]
            if len(steps) < (20 if branch == "prefix" else 6):
                raise ValueError("missing CKPT commits")
            for step in steps:
                i = step["iteration"]
                if i in hashes and hashes[i] != step["batch_sha256"]:
                    raise ValueError(f"different samples in {branch} at {i}")
        different_nodes = cm["nodes"] != sm["nodes"]
    if plan["case"] != key or plan["source"] != spec["source"] or plan["mtti"] != spec["interval_s"]:
        raise ValueError("wrong planner path")
    check_measurement(soft, CASES[key], "transfer_s")
    for branch in ("hot", "half"):
        check_measurement(native[branch], CASES[key], "load_s")
    measured = dict(case=key, gbs=spec["gbs"], soft=soft, hot=native["hot"], half=native["half"],
                    checkpoint_bytes=native["checkpoint_bytes"], nodes_changed=different_nodes,
                    commit=cm["source"]["commit"], contract_sha256=digest(spec))
    return measured, plan


def collect(roots, *, holdout=False, history=None):
    groups = {}
    for root in roots:
        key = read_json(root / "pairing.json")["contract"]["case"]
        if (key == "pp-8b") != holdout:
            raise ValueError("PP 8B must stay outside calibration")
        groups.setdefault(key, []).append(root)
    if not groups:
        raise ValueError("missing measurements")
    samples, plans = {}, {}
    for key, paths in sorted(groups.items()):
        samples[key], plans[key] = pair(paths, history if key == "tp-14b" else None)
    if len({s["commit"] for s in samples.values()}) != 1:
        raise ValueError("mixed supplement commits")
    return samples, plans


def write_results(out, samples, plans, estimates):
    fields = ["case", "evidence", "world", "gbs", "interval_s", "dp_before", "dp_after", "dp_changed",
              "idle", "active", "microbatches_before", "microbatches_after", "nodes_changed",
              "comparison", "soft_samples_s", "ckpt_samples_s", "soft_over_ckpt", "display_speedup",
              "soft_loss_s", "ckpt_loss_s", "display_soft_loss_s", "display_ckpt_loss_s",
              "soft_retention", "ckpt_retention", "period_steps",
              "write_s", "rollback_s", "lower", "upper", "verdict", "reason"]
    details = {}
    with (out / "throughput.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for key in sorted(set(samples) | set(estimates)):
            p = plans[key]
            if key in samples:
                evidence = "historical_soft_pair" if samples[key]["soft"].get("historical_commit") else "paired"
                result = sim.simulate_pair(samples[key], p["mtti"])
                details[key] = dict(evidence=evidence, simulation=result, measurements=samples[key])
            else:
                details[key] = estimates[key]
                evidence = estimates[key]["status"]
                result = estimates[key].get("simulation")
            for name in ("hot", "half"):
                chosen = p["default"]
                row = dict(case=key, world=p["world"], gbs=p["gbs"], interval_s=p["mtti"],
                           active=chosen.get("active"), dp_changed=p["dp"] != chosen["dp"],
                           microbatches_before="/".join(["128"] * p["dp"]),
                           microbatches_after="/".join(map(str, chosen.get("microbatches", []))),
                           nodes_changed=samples.get(key, {}).get("nodes_changed"),
                           dp_before=p["dp"], dp_after=p["default"]["dp"], idle=len(p["default"]["idle"]),
                           evidence=evidence, comparison=name)
                if result and result["speedup"][name] is not None:
                    left, right = result["soft"], result[name]
                    row.update(soft_samples_s=left["throughput"], ckpt_samples_s=right["throughput"],
                               soft_over_ckpt=result["speedup"][name], display_speedup=result["display_speedup"][name],
                               soft_loss_s=left["loss_s"], ckpt_loss_s=right["loss_s"],
                               display_soft_loss_s=left["display_loss_s"], display_ckpt_loss_s=right["display_loss_s"],
                               soft_retention=left["retention"], ckpt_retention=right["retention"],
                               period_steps=right["period_steps"], write_s=right["write_s"],
                               rollback_s=right["rollback_s"], **details[key].get("sensitivity", {}).get(name, {}))
                    if not math.isclose(left["throughput"] / right["throughput"], row["soft_over_ckpt"]):
                        raise ValueError("speedup does not match samples/s")
                else:
                    row["reason"] = details[key].get("reason") or str(result["unavailable"])
                writer.writerow(row)
    write_json(out / "details.json", details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pair", "freeze", "reveal"))
    parser.add_argument("roots", type=Path, nargs="+", help="explicit extracted run directories")
    parser.add_argument("--history", type=Path, help="reuse audited 724f6da first event only")
    parser.add_argument("--previews", type=Path, help="stage 0 CPU preview directory")
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    out = a.output
    samples, plans = collect(a.roots, holdout=a.action == "reveal", history=a.history)
    estimates = {}
    if a.action == "freeze":
        # This directory contains only CPU forecasts, never the withheld measurements.
        if not a.previews:
            parser.error("freeze needs --previews")
        plans = {p.stem: read_json(p) for p in a.previews.glob("*.json")} | plans
        frozen = sim.freeze(samples, plans)
        if frozen["targets"]["pp-8b"]["status"] != "estimate":
            raise ValueError("cannot generate a blind PP 8B prediction")
        out.mkdir(parents=True)
        write_json(out / "frozen.json", dict(anchors=samples, plans=plans, forecasts=frozen))
        checksum = sha(out / "frozen.json")
        (out / "frozen.json.sha256").write_text(checksum + "  frozen.json\n", encoding="ascii")
        print("FROZEN", checksum)
    elif a.action == "reveal":
        if not a.frozen or a.history:
            parser.error("reveal needs only the PP 8B runs and --frozen")
        path = a.frozen / "frozen.json"
        if sha(path) != (a.frozen / "frozen.json.sha256").read_text().split()[0]:
            raise ValueError("freeze checksum mismatch")
        base = read_json(path)
        frozen = base["forecasts"]
        if (sim.freeze(base["anchors"], base["plans"]) != frozen
                or samples["pp-8b"]["commit"] != base["anchors"]["tp-8b"]["commit"]):
            raise ValueError("cannot reproduce freeze or holdout commit differs")
        validation = sim.validate_holdout(frozen, samples["pp-8b"])
        estimates = (sim.project(frozen, validation) if validation["passed"] else
                     {k: dict(status="unavailable", reason="PP 8B holdout failed")
                      for k in frozen["targets"] if k != "pp-8b"})
        samples = base["anchors"] | samples
        plans = base["plans"] | plans
        out.mkdir(parents=True)
        write_json(out / "validation.json", validation)
        print("HOLDOUT", validation["passed"], validation["relative_error"])
    else:
        out.mkdir(parents=True)
    write_results(out, samples, plans, estimates)
    print(out / "throughput.csv")


if __name__ == "__main__":
    main()
