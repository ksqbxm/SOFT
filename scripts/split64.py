"""Compare split disabled/enabled on the same eight hosts, with two independent t0 runs."""

import json
from pathlib import Path
from statistics import median

from experiments.e2e_eval.config import (SPLIT_T0, generate, read_json,
                                         write_json)
from scripts.chain_stages import GIB, memory_report


def snapshots(run: Path, disabled: str, cards: list[dict]) -> dict:
    """Require matched current (not peak) allocator and driver samples on every device."""
    samples = {"training_ready": {}, "commit": {}}
    binding = set()
    with (run / "measurements/events.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            kind = row["event"]
            if kind not in ("split_policy", "recovery_hbm"):
                continue
            rank = row["rank"]
            if row["attempt"] != 0 or not 0 <= rank < 64:
                raise ValueError("unexpected split64 attempt or rank")
            if kind == "split_policy":
                if (rank in binding or row["disabled"] != disabled
                        or row["world_bound"] is not (disabled == "0")
                        or bool(row["split_calls"]) != (disabled == "0")):
                    raise ValueError(f"invalid split policy at rank {rank}")
                binding.add(rank)
                continue
            phase = row["phase"]
            total, free, reserved = row["capacity_bytes"], row["free_bytes"], row["reserved_bytes"]
            if (phase not in samples or rank in samples[phase]
                    or row["iteration"] != (20 if phase == "commit" else 0)
                    or total != cards[rank]["capacity_bytes"] or not 0 < row["allocated_bytes"] <= reserved <= total
                    or not 0 <= free <= total or row["outside_allocator_bytes"] != total - free - reserved):
                raise ValueError(f"invalid {phase} sample at rank {rank}")
            samples[phase][rank] = row["outside_allocator_bytes"]
    if len(binding) != 64 or any(len(rows) != 64 for rows in samples.values()):
        raise ValueError("missing 64-card split policy or HBM samples")
    return samples


def compare(trials: dict, nodes: list[str]) -> dict:
    """Positive paired differences mean less outside allocation with split enabled."""
    baseline, split = trials["1"], trials["0"]
    if len(nodes) != 8 or len(set(nodes)) != 8 or baseline["identity"] != split["identity"]:
        raise ValueError("node placement, devices, commit, cache or workload differs between split64 trials")
    phases = {}
    for phase in ("training_ready", "commit"):
        off, on = (trial["hbm"][phase] for trial in (baseline, split))
        saved = [off[rank] - on[rank] for rank in range(64)]
        phases[phase] = dict(
            disabled_max_bytes=max(off.values()), enabled_max_bytes=max(on.values()),
            disabled_median_bytes=median(off.values()), enabled_median_bytes=median(on.values()),
            max_reduction_bytes=max(off.values()) - max(on.values()),
            paired_median_saved_bytes=median(saved), paired_min_saved_bytes=min(saved),
            paired_max_saved_bytes=max(saved), paired_saved_bytes_by_rank=saved,
        )
        print(phase, "max GiB disabled/enabled", max(off.values()) / GIB, max(on.values()) / GIB,
              "median paired saving GiB", median(saved) / GIB, flush=True)
    return dict(status="ok", nodes=nodes, trials_by_disable_flag=trials, phases=phases)


def collect(suite) -> None:
    """Use one idle selection, repeat the launcher preflight before each step, never re-place."""
    import launcher

    root = suite.root / "split64"
    trials = {}
    for mode, disabled in SPLIT_T0.items():
        output = root / f"disable-{disabled}"
        manifest = generate(output, 64, 1, mode, models=("14b",), methods=("soft",), cases=("no_fault",),
                            calibration_mode="build", reference_mtti_s=600, index_cache_policy=suite.index_cache_policy)
        path, = map(Path, read_json(manifest)["runs"])
        result = launcher.run_spec(path, suite.job, ",".join(suite.nodes), dry_run=suite.dry, pool=suite.pool)
        suite.plan.append(dict(spec=str(path), result=result))
        if suite.dry:
            continue
        if result["status"] != "ok":
            raise ValueError(str(result))
        run = Path(result["run_dir"])
        report = memory_report(run)
        cards = report["cards"]
        if (read_json(run / "provenance.json")["nodes"] != suite.nodes
                or any(card["hostname"].split(".")[0] != suite.nodes[card["node_index"]].split(".")[0]
                       for card in cards)):
            raise ValueError("split64 runtime host list differs from selected nodes")
        identity = {k: report[k] for k in ("commit", "cache_sha256", "execution_contract_digest")}
        identity["devices"] = [[c["hostname"], c["local_gpu"], c["capacity_bytes"]] for c in cards]
        trials[disabled] = dict(identity=identity, hbm=snapshots(run, disabled, cards),
                                median_2_20_s=report["windows"]["from_2"]["median_s"],
                                median_4_20_s=report["median_s"], cv_4_20=report["cv"])
        write_json(output / "t0.json", report)
    if not suite.dry:
        write_json(root / "comparison.json", compare(trials, suite.nodes))
