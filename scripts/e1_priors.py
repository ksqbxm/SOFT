"""Recompute the reduced E1 historical medians from the three verified source archives."""
import argparse
import hashlib
import json
import tarfile
from collections import defaultdict
from pathlib import Path
from statistics import median

from check_t1_profile import profile_rows

ARCHIVES = {
    "s15_nu_profile_32g_nofault.tar.gz": "c89b0a070fc2ce82cdef544d807a3cdf4c9948c215f62f2935d9f42acdc40e7d",
    "s15_timers_and_ranks_20261212.tar.gz": "125b7ce5e9be53bb1623a70fff634a1166e65a31df54b143feae7d10040da62c",
    "diag_jit_raw_20261212.tar.gz": "3c74e8585231eea479d62600caded25a7087a232d236de360fdbe4123cff5354",
}


def extract(folder):
    paths = [folder / name for name in ARCHIVES]
    for path in paths:
        if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVES[path.name]:
            raise ValueError(f"unexpected historical archive: {path}")
    s15, shared, diag = paths
    old, _, t5, _ = profile_rows(shared, diag)
    clean = defaultdict(list)
    with tarfile.open(s15) as bundle:
        for item in bundle:
            if Path(item.name).match("nu_profile_rank*.jsonl"):
                for line in bundle.extractfile(item):
                    row = json.loads(line)
                    clean[row["rank"], row["iter"]].append(row)
    # The old shared profile kept pre-fault labels. profile_rows checks mtime
    # against per-rank clocks and rebinds roles from model parameter counts.
    groups = defaultdict(list)
    for stage in t5.replicas[0].stages:
        for rank in stage.tp_ranks:
            groups["T5", stage.tp_size, stage.num_layers, int(stage.layer_start == 0),
                   int(stage.layer_end == 36)].append(old[rank, 4])
    for rank in range(32):
        stage = rank // 4 % 4
        for iteration in (2, 3):
            groups["S15", 4, 9, int(stage == 0), int(stage == 3)].append(clean[rank, iteration])

    samples = []
    for (run, tp, layers, first, last), steps in groups.items():
        values = defaultdict(list)
        for rows in steps:
            step, = (r for r in rows if r["kind"] == "step")
            service = [r for r in rows if r["kind"] == "stage_service"]
            expected = {(phase, i) for phase in ("fwd", "bwd") for i in range(16)}
            if (step["num_microbatches"] != 16 or step["stage_pairs"] != len(service) or len(service) != 32
                    or {(r["phase"], r["microbatch"]) for r in service} != expected
                    or step["sync_windows"] != sum(r["kind"] == "sync_window" for r in rows)
                    or step["reshard_windows"] != step["dropped_incomplete"] + sum(
                        r["kind"] == "reshard_window" for r in rows)):
                raise ValueError(f"incomplete service: {run}, rank {step['rank']}, iter {step['iter']}")
            for row in service:
                if row["microbatch"] != 15:
                    values[row["phase"]].append(row["duration_us"])
        samples.append(dict(source=run, tp=tp, layers=layers, first=first, last=last,
                            observations_per_phase=len(values["fwd"]),
                            fwd_us=median(values["fwd"]), bwd_us=median(values["bwd"])))
    # Historical logs predate the runtime digests. Compare future launches
    # with the observed B7 startup pair for the same image and 8b workload.
    return dict(version=1, archive_sha256=ARCHIVES, source_commit="73e562e8f43a2c41c37a8db0f048afb4c98c4a11",
                dirty=True, profile_iterations={"T5": [4], "S15": [2, 3]}, training_microbatches=list(range(15)),
                required_b7_model="b0dd2a85765bab86", required_b7_hw="88b122d2a634594b",
                image="42.228.13.241:5000/jenkins/model_test_env/megatron:0.19.2-ubuntu22.04-dtk2610-py3.12-sf_b075-20261204-1146",
                samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    opts = parser.parse_args()
    print(json.dumps(extract(opts.folder), indent=2))
