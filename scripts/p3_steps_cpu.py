"""Read 75c136c P3 archives on CPU. Report twenty rank-0 commit intervals, including startup."""

import argparse
import json
import math
import statistics
import tarfile
from pathlib import Path, PurePosixPath


def summarize(path):
    with tarfile.open(path, "r:gz") as archive:
        def member(name):
            matches = [
                item for item in archive if item.isfile()
                and PurePosixPath(item.name).parts[-2:] == ("measurements", name)
            ]
            if len(matches) != 1:
                raise ValueError(f"{path}: expected exactly one measurements/{name}")
            return matches[0]

        meta, mem, raw = map(member, ("measurements.json", "p3_memory.json", "events.jsonl"))
        if len({PurePosixPath(m.name).parent for m in (meta, mem, raw)}) != 1:
            raise ValueError("mixed runs")
        report = json.load(archive.extractfile(meta))
        memory = json.load(archive.extractfile(mem))
        pp = memory["pp"]
        if (report["status"] != "ok" or memory["status"] != "ok" or memory["model"] != "32b"
                or memory["config_id"] != report["config_id"] or memory["steps"] != 20
                or pp not in (4, 8) or memory["dp"] != 32 // pp or memory["tp"] != 8
                or memory["gbs"] != 128 or memory["samples"] != 2560
                or report["overlap_grad_reduce"] is not False):
            raise ValueError(f"{path}: failed or mismatched 32B P3 run")
        commits = {}
        for line in archive.extractfile(raw):
            event = json.loads(line)
            if event["event"] != "commit":
                continue
            r, i, t = event["rank"], event["iteration"], event["commit_interval_s"]
            if (event["attempt"] != 0 or not 0 <= r < 256 or not 1 <= i <= 20
                    or event["recovery"] or event["skipped"] or (r, i) in commits
                    or event["consumed_samples"] != i * 128 or not math.isfinite(t) or t <= 0):
                raise ValueError(f"{path}: invalid commit at rank {r} step {i}")
            commits[r, i] = t
    if set(commits) != {(r, i) for r in range(256) for i in range(1, 21)}:
        raise ValueError(f"{path}: expected 256 ranks x 20 steps")
    times = [commits[0, i] for i in range(1, 21)]
    # Initial no-fault predictions at GBS128 from the uncalibrated 32B model.
    prior = {4: 1.7259907158188386, 8: 1.9729053576977964}[pp]
    median = statistics.median(times)
    mean = statistics.mean(times)
    cv = statistics.pstdev(times) / mean
    return dict(archive=str(path), config_id=memory["config_id"], pp=pp, dp=32 // pp,
                rank=0, steps=20, commit_intervals_s=times, median_s=median,
                uncalibrated_prior_s=prior, prior_error_percent=100 * (prior / median - 1),
                observed_over_prior=median / prior, prediction_reliability="unreliable_uncalibrated_32b",
                mean_s=mean, cv=cv, cv_percent=100 * cv, peak_rank=memory["peak_rank"],
                peak_allocated_gib=memory["peak_allocated_bytes"] / 2**30,
                headroom_30_6_gib=memory["headroom_30_6_gib"], headroom_36_gib=memory["headroom_36_gib"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([summarize(path) for path in args.archive], indent=2, allow_nan=False))
