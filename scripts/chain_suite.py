"""Run one numbered SOFT stage in an existing allocation, with immutable stage outputs."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.e2e_eval.chain_ablation import ABLATIONS
from scripts.t3_fast import ABLATION_BASE, ABLATION_PATH

RUNS = Path("/public/home/qianyj1/harry/lxh/e2e_runs")
LIBRARY = RUNS / "soft_chain_sync14_8cbd981/sync14/library"


def main() -> None:
    """Reuse the measured t0 and T3 of the selected scale, never a different one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=int, choices=range(1, 9))
    parser.add_argument("--commit", required=True, help="expected full Git HEAD")
    parser.add_argument("--jobid", default=os.getenv("SLURM_JOB_ID"))
    parser.add_argument("--ablation", choices=ABLATIONS, help="stage 2 only, reuse 5358fc6 t0 and smoke")
    args = parser.parse_args()
    if args.ablation and args.stage != 2:
        parser.error("--ablation only supports stage 2 (64 cards)")
    subprocess.run(["df", "-h", "/public/home/qianyj1"], check=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if head != args.commit or subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        parser.error("wrong HEAD or dirty working tree")
    job = args.jobid or input("Existing allocation ID: ").strip()
    if not job.isdecimal():
        parser.error("expected a numeric job ID")
    stage = args.stage
    world = {2: 64, 3: 128}.get(stage, 256)
    prefix = f"soft_chain_w{world}_{head[:7]}"
    baseline = ABLATION_BASE if args.ablation else head
    smoke = RUNS / f"soft_chain_smoke_{baseline[:7]}"
    dp_sync = RUNS / f"soft_chain_w{world}_{baseline[:7]}_t0/t0-14b/dp_sync.json"
    if args.ablation:
        prefix += "_" + args.ablation
    paths = RUNS / (prefix + "_t3") / "report"
    size = ["--world-size", str(world)]
    if args.ablation:
        size.extend(["--ablation", args.ablation])

    def call(script, *cmd):
        subprocess.run([sys.executable, "-B", "scripts/" + script, *cmd, "--jobid", job],
                       cwd=ROOT, stdin=subprocess.DEVNULL, check=True)

    def verify(root, name):
        subprocess.run(["sha256sum", "-c", name], cwd=root, check=True)

    def no_fault(part, suffix):
        root = RUNS / (prefix + suffix)
        call("batch4_cluster.py", root, "--only", part, *size, "--checked-run", "--build-missing-index")
        verify(root, part + ".tar.gz.sha256")
        verify(root / part, "SHA256SUMS")

    if stage == 1:
        call("chain_run.py", "smoke", "--output", smoke.name)
        verify(smoke, "smoke.tar.gz.sha256")
        print("SMOKE OK", smoke, flush=True)
    if stage in (2, 3, 4) and not args.ablation:
        no_fault("t0-14b", "_t0")
    if stage in (2, 3) and not args.ablation:
        no_fault("reference-14b", "_ref")
    if stage in (2, 3, 5):
        call("chain_run.py", "t3", "--output", paths.parent.name, *size,
             "--library", LIBRARY, "--dp-sync", dp_sync)
        verify(RUNS, paths.parent.name + ".tar.gz.sha256")
    if stage in (2, 3, 6, 7):
        group = ["--group", str(stage - 5)] if stage in (6, 7) else []
        root = RUNS / (prefix + ("_g" + group[1] if group else "_main"))
        call("chain_run.py", "main", "--output", root.name, *size, *group, "--paths", paths, "--smoke", smoke)
        if args.ablation:
            verify(root, ABLATION_PATH + ".tar.gz.sha256")
            return
        sums = sorted(root.glob("*.tar.gz.sha256"))
        if len(sums) != 2:
            raise RuntimeError(f"expected two independently packaged chains under {root}")
        for item in sums:
            verify(root, item.name)
    if stage == 8:
        call("chain_run.py", "t5", "--output", prefix + "_t5", "--paths", paths)
        verify(RUNS, prefix + "_t5.tar.gz.sha256")


if __name__ == "__main__":
    main()
