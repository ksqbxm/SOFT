"""Run the 116-commit no-fault reference, then compare with the archived 128-GPU chain."""
import argparse
import subprocess
import sys
from pathlib import Path

from chain_suite import ROOT, RUNS, run_controller


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--jobids", help="comma-separated existing allocation IDs in priority order")
    parser.add_argument("--baseline", type=Path, default=RUNS / "soft_chain_w128_70ce16b_main/A-11-w128/run")
    args = parser.parse_args()
    subprocess.run(["df", "-h", "/public/home/qianyj1"], check=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if head != args.commit or subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        parser.error("wrong HEAD or dirty working tree")
    root = RUNS / f"soft_chain_w128_{head[:7]}_loss116"
    stage = "loss116-14b"
    ids = ["--jobids", args.jobids or input("Existing allocation IDs (comma separated): ").strip()]
    run_controller([sys.executable, "-B", "scripts/batch4_cluster.py", root, "--only", stage,
                    "--world-size", "128", "--checked-run", "--build-missing-index", *ids])
    for folder, name in ((root, stage + ".tar.gz.sha256"), (root / stage, "SHA256SUMS")):
        subprocess.run(["sha256sum", "-c", name], cwd=folder, check=True)
    compare = [sys.executable, "-B", "experiments/e2e_eval/compare_loss116.py",
               "--baseline", args.baseline.resolve(), "--reference", root / stage, "--output", root / "comparison"]
    if not (args.baseline / "chain_summary.json").is_file():
        print("Training verified. Historical chain not present. Compare on CPU with the archived run:", flush=True)
        print(*compare)
        return
    run_controller(compare)
    print("LOSS116 prefix matched. Inspect the 16 window means in", root / "comparison/windows.csv")


if __name__ == "__main__":
    main()
