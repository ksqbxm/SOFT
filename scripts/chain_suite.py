"""Run one numbered SOFT stage in an existing allocation, with immutable stage outputs."""

import argparse
import signal
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.e2e_eval import allocation_pool
from experiments.e2e_eval.chain_ablation import ABLATIONS
from scripts.t3_fast import ABLATION_BASE, ABLATION_PATH

RUNS = Path("/public/home/qianyj1/harry/lxh/e2e_runs")
LIBRARY = RUNS / "soft_chain_sync14_8cbd981/sync14/library"
W64_PACKAGES = (
    ("t0", "t0-14b", "3e2e3535d643a52a2d7d3f5adf1f51417f8d0c25b2fe0f2b377a252c14c8fca2"),
    ("ref", "reference-14b", "67e24518912ceb488aaf78287f7c71c245878c67b8c19cbd8f422681327e0391"),
)


def run_controller(command: list) -> None:
    """Let the child reap its own steps on Ctrl+C or SIGTERM, without subprocess.run's SIGKILL."""
    child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        code = child.wait()
    except BaseException:
        if child.poll() is None:
            child.terminate()
        child.wait()
        raise
    if code:
        raise subprocess.CalledProcessError(code, command)


def main() -> None:
    """Reuse the measured t0 and T3 of the selected scale, never a different one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=int, choices=range(1, 9))
    parser.add_argument("--commit", required=True, help="expected full Git HEAD")
    allocation_pool.add_options(parser)
    parser.add_argument("--split-smoke", action="store_true", help="force a 1+1 two-job smoke")
    parser.add_argument("--reuse-w64", action="store_true", help="verify and reuse 5358fc6 t0 and reference")
    parser.add_argument("--ablation", choices=ABLATIONS, help="stage 2 only, reuse 5358fc6 t0 and current smoke")
    args = parser.parse_args()
    if args.reuse_w64 and args.stage != 2:
        parser.error("--reuse-w64 only supports stage 2 (64 cards)")
    if args.ablation and args.stage != 2:
        parser.error("--ablation only supports stage 2 (64 cards)")
    subprocess.run(["df", "-h", "/public/home/qianyj1"], check=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if head != args.commit or subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        parser.error("wrong HEAD or dirty working tree")
    jobs = allocation_pool.requested_jobs(args)
    if args.split_smoke and (args.stage != 1 or len(jobs) != 2):
        parser.error("--split-smoke needs stage 1 and exactly two job IDs")
    options = ["--jobids", ",".join(jobs), "--margin-minutes", str(args.margin_minutes)]
    if args.exclude_nodes:
        options.extend(["--exclude-nodes", ",".join(args.exclude_nodes)])
    if args.estimate_minutes:
        options.extend(["--estimate-minutes", str(args.estimate_minutes)])
    if args.split_smoke:
        options.append("--split-smoke")
    stage = args.stage
    world = {2: 64, 3: 128}.get(stage, 256)
    prefix = f"soft_chain_w{world}_{head[:7]}"
    baseline = ABLATION_BASE if args.ablation else head
    smoke = RUNS / f"soft_chain_smoke_{head[:7]}"
    dp_sync = RUNS / f"soft_chain_w{world}_{baseline[:7]}_t0/t0-14b/dp_sync.json"
    if args.ablation:
        prefix += "_" + args.ablation
    paths = RUNS / (prefix + "_t3") / "report"
    size = ["--world-size", str(world)]
    if args.ablation:
        size.extend(["--ablation", args.ablation])

    def call(script, *cmd):
        run_controller([sys.executable, "-B", "scripts/" + script, *cmd, *options])

    def verify(root, name):
        subprocess.run(["sha256sum", "-c", name], cwd=root, check=True)

    def no_fault(part, suffix):
        root = RUNS / (prefix + suffix)
        prefer = ["--t0-source", dp_sync.parents[1] / "source.json"] if part == "reference-14b" else []
        call("batch4_cluster.py", root, "--only", part, *size, *prefer, "--checked-run", "--build-missing-index")
        verify(root, part + ".tar.gz.sha256")
        verify(root / part, "SHA256SUMS")

    if stage == 1:
        call("chain_run.py", "smoke", "--output", smoke.name)
        verify(smoke, "smoke.tar.gz.sha256")
        print("SMOKE OK", smoke, flush=True)
    if args.reuse_w64:
        for suffix, part, checksum in W64_PACKAGES:
            root = RUNS / f"soft_chain_w64_5358fc6_{suffix}"
            archive = part + ".tar.gz"
            if (root / (archive + ".sha256")).read_text().split() != [checksum, archive]:
                raise ValueError(f"wrong 5358fc6 archive checksum for {part}")
            verify(root, archive + ".sha256")
            with tarfile.open(root / archive) as bundle:
                if bundle.extractfile(part + "/SHA256SUMS").read() != (root / part / "SHA256SUMS").read_bytes():
                    raise ValueError(f"{part} manifest differs from the verified archive")
            verify(root / part, "SHA256SUMS")
        dp_sync = RUNS / "soft_chain_w64_5358fc6_t0/t0-14b/dp_sync.json"
    elif stage in (2, 3, 4) and not args.ablation:
        no_fault("t0-14b", "_t0")
    if stage in (2, 3) and not args.reuse_w64 and not args.ablation:
        no_fault("reference-14b", "_ref")
    if stage in (2, 3, 5):
        call("chain_run.py", "t3", "--output", paths.parent.name, *size,
             "--library", LIBRARY, "--dp-sync", dp_sync)
        verify(RUNS, paths.parent.name + ".tar.gz.sha256")
        if args.ablation and (paths / "chain_summary.json").is_file():
            print("INFEASIBLE", (paths / "chain_summary.json").read_text(encoding="utf-8"), flush=True)
            return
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
    def stop(_signal, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    main()
