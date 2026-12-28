"""Preview or run the 48 v5 cases from the parent of soft, rh, ch and nx."""
import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "soft"))
RUNS = Path("/public/home/qianyj1/harry/lxh/e2e_runs")
GUARD = ROOT / "soft/scripts/gpt_guard.py"
CONTRACT = json.loads((ROOT / "soft/experiments/e2e_eval/faults/burst_v5.json").read_bytes())
SYSTEMS = {"soft": "soft", "rh": "resihp", "ch": "chameleon", "nx": "rcclx"}
PREPARE = ("samples", "cal", "sync", "smoke", "t0", "t3")


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(ROOT/repo), *args], text=True).strip()


def matrix(model, tag, tokenizers, policy="common"):
    """Select only initial layouts. Each system makes its own post-fault decision."""
    from experiments.e2e_eval.config import chain_model

    spec = CONTRACT["model_specs"][model]
    world = spec["world_size"]
    shape = CONTRACT["scales"][str(world)]
    if policy not in ("common", "best-each", "soft-favorable"):
        raise ValueError("unknown layout policy")
    if policy == "common":
        initial = chain_model(model, world)
        tp, pp = initial["tp"], initial["pp"]
    else:
        tp, pp = (4 if model == "g30b" else 2), 8
    asymmetric = policy == "soft-favorable"
    baseline_tp = 8 if asymmetric else tp
    baseline_pp = 4 if asymmetric and world == 64 else pp
    ch_pp = 32 if asymmetric else world // 8
    name = f"g5_{tag}_{policy}_{model}_"

    def out(stage):
        return RUNS / (name + stage)

    def soft(stage, *options, label=None):
        return ["soft/scripts/gpt_burst.py", stage, "--model", model, "--output", out(label or stage), *options]

    library = out("sync") / ("sync" + model) / "library"
    cal = out("cal") / ("cal" + model) / "library"
    dp = out("t0") / ("t0-" + model) / "dp_sync.json"
    topology = ["--tp", tp, "--pp", pp]
    model_cfg = ["--library", library, "--dp-sync", dp, *topology]
    common = ["--checked-run", "--build-missing-index"]
    controller = "soft/scripts/batch4_cluster.py"
    jobs = {
        "samples": soft("samples", "--tokenizer", tokenizers / "gpt2" / "tokenizer.json"),
        "cal": [controller, out("cal"), "--only", "cal" + model, *common],
        "sync": [controller, out("sync"), "--only", "sync" + model, "--calibration-root", cal, *common],
        "smoke": soft("smoke"),
        "t0": soft("t0", *topology),
        "t3": soft("t3", *model_cfg),
    }
    rh_sha, ch_sha = (git(repo, "rev-parse", "HEAD") for repo in ("rh", "ch"))
    for case in shape["cases"]:
        base = ["--world-size", world, "--model", model, "--burst-v5", "--only", case]
        jobs["soft_" + case] = soft("main", *model_cfg, "--tables", out("t3") / "tables", "--case", case,
                                    "--smoke-root", out("smoke"), label="soft_"+case)
        jobs["rh_" + case] = ["rh/scripts/run_resihp_chain.py", "--expected-commit", rh_sha,
                              "--output-root", out("rh_"+case), *base, "--initial-tp", baseline_tp, "--initial-pp", baseline_pp,
                              "--calibration-root", library]
        jobs["ch_" + case] = ["ch/scripts/chain_run.py", "primary", *base, "--initial-pp",
                              ch_pp, "--expect-sha", ch_sha]
        jobs["nx_" + case] = ["nx/hygon_adapter/run.py", "--model", model, "--case", case, "--tp", baseline_tp,
                              "--pp", baseline_pp, "--execute", "--output", out("nx_"+case)]
    return {k: (out(k), list(map(str, v))) for k, v in jobs.items()}


def selected(jobs, only):
    if only == "prep":
        return PREPARE
    if only == "formal":
        return [key for key in jobs if key not in PREPARE]
    if only == "all":
        return list(jobs)
    keys = only.split(",")
    if len(keys) != len(set(keys)) or not set(keys) <= set(jobs):
        raise ValueError(f"select a stage or comma-separated case keys from {list(jobs)}")
    return keys


def register(key, directory, ledger):
    from scripts.gpt_results import measure

    system, case = key.split("_")
    summary, = [p for p in directory.rglob("*summary.json")
                if p.name in ("chain_summary.json", "summary.json")
                and json.loads(p.read_bytes()).get("system") == SYSTEMS[system]]
    raw = summary.read_bytes()
    data = json.loads(raw)
    model = ledger.name
    if (data["status"] != "ok" or data["sequence_id"] != case
            or data.get("model_name", data.get("model")) != model
            or any(f.get("contaminated") for f in data["faults"])):
        raise RuntimeError(f"unusable run, inspect {summary}")
    hashes = {}
    marker = ledger.parent / "layout_policy.txt"
    common = marker.is_file() and marker.read_text().strip() == "common"
    for path in ledger.glob("*/chain_summary.json"):
        prior = json.loads(path.read_bytes())
        measure(prior, model, prior["sequence_id"], hashes, common=common)
    measure(data, model, case, hashes, common=common)
    target = ledger / key
    target.mkdir()
    with (target / "chain_summary.json").open("xb") as file:
        file.write(raw)
    (target / "source.txt").write_text(str(summary) + "\n")


def execute(key, directory, argv, jobids, ledger):
    """Each child has a separate named tmux session. RCCLX checks its session name."""
    if (ledger / key).exists():
        raise FileExistsError(f"{key} already has a report")
    stage = directory.name
    log = ledger / (stage + ".log")
    status = ledger / (stage + ".exit")
    if directory.exists() or log.exists() or status.exists():
        raise FileExistsError(f"previous {key} exists, choose a fresh tag or skip that stage")
    command = [sys.executable, "-B", str(GUARD), "--jobids", jobids, "--", *argv]
    child = [sys.executable, "-B", str(Path(__file__).resolve()), "_worker", str(log), *command]
    session = directory.name
    subprocess.run(["tmux", "new-session", "-d", "-s", session, "-c", str(ROOT), *child],
                   env={k: v for k, v in os.environ.items() if k not in ("TMUX", "TMUX_PANE")}, check=True)
    print("Session", session, "log", log, flush=True)
    while subprocess.run(["tmux", "has-session", "-t", "=" + session],
                         stderr=subprocess.DEVNULL).returncode == 0:
        time.sleep(3)
    if not status.exists() or status.read_text().strip() != "0":
        raise RuntimeError(f"interrupted or failed {key}, see {log}")
    if key.startswith("ch_"):
        suite, = [s[6:] for s in log.read_text(errors="replace").splitlines() if s.startswith("SUITE ")]
        directory = Path(suite)
    if key not in PREPARE:
        register(key, directory, ledger)
    print("OK", key, directory, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=CONTRACT["models"], required=True)
    parser.add_argument("--only", default="all")
    parser.add_argument("--tag", default="v5b")
    parser.add_argument("--layout-policy", choices=("common", "best-each", "soft-favorable"), default="common",
                        help="common TP8/DP2 start, independent optima, or asymmetric stress test")
    parser.add_argument("--tokenizers", type=Path, default=ROOT / "gpt_tokenizers")
    parser.add_argument("--jobids")
    parser.add_argument("--retry", type=int, help="new output suffix for explicitly selected formal cases")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]{1,32}", args.tag):
        parser.error("use a short alphanumeric tag")
    jobs = matrix(args.model, args.tag, args.tokenizers.resolve(), args.layout_policy)
    if args.layout_policy == "soft-favorable":
        print("Asymmetric sensitivity test: baselines use slower predicted layouts", file=sys.stderr)
    keys = selected(jobs, args.only)
    if args.retry is not None:
        if args.retry < 1 or any(key in PREPARE for key in keys):
            parser.error("--retry needs a positive ID and formal cases only")
        for key in keys:
            directory, argv = jobs[key]
            retry = directory.with_name(directory.name + "_r" + str(args.retry))
            jobs[key] = (retry, [str(retry) if arg == str(directory) else arg for arg in argv])
    if not args.execute:
        for key in keys:
            print(key, *jobs[key][1])
        return
    if socket.gethostname().split(".")[0] != "zz-login02" or not os.environ.get("TMUX"):
        parser.error("use a dedicated tmux session on zz-login02")
    if not args.jobids:
        args.jobids = input("Approved job IDs, separated by commas: ").strip()
    if not re.fullmatch("[1-9][0-9]*(,[1-9][0-9]*)*", args.jobids):
        parser.error("invalid job IDs")
    for repo in ("soft", "rh", "ch"):
        if git(repo, "status", "--porcelain"):
            raise ValueError(f"dirty checkout: {repo}")
    ledger = RUNS / ("g5_" + args.tag + "_" + args.layout_policy + "_reports") / args.model
    for key in keys:
        subprocess.run(["df", "-h", "/public/home/qianyj1"], check=True)
        if shutil.disk_usage(RUNS).free < 30 * 10**9:
            raise ValueError("need 30 GB free")
        ledger.mkdir(parents=True, exist_ok=True)
        marker = ledger.parent / "layout_policy.txt"
        if not marker.exists():
            with marker.open("x") as stream:
                print(args.layout_policy, file=stream)
        if marker.read_text().strip() != args.layout_policy:
            raise ValueError("mixed layout policy")
        execute(key, *jobs[key], args.jobids, ledger)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        path = Path(sys.argv[2])
        with path.open("xb") as stream:
            result = subprocess.run(sys.argv[3:], stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        with path.with_suffix(".exit").open("x") as stream:
            print(result.returncode, file=stream)
        sys.exit(result.returncode)
    main()
