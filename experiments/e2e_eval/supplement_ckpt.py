"""Native synchronous Megatron save and two independent, measured restarts."""

from pathlib import Path
from statistics import mean, median, pstdev
from time import monotonic

from . import config as cfg
from . import shared_samples as cache
from .nfs import wait_files
from .supplement_preview import _source

OFFSET = 0.20239074186485384
PHASES = ("prefix", "hot", "half")


def dry_plan(case, directory: Path, samples: Path) -> dict:
    raw = _source(case).to_dict()
    cuts = [s["layers"] for s in raw["replicas"][0]["stages"]]
    layout = "E" + "|".join("t" * (hi - lo) for lo, hi in cuts) + "L"
    half = case.world // 2
    if case.dp % 2 or case.world % 8 or max(case.victims) >= half:
        raise ValueError("need an intact second half of complete replicas")
    decay = cfg.LR_DECAY_ITERS[64 if case.world == 56 else case.world]
    spec = dict(method="ckpt_restart", mode="supplement", model=dict(
        cfg.MODELS[case.model], tp=case.tp, pp=case.pp), seed=1234, gbs=128 * case.dp,
        recompute=True, train_iters=29, checkpoint_interval=20, overlap_grad_reduce=False)
    plan = dict(case=case.name, model=case.model, world=case.world, clock_physical_rank=half,
                victims=sorted(case.victims), offset=OFFSET, fault_step=21, initial_layout=raw,
                rank_mapping=cfg.rank_mapping(raw, case.world), samples=str(samples),
                checkpoint_path=str(directory / "checkpoints"), lr_decay_iters=decay,
                gbs=spec["gbs"], training=spec, padded_vocab_size=cache.VOCAB, phases={})
    for phase in PHASES:
        start = half if phase == "half" else 0
        argv = cfg.train_argv(spec, directory, directory, load=phase != "prefix")
        argv += ["--make-vocab-size-divisible-by", str(1024 // case.tp),
                 "--pipeline-model-parallel-layout", layout, "--lr-decay-iters", str(decay)]
        if phase != "prefix":
            # No periodic or implicit final saves from either restart.
            for flag in ("--save", "--save-interval"):
                i = argv.index(flag)
                del argv[i:i+2]
            argv += ["--ckpt-step", "20", "--exit-on-missing-checkpoint"]
        plan["phases"][phase] = dict(
            physical_ranks=list(range(start, case.world)), first_node=start // 8,
            skip_slots=start % 8, clock=half-start, argv=argv)
    return plan


def _manifest(plan):
    # Do not pre-read checkpoint payloads into page cache. Both independent
    # readers verify the snapshot's file identity, iteration and optimizer state.
    base = Path(plan["checkpoint_path"])
    tracker = base / "latest_checkpointed_iteration.txt"
    model = plan["training"]["model"]
    files = [base / f"iter_0000020/mp_rank_{tp:02d}_{pp:03d}/model_optim_rng.pt"
             for tp in range(model["tp"]) for pp in range(model["pp"])]
    if not wait_files([tracker, *files], timeout=45) or tracker.read_text().strip() != "20":
        raise ValueError("missing native step-20 checkpoint")
    shards = {}
    for path in files:
        stat = path.stat()
        if path.is_symlink() or not stat.st_size:
            raise ValueError(f"bad checkpoint shard {path}")
        shards[path.relative_to(base).as_posix()] = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                                                        inode=stat.st_ino)
    return dict(iteration=20, shards=shards, metadata_sha256=cfg.digest(shards),
                bytes=sum(s["size"] for s in shards.values()))


def _read_phase(plan, phase, folder):
    info = plan["phases"][phase]
    paths = [folder / "events" / f"rank-{r}.jsonl" for r in range(len(info["physical_ranks"]))]
    if not wait_files(paths):
        raise ValueError(f"{phase} missing rank evidence")
    streams = []
    for rank, path in enumerate(paths):
        rows = [cfg.parse_json(line) for line in path.read_text().splitlines()]
        if (not rows or rows[-1]["event"] != "process_complete" or rows[0]["event"] != "identity"
                or any(row["rank"] != rank or row["event"] == "error" for row in rows)
                or rows[0]["plan_sha256"] != cfg.digest(plan)
                or rows[0]["physical_rank"] != info["physical_ranks"][rank]):
            raise ValueError(f"{phase} invalid rank evidence: {path}")
        streams.append(rows)
    return streams


def _audit(streams, plan, expected=None):
    """Compare loaded shards against DP rank zero, the native writer for each TP×PP slot."""
    width = plan["training"]["model"]["tp"] * plan["training"]["model"]["pp"]
    samples = []
    contaminated = set()
    for rank, stream in enumerate(streams):
        state = _one(stream, "state")
        data = {k: state[k] for k in ("scheduler_samples", "lr", "sampled_main_m_v_sha256")}
        if expected is not None and data != expected[rank % width]:
            raise ValueError(f"loaded state differs from the saved replica on rank {rank}")
        samples.append(data)
        for r in stream:
            if r["event"] in ("hbm_preflight", "recovery_hbm") and r["outside_allocator_bytes"] > 10 * 2**30:
                contaminated.add(stream[0]["node"])
    return dict(saved_shards=samples[:width], contaminated_nodes=sorted(contaminated),
                hbm_complete=not any(r["event"] == "recovery_hbm_error" for rs in streams for r in rs))


def _one(events, kind):
    found = [r for r in events if r["event"] == kind]
    if len(found) != 1:
        raise ValueError(f"expected one {kind} receipt, found {len(found)}")
    return found[0]


def _validate(plan, phase, streams, hashes):
    info = plan["phases"][phase]
    gbs = plan["gbs"]
    commits = [[r for r in stream if r["event"] == "commit"] for stream in streams]
    primary = commits[info["clock"]]
    if phase == "prefix":
        expected = list(range(1, 21))
    else:
        if not 6 <= len(primary) <= 9:
            raise ValueError("expected one recovery, two aftershocks and 3..6 steady steps")
        expected = list(range(21, 21 + len(primary)))
    for rank, (rows, stream) in enumerate(zip(commits, streams, strict=True)):
        ready = _one(stream, "training_ready")
        if (ready["rank_location"] != plan["rank_mapping"][rank]
                or ready["padded_vocab_size"] != cache.VOCAB
                or [r["iteration"] for r in rows] != expected
                or any(r["consumed"] != r["iteration"] * gbs or r["duration_s"] <= 0 for r in rows)):
            raise ValueError(f"{phase} invalid progress or placement on rank {rank}")
        if phase == "prefix":
            fault = _one(stream, "fault")
            if (fault["iteration"] != 21 or fault["victim"] != (rank in plan["victims"])
                    or _one(stream, "save")["iteration"] != 20):
                raise ValueError("wrong native fault or save")
        elif _one(stream, "load")["iteration"] != 20:
            raise ValueError("restart did not load iteration 20")
    inputs = [r for r, (_, stage, tp) in enumerate(plan["rank_mapping"][:len(streams)])
              if stage == tp == 0]
    # Check the exact uncommitted prefix against BOTH complete replayed batches.
    dp = len(plan["initial_layout"]["replicas"])
    count = max(1, int(gbs // dp * plan["offset"]))
    if phase == "prefix":
        cuts = [_one(stream, "fault") for stream in streams]
        if any(f["prefix_microbatches"] != count or
               not (f["timer_start_s"] + f["reference_step_s"] * plan["offset"] - .001
                    <= f["injection_s"] <= f["safe_point_s"]) for f in cuts):
            raise ValueError("unexpected checkpoint timer or cut")
        partial = [s for group in zip(*(cuts[r]["partial_samples"] for r in inputs), strict=True) for s in group]
        if [s[0] for s in partial] != list(range(20 * gbs, 20 * gbs + count * dp)):
            raise ValueError("wrong interrupted sample prefix")
        primary[-1]["discarded_batch_sha256"] = cfg.digest(partial)
    for i, row in enumerate(primary):
        # Native single-pass sampler is strided across DP. Interleave, don't sort.
        batches = [commits[r][i]["samples"] for r in inputs]
        samples = [s for group in zip(*batches, strict=True) for s in group]
        losses = [c[i]["loss"] for c in commits if c[i]["loss"] is not None]
        if not losses:
            raise ValueError("no native training loss")
        row["batch_sha256"] = cache.verify_batch(samples, row["iteration"], gbs, hashes)
        if row["iteration"] == 21:
            row["replayed_prefix_sha256"] = cfg.digest(samples[:count * dp])
        row["loss"] = losses[0]
    return [{k: v for k, v in r.items() if k != "samples"} for r in primary]


def _branch(plan, prefix, phase, streams, commits, excluded_s):
    # Both workers ran on the same physical GPU, on the same Linux boot.
    # Only subtract the controller's duration BETWEEN distinct launches.
    clock = streams[plan["phases"][phase]["clock"]]
    if clock[0]["boot"] != prefix["boot"] or clock[0]["node"] != prefix["node"]:
        raise ValueError("clock host or boot changed across restart")
    wall = commits[0]["end_s"] - prefix["fault"]["injection_s"] - excluded_s
    load = _one(clock, "load")["duration_s"]
    post = [r["duration_s"] for r in commits[3:]]
    if load <= 0 or wall < load + commits[0]["duration_s"]:
        raise ValueError("invalid native restart spans")
    for n in range(3, len(post)):
        if pstdev(post[:n]) <= .03 * mean(post[:n]):
            raise ValueError("extra steps beyond the adaptive window")
    cv = pstdev(post) / mean(post)
    if len(post) < 6 and cv > .03:
        raise ValueError("missing high-CV extension")
    return dict(q0=prefix["q0"], q_post=plan["gbs"] / median(post), g_rec=plan["gbs"],
                prefix_s=prefix["prefix_s"], r_wall_s=wall, save_s=prefix["save_s"],
                world_s=_one(clock, "world_end")["duration_s"],
                training_groups_s=_one(clock, "training_groups_end")["duration_s"],
                state_check_s=_one(clock, "state")["duration_s"],
                load_s=load, excluded_between_launches_s=excluded_s, steps=commits,
                aftershock_s=[r["duration_s"] for r in commits[1:3]], steady_s=post, cv=cv,
                same_node_replacement=phase == "hot", rollback_steps=0,
                checkpoint_pre_read=False, page_cache="not flushed", clock=clock[0])


def run_pair(suite, case, directory: Path, samples: Path) -> dict:
    """The caller owns the fresh directory and the disk-space preflight."""
    directory = directory.resolve()
    plan = dry_plan(case, directory, samples.resolve())
    nodes = suite.nodes[:case.world // 8]
    if len(nodes) != case.world // 8 or not suite.pool:
        raise ValueError("native paired runs require the selected allocation pool")
    plan.update(nodes=nodes, cache_sha256=cache.verify(samples))
    hashes = cfg.read_json(samples / "cache.json")["batch_sha256"]
    (directory / "checkpoints").mkdir()
    plan_path = directory / "plan.json"
    cfg.write_json(plan_path, plan, fsync=True)
    result = dict(status="incomplete", gbs=plan["gbs"], plan_sha256=cfg.digest(plan))
    original_nodes = suite.nodes
    try:
        for phase in PHASES:
            folder = directory / phase
            (folder / "events").mkdir(parents=True)
            (folder / "ranks").mkdir()
            suite.nodes = nodes[plan["phases"][phase]["first_node"]:]
            started = monotonic()
            suite.step(len(suite.nodes), folder / "train.log", "torchrun",
                       "experiments/e2e_eval/supplement_ckpt_worker.py", plan_path, phase,
                       result["plan_sha256"], timeout=5400)
            completed = monotonic()
            streams = _read_phase(plan, phase, folder)
            steps = _validate(plan, phase, streams, hashes)
            if phase == "prefix":
                end_prefix = completed
                manifest = _manifest(plan)
                cfg.write_json(directory / "checkpoint_manifest.json", manifest)
                clock = streams[plan["clock_physical_rank"]]
                fault = _one(clock, "fault")
                save_s = _one(clock, "save")["duration_s"]
                # Use the same commit-to-signal boundary as SOFT. The step-20
                # synchronous save is charged separately by the period model.
                prefix_s = fault["injection_s"] - steps[-1]["end_s"] - save_s
                if not 0 < fault["injection_s"] - fault["start_s"] <= prefix_s or save_s <= 0:
                    raise ValueError("inconsistent checkpoint, commit or fault clock")
                result["prefix"] = dict(
                    q0=plan["gbs"] / median([r["duration_s"] for r in steps[3:]]),
                    save_s=save_s, fault=fault, prefix_s=prefix_s, steps=steps,
                    boot=clock[0]["boot"], node=clock[0]["node"], **_audit(streams, plan))
                result["checkpoint_bytes"] = manifest["bytes"]
            else:
                if steps[0]["replayed_prefix_sha256"] != result["prefix"]["steps"][-1]["discarded_batch_sha256"]:
                    raise ValueError(f"{phase} did not replay the interrupted sample prefix")
                if _manifest(plan) != manifest:
                    raise ValueError("checkpoint shards changed across native restarts")
                if phase == "hot":
                    hot_started = started
                    result["prefix"]["controller_checks_s"] = hot_started - end_prefix
                # Keep cleanup, metadata checks and fresh-step launch in both walls.
                # Subtract only the intervening hot arm for the second restart.
                result[phase] = _branch(plan, result["prefix"], phase, streams, steps, started - hot_started)
                audit = _audit(streams, plan, result["prefix"]["saved_shards"])
                result[phase].update(audit, checkpoint_bytes=manifest["bytes"])
            result["status"] = "ok" if phase == "half" else "incomplete"
            cfg.write_json(directory / "ckpt_pair.json", result)
    finally:
        suite.nodes = original_nodes
    return result
