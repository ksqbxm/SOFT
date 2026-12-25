"""Matched SOFT t0 and one-fault runs for the paper supplement."""
import math
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import chain_planner as cp
from . import config, dp_exposure
from .config import digest, parse_json, rank_mapping, read_json, write_json
from .planner_cpu.recovery_decision.rmodel import segment_bytes
from .shared_samples import CACHE, sha
from .supplement_preview import CASES, LIMIT, _source

OFFSET = 0.20239074186485384
_CASES = {c.name: c for c in CASES if c.world in (56, 64, 128)}


def _event(case):
    ranks = sorted(case.victims)
    return dict(fault_index=1, offset=OFFSET, kind="single_gpu" if len(ranks) == 1 else "same_node_double",
                failed_ranks=ranks, active_victims=ranks, idle_victims=[], active_count_before=case.world,
                positions=[dict(node_index=r // 8, local_gpu=r % 8) for r in ranks],
                cumulative_lost=len(ranks), lost_fraction=len(ranks) / case.world)


def supplement_spec(name, run, table=None, library=None):
    """Reconstruct both immutable contracts from the registered case, including uneven PP."""
    case = _CASES[name]
    initial = _source(case).to_dict()
    world, gbs = case.world, 128 * case.dp
    dims = dict(config.MODELS[case.model], tp=case.tp, pp=case.pp)
    mtti = 1200 if world == 128 else 2400
    spec = dict(schema_version=config.SCHEMA_VERSION, run_id=run.name, output_dir=str(run),
                method="soft", supplement_case=name, model_name=case.model, model=dims,
                world_size=world, gbs=gbs, seed=1234, repeat_id=0, faults=[], checkpoint_interval=0,
                image=config.IMAGE, recompute=True, diagnostic=False, overlap_grad_reduce=False,
                index_cache_policy="build", recovery_mtti_seconds=mtti,
                initial_layer_ranges=[s["layers"] for s in initial["replicas"][0]["stages"]])
    if table is None:
        spec.update(mode="t0-" + case.model, train_iters=20, case_id="no_fault", env=dict(config.ENV),
                    recovery_calibration_mode="build", fault_seed=1234, reference_mtti_s=600)
    else:
        event = _event(case)
        profile = config.chain_hbm_profile(world)
        required = dict(sequence_id="supplement-" + name, sequence_sha256=digest(event), model=case.model,
                        initial_layout=initial, world_size=world, tp=case.tp, pp=case.pp, dp=case.dp,
                        gbs=gbs, padded_vocab_size=152576, mtti_s=mtti, budget_gib=cp.BUDGET,
                        recovery_limit_bytes=LIMIT, recovery_profile=profile,
                        recovery_external_bytes=profile["reserve_bytes"], recovery_margin_bytes=cp.RECOVERY_MARGIN_BYTES)
        row, = table["events"]
        if (any(table.get(k) != v for k, v in required.items()) or any(row.get(k) != v for k, v in event.items())
                or not table["calibration_digest"] or table.get("interval_s") or table.get("kill_windows")
                or row["headroom_gib"] < 1 or not 0 < row["predicted_recovery_peak_bytes"] <= LIMIT):
            raise ValueError("wrong supplementary chain or unsafe layout")
        env = dict(config.ENV, SOFT_CHAIN_TABLE=str(run / "table.json"), NCCL_DEBUG="INFO",
                   NCCL_DEBUG_SUBSYS="INIT", TORCH_CPP_LOG_LEVEL="INFO", NU_RECOVERY_WAVE_MB=str(profile["wave_mib"]),
                   SOFT_CHAIN_NODE0_RECEIPT=str(Path(config.INDEX_CACHE).parent / "soft_chain_20261214_p1/node0-check/verified.json"))
        spec.update(mode="chain", case_id=table["sequence_id"], train_iters=29, env=env,
                    faults=[dict(event_id=0, iteration=20, kill_ranks=event["failed_ranks"], offset=OFFSET)],
                    recovery_calibration_mode="require", recovery_calibration_root=str(library), table_digest=digest(table))
    spec["contract"] = config.contract(spec)
    spec.update(config._fingerprints(spec["contract"]))
    spec["config_id"] = digest(spec)
    return spec


def _dp_contract(case):
    spec = supplement_spec(case.name, Path("run"))
    return dict(schema="soft-supplement-dp-v1", case=case.name, model=case.model,
                tp=case.tp, pp=case.pp, dp=case.dp, gbs=spec["gbs"], padded_vocab_size=152576,
                execution_contract_digest=spec["execution_contract_digest"], rank_mapping=spec["contract"]["rank_mapping"])


def calibrate_supplement_dp(spec, report, commits):
    case = _CASES[spec["supplement_case"]]
    record = dict(_dp_contract(case), q0=report["samples_per_s"], commit=report["commit"],
                  cache_sha256=report["cache_sha256"])
    record.update(dp_exposure.exposure(commits, case.world, dp=case.dp))
    return validate_supplement_dp(case, record)


def validate_supplement_dp(case, record):
    """Validate physical layout and refit the measured ring bandwidth from steps 4..20."""
    required = _dp_contract(case)
    if (any(record.get(k) != v for k, v in required.items()) or len(record["grad_bytes_by_rank"]) != case.world
            or not math.isfinite(record["q0"]) or record["q0"] <= 0):
        raise ValueError("wrong supplement t0, rank mapping or Q0")
    fit = dp_exposure._reduce(record["samples"], record["grad_bytes_by_rank"], None, dp=case.dp)
    if any(record.get(k) != v for k, v in fit.items()):
        raise ValueError("inconsistent supplement DP calibration")
    return record


def _decision_table(case, library, dp, preview):
    """Only the regular planner winner can become a live target."""
    source = _source(case).to_dict()
    if (preview["case"] != case.name or preview["source"] != source or preview["failed"] != sorted(case.victims)
            or preview["calibration_digest"] != digest(library) or preview["dp_digest"] != digest(dp)
            or not preview["safe_headroom"] or not preview["min_copies"]):
        raise ValueError("mismatched or unsafe supplement preview")
    fields = preview["default"]
    target = cp.NonuniformParallelLayout.from_dict(fields["layout"])
    active = set(target.active_ranks)
    survivors = set(range(case.world)) - case.victims
    args = cp.model_args(case.model, preview["mtti"])
    args.global_batch_size = 128 * case.dp
    if (fields["status"] != "selected" or not active <= survivors
            or target.total_num_microbatches != args.global_batch_size
            or not math.isclose(fields["Q"] * fields["predicted_step_s"], args.global_batch_size)):
        raise ValueError("supplement target or batch changed")
    event = _event(case)
    row = dict(fields, **event, active_ranks=sorted(active), idle_ranks=sorted(survivors - active),
               dp_before=case.dp, min_copies=preview["min_copies"], zero_copies=False, feasible=True,
               rank_mapping=rank_mapping(fields["layout"], case.world), q_ratio=fields["Q"] / preview["Q0"],
               headroom_gib=cp.BUDGET - fields["predicted_peak_bytes"] / cp.GIB)
    profile = config.chain_hbm_profile(case.world)
    return dict(supplement_case=case.name, sequence_id="supplement-" + case.name,
                sequence_sha256=digest(event), events=[row], model=case.model, world_size=case.world,
                gbs=args.global_batch_size, tp=case.tp, pp=case.pp, dp=case.dp, padded_vocab_size=152576,
                initial_layout=source, rank_mapping=rank_mapping(source, case.world),
                mtti_s=preview["mtti"], Q0=preview["Q0"], budget_gib=cp.BUDGET, hardware_bytes=cp.HARDWARE_BYTES,
                recovery_profile=profile, recovery_external_bytes=profile["reserve_bytes"],
                recovery_margin_bytes=cp.RECOVERY_MARGIN_BYTES, recovery_limit_bytes=LIMIT,
                model_fingerprint=cp.engine._model_fingerprint(args), calibration_digest=digest(library),
                param_schema_digest=cp.param_schema_digest(cp.parameter_schema(args)),
                global_uniform=True, allow_node0_idle=True, dp_sync=dp)


@contextmanager
def observe_weighting(model, cfg, gbs):
    """Observe one real finalization on each local DDP chunk without touching any tensors."""
    if cfg.average_loss_across_microbatches or cfg.calculate_per_token_loss:
        raise ValueError("expected summed local microbatch losses")
    calls = [[] for _ in model]
    with ExitStack() as stack:
        for chunk, scales in zip(model, calls):
            def record(scale, original=chunk.scale_gradients, log=scales):
                log.append(scale)
                return original(scale)

            stack.enter_context(patch.object(chunk, "scale_gradients", record))
        yield dict(average_loss_across_microbatches=False, calculate_per_token_loss=False, chunk_scales=calls)
    if any(scales != [1 / gbs] for scales in calls):
        raise ValueError("expected exactly one gradient scale of 1/GBS on each chunk")


def transfer_payload(handle, classes):
    """Count the drained migration phase from its actual state dtypes and segments."""
    sizes = {}
    for key in handle.state_keys:
        sizes[key.semantic_id] = sizes.get(key.semantic_id, 0) + key.dtype.itemsize
    sent = received = 0
    for segment in handle.context.plan.segments:
        src, dst = segment.source_rank, segment.target_rank
        if segment.source_class not in classes or src == dst or handle.rank not in (src, dst):
            continue
        amount = segment_bytes(segment, dtype_bytes=sizes[segment.semantic_id])
        if src == handle.rank:
            sent += amount
        else:
            received += amount
    return dict(sent_bytes=sent, received_bytes=received)


def _measured(run, dp):
    summary = read_json(run / "chain_summary.json")
    fault, = summary["faults"]
    seen, participants = set(), set()
    weighted = {1: set(), 21: set()}
    observation = dict.fromkeys(fault["active_ranks"], 0.)
    sent = received = 0
    with (run / "measurements/events.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = parse_json(line)
            if row["event"] == "commit" and row["iteration"] in weighted:
                evidence = row["gradient_weighting"]
                if (evidence["average_loss_across_microbatches"] or evidence["calculate_per_token_loss"]
                        or not evidence["chunk_scales"]
                        or any(scales != [1 / summary["gbs"]] for scales in evidence["chunk_scales"])):
                    raise ValueError("wrong gradient weighting evidence")
                weighted[row["iteration"]].add(row["rank"])
            if row["event"] != "recovery_waves":
                continue
            key = row["rank"], row["phase"]
            if key in seen or row["iteration"] != 21 or row["rank"] not in fault["active_ranks"]:
                raise ValueError("unexpected migration phase or rank")
            seen.add(key)
            observation[row["rank"]] += row["observation_s"]
            sent += row["sent_bytes"]
            received += row["received_bytes"]
            if row["sent_bytes"] or row["received_bytes"]:
                participants.add(row["rank"])
    # Everyone launches donor once if any replica rebuilds. Only rebuilt replicas
    # launch intra. A no-rebuild retirement has no waves and zero wire bytes.
    expected = set()
    if fault["rebuilt_replicas"]:
        expected = {(rank, "donor") for rank in fault["active_ranks"]}
        expected.update((rank, "intra") for rank in fault["active_ranks"]
                        if fault["rank_mapping"][rank][0] in fault["rebuilt_replicas"])
    if seen != expected or sent != received:
        raise ValueError("missing or inconsistent migration evidence")
    if weighted[1] != set(range(summary["world_size"])) or weighted[21] != set(fault["active_ranks"]):
        raise ValueError("missing gradient weighting evidence")
    before = [r["num_microbatches"] for r in summary["initial_layout"]["replicas"]]
    after = [r["num_microbatches"] for r in fault["layout"]["replicas"]]
    return dict(case=dp["case"], gbs=summary["gbs"], q0=summary["t0"]["windows"]["from_4"]["samples_per_s"],
                calibration_q0=dp["q0"], q_post=fault["Q_post"],
                prefix_s=fault["injection_s"] - summary["steps"][20]["start_s"],
                r_wall_s=fault["R_wall_s"], g_rec=fault["G_rec"],
                aftershock_s=fault["aftershock_s"], transfer_s=fault["phases"]["state_transfer_s"],
                observation_s=observation[summary["clock_rank"]], max_rank_observation_s=max(observation.values()),
                transfer_bytes=sent, transfer_ranks=sorted(participants), transfer_rank_count=len(participants),
                gradient_scale=1 / summary["gbs"], gradient_checked_steps=sorted(weighted),
                dp_before=len(before), dp_after=len(after), microbatches_before=before, microbatches_after=after,
                contaminated=fault["contaminated"], idle_ranks=fault["idle_ranks"])


def run_soft(suite, case, directory: Path, samples: Path, library: Path, *, dp_path=None, table=None):
    """Use the chain controller's real job pool, shared sample checks and CPU dry-run."""
    from scripts import chain_run, chain_stages

    if (_CASES.get(case.name) != case or samples.resolve() != CACHE.resolve()
            or len(suite.nodes) < case.world // 8 or (dp_path is None) != (table is None)):
        raise ValueError("invalid supplement case, samples, jobs or table")
    directory = directory.resolve()
    run = directory / "run"
    if run.exists() or (directory / "config").exists():
        raise FileExistsError(directory)
    if dp_path is None:
        spec = supplement_spec(case.name, run)
        path = directory / "config/spec.json"
        write_json(path, spec)
        write_json(path.with_name("layout.json"), spec["contract"]["initial_layout"])
        hosts = ",".join(suite.nodes[:case.world // 8])
        result = chain_run.batch.launcher.run_spec(path, suite.job, hosts, dry_run=suite.dry,
                                                   pool=getattr(suite, "pool", None))
        if suite.dry:
            write_json(directory / "preview.json", result)
            return result
        if result["status"] != "ok":
            chain_stages.failure_excerpt(run)
            raise ValueError(f"supplement t0 failed: {result}")
        report = chain_stages.memory_report(run)
        write_json(directory / "t0.json", report)
        write_json(directory / "dp.json", report["dp_sync"])
        return report
    dp = read_json(dp_path)
    if not suite.dry:
        validate_supplement_dp(case, dp)
        if dp["commit"] != config.source_identity()["commit"] or dp["cache_sha256"] != sha(samples / "cache.json"):
            raise ValueError("supplement t0 commit or cache changed")
    frozen = _decision_table(case, cp.load_library(library, case.model), dp, table)
    job = SimpleNamespace(root=directory.parent, job=suite.job, nodes=suite.nodes, dry=suite.dry,
                          pool=getattr(suite, "pool", None))
    chain_run.measure(job, directory.name, frozen, library.resolve().parent, defer_package=True)
    if suite.dry:
        return read_json(directory / "preview.json")
    result = _measured(run, dp)
    write_json(directory / "soft.json", result)
    return result
