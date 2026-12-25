"""GPU-free contract, timing evidence and SOFT launch checks for the supplement."""
import json
from types import SimpleNamespace as NS

import pytest

from experiments.e2e_eval import config
from experiments.e2e_eval import supplement_soft as soft
from experiments.e2e_eval.shared_samples import applies
from scripts.chain_stages import memory_report


@pytest.mark.parametrize("name", ["tp-8b", "pp-8b", "pp-32b", "dp-14b", "alt-14b-128-t4"])
def test_supplement_t0_and_chain(tmp_path, monkeypatch, name):
    c = soft._CASES[name]
    job = NS(nodes=[f"n{i}" for i in range(c.world // 8)], job="123", dry=True)
    lib = tmp_path / "calibration.json"
    dp = tmp_path / "dp.json"
    config.write_json(dp, {})
    monkeypatch.setattr(soft.cp, "load_library", lambda *a: {})
    initial = soft._source(c).to_dict()
    # A launch fixture only. Keep the intact replica, retire the damaged one.
    replica = dict(initial["replicas"][1], num_microbatches=c.dp * 128)
    target = dict(version=2, replicas=[replica])
    winner = dict(status="selected", layout=target, predicted_peak_bytes=2**30, predicted_recovery_peak_bytes=2**31,
                  predicted_step_s=10, Q=128*c.dp/10)
    table = dict(case=name, source=initial, default=winner, failed=sorted(c.victims), min_copies=1,
                 safe_headroom=True, mtti=1200 if c.world == 128 else 2400, Q0=30,
                 dp_digest=config.digest({}), calibration_digest=config.digest({}))
    for stage in ("t0", "chain"):
        root = tmp_path / stage
        plan = soft.run_soft(job, c, root, soft.CACHE, lib, **(dict(table=table, dp_path=dp) if stage == "chain" else {}))
        spec = config.read_json(root / "config/spec.json")
        argv = plan["training_argv"]
        assert argv[argv.index("--make-vocab-size-divisible-by")+1] == ("256" if c.tp == 4 else "512")
        assert argv[argv.index("--lr-decay-iters")+1] == ("164" if c.world == 128 else "92")
        assert len(plan["attempt"]["physical_ranks"]) == c.world
        assert applies(spec) and spec["gbs"] == 128 * c.dp and spec["contract"]["initial_layout"] == initial
        assert not spec["overlap_grad_reduce"] and "NCCL_MAX_NCHANNELS" not in plan["environment"]
        assert spec["checkpoint_interval"] == 0 and "--save" not in argv
        if stage == "t0":
            assert spec["train_iters"] == 20 and not spec["faults"]
            with pytest.raises(ValueError, match="supplement t0"):
                config.validate_spec(dict(spec, train_iters=19))
        else:
            assert spec["train_iters"] == 29
            assert spec["faults"] == [dict(event_id=0, iteration=20, offset=soft.OFFSET, kill_ranks=sorted(c.victims))]
            frozen = config.read_json(root / "run/table.json")
            frozen["events"][0]["offset"] = 0.5
            with pytest.raises(ValueError, match="wrong supplementary chain"):
                config.chain_spec(root / "run", frozen, lib.parent)
    with pytest.raises(ValueError, match="unsafe supplement"):
        soft.run_soft(job, c, tmp_path / "bad", soft.CACHE, lib, dp_path=dp, table=dict(table, safe_headroom=False))


def test_nonuniform_t0_dp_measurement(tmp_path):
    case = soft._CASES["dp-14b"]
    spec = soft.supplement_spec(case.name, tmp_path)
    meta = tmp_path / "measurements"
    batches = [[[i, 2048, "row"] for i in range(n*128, (n+1)*128)] for n in range(40)]
    config.write_json(tmp_path / "spec.json", spec)
    config.write_json(tmp_path / "provenance.json", dict(source=dict(commit="a"*40, dirty=False)))
    config.write_json(tmp_path / "shared_samples.json", dict(cache_sha256="b"*64, batch_sha256=list(map(config.digest, batches))))
    config.write_json(meta / "measurements.json", dict(status="ok", config_id=spec["config_id"], overlap_grad_reduce=False))
    with (meta / "events.jsonl").open("w") as stream:
        for rank, location in enumerate(spec["contract"]["rank_mapping"]):
            def emit(kind, **extras):
                print(json.dumps(dict(rank=rank, attempt=0, event=kind, **extras)), file=stream)

            emit("runtime", hostname=str(rank//8), physical_rank=rank, local_device=rank%8, memory_bytes=64*2**30)
            emit("train_ready", setup_peak_allocated_bytes=8, setup_peak_reserved_bytes=16)
            for step in range(1, 21):
                emit("commit", iteration=step, skipped=False, recovery=False, consumed_samples=256*step, loss=2,
                     peak_allocated_bytes=32, peak_reserved_bytes=48, rank_location=location, padded_vocab_size=152576,
                     learning_rate=1e-5, wall_ns=step*10**9, interval_start_s=step-1, interval_end_s=step,
                     commit_interval_s=1, dp_sync=dict(ready_s=.25, done_s=.5, grad_bytes=2048 if rank == 27 else 1024),
                     samples=batches[(step-1)*2+location[0]] if location[1:] == [0, 0] else [])
    dp = memory_report(tmp_path)["dp_sync"]
    assert (dp["tp"], dp["pp"], dp["dp"], dp["q0"]) == (2, 14, 2, 256)
    assert dp["bandwidth_bytes_per_s"] == 8192 and dp["max_grad_ranks"] == [27]
    with pytest.raises(ValueError, match="inconsistent"):
        soft.validate_supplement_dp(case, dict(dp, bandwidth_bytes_per_s=1))
    with pytest.raises(ValueError, match="wrong supplement"):
        soft.validate_supplement_dp(soft._CASES["pp-32b"], dp)


def test_gradient_weighting_restores_original_even_on_mismatch():
    calls = []
    model = NS(scale_gradients=calls.append)
    cfg = NS(average_loss_across_microbatches=False, calculate_per_token_loss=False)
    with soft.observe_weighting([model], cfg, 256) as evidence:
        model.scale_gradients(1 / 256)
    assert calls == [1 / 256] and evidence["chunk_scales"] == [calls]
    with pytest.raises(ValueError, match="1/GBS"):
        with soft.observe_weighting([model], cfg, 256):
            model.scale_gradients(1 / 85)
    assert model.scale_gradients == calls.append
    cfg.average_loss_across_microbatches = True
    with pytest.raises(ValueError, match="summed"):
        with soft.observe_weighting([model], cfg, 256):
            pass


def test_drained_payload_excludes_self_counts_each_phase_once(tmp_path):
    keys = [NS(semantic_id="weight", dtype=NS(itemsize=n)) for n in (2, 4, 4, 4)]
    def segment(src, dst, kind):
        return NS(semantic_id="weight", source_rank=src, target_rank=dst, source_class=kind,
                  logical_shape=(100, 6), partition_dim=0, reduced_axis_length=3, partition_stride=2)

    plan = NS(segments=[segment(2, 2, "self"), segment(1, 2, "donor"), segment(2, 3, "intra")])
    handle = NS(context=NS(plan=plan), state_keys=keys)
    fault = dict(layout={"replicas": [{"num_microbatches": 256}]}, active_ranks=[1, 2, 3], idle_ranks=[],
                 rebuilt_replicas=[0], rank_mapping=[None, [0], [0], [0]],
                 injection_s=31, actual_offset_s=.975, G_rec=256, Q_post=25.6, R_wall_s=12,
                 phases={"state_transfer_s": .5}, aftershock_s=[10, 11], contaminated=False)
    summary = dict(gbs=256, world_size=4, clock_rank=1, initial_layout=fault["layout"], faults=[fault],
                   t0=dict(windows=dict(from_4=dict(samples_per_s=29))),
                   steps=[None]*20 + [{"start_s": 30}])
    config.write_json(tmp_path / "chain_summary.json", summary)
    meta = tmp_path / "measurements"
    meta.mkdir()
    evidence = dict(average_loss_across_microbatches=False, calculate_per_token_loss=False, chunk_scales=[[1/256]])
    commits = "".join(json.dumps(dict(event="commit", iteration=i, rank=r, gradient_weighting=evidence)) + "\n"
                      for i, ranks in ((1, range(4)), (21, fault["active_ranks"])) for r in ranks)
    with (meta / "events.jsonl").open("w") as f:
        f.write(commits)
        for rank in fault["active_ranks"]:
            handle.rank = rank
            for phase in ("intra", "donor"):
                payload = soft.transfer_payload(handle, {phase, "self"})
                print(json.dumps(dict(event="recovery_waves", iteration=21, rank=rank, phase=phase,
                                      observation_s=rank * .001, **payload)), file=f)
    result = soft._measured(tmp_path, dict(q0=28, case="dp-14b"))
    assert result["transfer_bytes"] == 2 * 3 * 6 * 2 * 14 and result["transfer_rank_count"] == 3
    assert result["prefix_s"] == 1 and result["r_wall_s"] == 12 and result["q_post"] == 25.6
    assert result["q0"] == 29 and result["calibration_q0"] == 28
    assert result["observation_s"] == .002 and result["max_rank_observation_s"] == .006
    (meta / "events.jsonl").write_text(commits)
    with pytest.raises(ValueError, match="missing or inconsistent"):
        soft._measured(tmp_path, dict(q0=28, case="dp-14b"))
    fault["rebuilt_replicas"] = []
    config.write_json(tmp_path / "chain_summary.json", summary)
    assert soft._measured(tmp_path, dict(q0=28, case="dp-14b"))["transfer_bytes"] == 0
