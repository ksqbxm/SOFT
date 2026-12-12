"""Exercise the grid → fit → timer audit → 8B library with synthetic device records."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

from build_calibration_library import build, group_costs, section_comm
from check_timer_diff import audit_run
from e1_fit import fit_grid
from e1_grid import generate, worker
from megatron.core.recovery_decision.calibration import hw_digest

from hcu_megatron.features_manager.nonuniform.nonuniform_recovery_engine import (
    _model_fingerprint, calibration_library_path_for_args)


def dump(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_grid_fit_audit_and_runtime_path(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_COMPILE_DISABLE", "1")
    hw = hw_digest(seq_length=2048, micro_batch_size=1)
    dims = dict(num_layers=36, hidden_size=4096, ffn_hidden_size=12288, num_attention_heads=32,
                num_query_groups=8, kv_channels=128, padded_vocab_size=152064)
    model = _model_fingerprint(SimpleNamespace(**dims))
    paths = generate(tmp_path / "grid", 60)
    (tmp_path / "layouts.txt").write_text("\n".join(paths), encoding="utf-8")
    for path in map(Path, paths):
        name = path.parent.name
        nodes = int(name.split("-")[1][0])
        run = tmp_path / "raw" / name / "r1"
        run.mkdir(parents=True)
        (run / "done").touch()
        (run / "train.log").write_text(f"recovery calibration miss (build): /work/calibration_{model}_{hw}.json")

        dump(run / "context.json", dict(layout=name, nodes=nodes, compile_disable="1", hw_digest=hw))
        for replica in json.loads(path.read_text())["replicas"]:
            stages = replica["stages"]
            for i, stage in enumerate(stages):
                assert len({r // 8 for r in stage["ranks"]}) == 1
                a, b = stage["layers"]
                tp = stage["tp_size"]
                mb = replica["num_microbatches"]
                service = (b-a) * 20 / tp + 1 + (i == 0) * 7 / tp + (i == len(stages)-1) * 19 / tp
                for rank in stage["ranks"]:
                    meta = dict(iter=4, rank=rank, stage_id=i, replica_id=replica["replica_id"], tp=tp,
                                layer_start=a, layer_end=b, first_stage=int(i == 0),
                                last_stage=int(i == len(stages)-1), num_microbatches=mb,
                                local_pp_size=len(stages))
                    lines = [dict(meta, kind="stage_service", phase=phase, microbatch=j,
                                  duration_us=service * cost)
                             for phase, cost in (("fwd", 1), ("bwd", 2)) for j in range(mb)]
                    lines.append(dict(meta, kind="step", wall_us=1e6, dropped_incomplete=0))
                    (run / f"profile_rank{rank}.jsonl").write_text(
                        "\n".join(map(json.dumps, lines)), encoding="utf-8")
    fits = fit_grid(tmp_path)
    assert fits["compute"]["bwd"]["delta_L_us"]["8"] == pytest.approx(2 * 19 / 8)
    assert fits["holdout_stage_max_relative_error"] < 1e-10
    p2p = dict(world=4, world_connect_s=1, rank_to_node=["a", "a", "b", "b"],
               throughput_unit="GiB/s",
               hw_env={k: os.environ.get(k, "") for k in
                       ("HSA_OVERRIDE_GFX_VERSION", "DTK_VERSION", "TORCH_COMPILE_DISABLE")})
    pairs = {f"{i}->{j}": (4 if i // 2 == j // 2 else 1) for i in range(4) for j in range(4) if i != j}
    p2p.update(single_pair_idle_gb_s=pairs, pair_latency_us={k: 2 for k in pairs})
    p2p.update(boundary_payload_bytes=2**24, boundary_broadcast_us={"2": 900.0})
    comm = section_comm(p2p)
    assert comm["boundary_broadcast_us"] == {"2": 900.0}
    assert comm["p2p_intra_bytes_per_s"] == 4 * 2**30 and comm["p2p_inter_bytes_per_s"] == 2**30
    timer = audit_run(next((tmp_path / "raw").glob("holdout-*/*")), comm)
    assert timer["steps"] == 1 and 0 < timer["median_compute_ratio"] < 1
    pg = tmp_path / "pg.log"
    pg.write_text("\n".join(f"[probe-pg-cost] rank={r} members={size} round={n} rccl={r+1}ms"
                            for size in (2, 4, 8) for n in range(3) for r in range(8)))
    opts = SimpleNamespace(seq_length=2048, micro_batch_size=1, num_layers=36, kv_channels=128,
                           hidden_size=4096, ffn_hidden_size=12288, num_attention_heads=32,
                           num_query_groups=8, padded_vocab_size=152064, impl="local",
                           root=tmp_path / "library", recovery_calibration_root=str(tmp_path / "library"),
                           e1_fit_json=dump(tmp_path / "fit.json", fits), pg_cost_log=pg,
                           timer_diff_json=dump(tmp_path / "timer.json", {"h": timer}),
                           p2p_bw_json=dump(tmp_path / "p2p.json", p2p), world_probe_json=[],
                           recovery_measurement=[])
    initial = json.loads(build(opts).read_text())["recovery"]
    assert "recovery_step_s" not in initial
    run = tmp_path / "soft-8b-single_gpu-r0"
    measurements = run / "measurements"
    measurements.mkdir(parents=True)
    env = {"TORCH_COMPILE_DISABLE": "1", "NU_RECOVERY_WAVE_MB": "64", "NU_RECOVERY_SYNC_WAVES": "0"}
    dump(run / "spec.json", dict(config_id="fixture", world_size=32, env=env))
    sample = dict(status="ok", method="soft", model_name="8b", case_id="single_gpu", config_id="fixture",
                  world_size=32, recoveries=[dict(phases_disjoint=True, recovery_credit_steps=1, recovery_step_s=6)])
    opts.recovery_measurement = [dump(measurements / "measurements.json", sample)]
    path = build(opts)
    assert path == Path(calibration_library_path_for_args(opts))
    rec = json.loads(path.read_text())["recovery"]
    assert rec["recovery_step_s_by_size"] == {"32": 6}
    assert rec["world_connect_s_by_size"] == {"4": 1}
    assert rec["group_create_s_by_size"]["8"] == .008
    assert rec["recovery_step_s"] == 6
    dump(opts.recovery_measurement[0], dict(sample, case_id="continuous4"))
    with pytest.raises(ValueError, match="matching successful"):
        build(opts)
    dump(opts.recovery_measurement[0], sample)
    wrong = dict(fits, model_fingerprint="wrong")
    dump(opts.e1_fit_json, wrong)
    with pytest.raises(ValueError, match="runtime model fingerprint"):
        build(opts)
    dump(opts.e1_fit_json, fits)
    monkeypatch.setenv("TORCH_COMPILE_DISABLE", "0")
    assert path != Path(calibration_library_path_for_args(opts))
    with pytest.raises(ValueError, match="fingerprints"):
        build(opts)


def test_reject_missing_measurement_rows():
    with pytest.raises(ValueError, match="missing PG member"):
        group_costs("[probe-pg-cost] rank=0 members=2 round=0 rccl=10ms")
    with pytest.raises(ValueError, match="ordered pair"):
        section_comm(dict(world=2, rank_to_node=["a", "b"], throughput_unit="GiB/s",
                          single_pair_idle_gb_s={}, pair_latency_us={}))


def test_grid_worker_uses_formal_8b_dimensions_in_build_mode(tmp_path, monkeypatch):
    layout = dump(tmp_path / "layout.json", {"replicas": [{"stages": [{"tp_size": 8}]}]})
    cmd = []
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setenv("SLURM_PROCID", "0")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setattr("e1_grid.subprocess.run", lambda argv, **kwargs: cmd.extend(argv))
    worker(layout, tmp_path / "rep", 10)
    assert cmd[cmd.index("--padded-vocab-size") + 1] == "152064"
    assert cmd[cmd.index("--seq-length") + 1] == "2048"
    assert cmd[cmd.index("--recovery-calibration-mode") + 1] == "build"
    assert os.environ["TORCH_COMPILE_DISABLE"] == "1"
