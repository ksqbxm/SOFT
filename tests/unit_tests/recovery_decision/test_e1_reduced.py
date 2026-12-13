"""Exercise the 7-run reduced E1 fit, independent D score and require path on CPU."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

from build_calibration_library import build, section_comm
from check_timer_diff import audit_run
from e1_fit import fit_grid
from e1_grid import generate_reduced, worker
from megatron.core.recovery_decision.calibration import hw_digest

from experiments.e2e_eval.config import INDEX_CACHE
from hcu_megatron.features_manager.nonuniform.nonuniform_recovery_engine import (
    _model_fingerprint, validate_recovery_startup)
from scripts.batch4_cluster import validate_profiles


def test_reduced_grid_and_holdout(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", dict(os.environ, SLURM_PROCID="0", MASTER_ADDR="127.0.0.1",
                                            DTK_VERSION="dtk2610", TORCH_COMPILE_DISABLE="1",
                                            HSA_OVERRIDE_GFX_VERSION="", SOFT_INDEX_CACHE_POLICY="build"))
    monkeypatch.setattr("e1_grid.check", lambda: None)
    commands = []
    monkeypatch.setattr("e1_grid.subprocess.run", lambda argv, **kw: commands.append(argv))
    hardware = hw_digest(seq_length=2048, micro_batch_size=1)
    dims = SimpleNamespace(num_layers=36, hidden_size=4096, ffn_hidden_size=12288, num_attention_heads=32,
                           num_query_groups=8, kv_channels=128, padded_vocab_size=152064,
                           seq_length=2048, micro_batch_size=1, impl="local")
    model = _model_fingerprint(dims)
    paths = generate_reduced(tmp_path / "grid", 36)
    (tmp_path / "layouts.txt").write_text("\n".join(paths), encoding="utf-8")
    runs = []
    for path in map(Path, paths):
        for rep in ([1] if path.parent.name.startswith("holdout-") else [1, 2]):
            run = tmp_path / "raw" / path.parent.name / f"r{rep}"
            runs.append(run)
            worker(path, run, 10)
            cmd = commands[-1]
            assert cmd[cmd.index("--master-port") + 1] == "0" and str(run / "rendezvous.json") in cmd
            assert cmd[cmd.index("--data-cache-path") + 1] == INDEX_CACHE
            assert cmd[cmd.index("--nonuniform-overlap-grad-reduce") + 1] == "on"
            (run / "done").touch()
            (run / "train.log").write_text(
                f"recovery calibration miss (build): calibration_{model}_{hardware}.json\n"
                "overlap_grad_reduce .... True\ntiming_log_level .... 2\n", encoding="utf-8")
            stages = json.loads(path.read_text())["replicas"][0]["stages"]
            assert 0 in (stages[0]["ranks"][0], stages[-1]["ranks"][0])
            if path.parent.name == "fitting-2n-B":
                assert [stage["ranks"] for stage in stages] == [
                    [0, 1], [6], [7], [2, 3], list(range(8, 16)), [4, 5]]
                assert [stage["layers"] for stage in stages] == [
                    [0, 5], [5, 7], [7, 10], [10, 15], [15, 31], [31, 36]]
            for i, stage in enumerate(stages):
                a, b = stage["layers"]
                first, last = int(a == 0), int(b == 36)
                tp = stage["tp_size"]
                assert len({r // 8 for r in stage["ranks"]}) == 1
                for rank in stage["ranks"]:
                    lines = []
                    for iteration in range(3, 10):
                        meta = dict(iter=iteration, rank=rank, stage_id=i, replica_id=0, tp=tp,
                                    layer_start=a, layer_end=b, first_stage=first, last_stage=last,
                                    num_microbatches=32, local_pp_size=len(stages))
                        service = (b-a) * {1: 10000, 2: 5200, 4: 3250, 8: 2600}[tp] + 500 + first*2000 + last*4000
                        lines.extend(dict(meta, kind="stage_service", phase=phase, microbatch=j,
                                          duration_us=service * k if j != 31 else 1e6)
                                     for phase, k in (("fwd", 1), ("bwd", 1.6)) for j in range(32))
                        lines.append(dict(meta, kind="step", wall_us=9e6, stage_pairs=64,
                                          sync_windows=0, reshard_windows=1, dropped_incomplete=1))
                    (run / f"profile_rank{rank}.jsonl").write_text("\n".join(map(json.dumps, lines)))
            validate_profiles(run, path, len({r for s in stages for r in s["ranks"]}) // 8)
    assert len(commands) == 7
    # A valid rank 0 must not hide a truncated peer or missing iteration.
    b = runs[2]
    b_layout = Path(paths[1])
    rank15 = b / "profile_rank15.jsonl"
    original = rank15.read_text()
    rank15.write_text("")
    with pytest.raises(ValueError, match="empty profile"):
        validate_profiles(b, b_layout, 2)
    rank15.write_text("\n".join(line for line in original.splitlines() if json.loads(line)["iter"] != 6))
    with pytest.raises(ValueError, match="expected profile iterations"):
        validate_profiles(b, b_layout, 2)
    rank15.write_text(original)
    fit = fit_grid(tmp_path)
    assert len(fit["diagnostic_priors"]["samples"]) == 7
    assert fit["compute"]["fwd"]["theta_us_per_layer"]["1"] == pytest.approx(10000)
    pairs = {f"{i}->{j}": 10 for i in range(16) for j in range(16) if i != j}
    p2p = dict(world=16, world_connect_s=1, rank_to_node=["a"]*8 + ["b"]*8, throughput_unit="GiB/s",
               hw_env={key: os.environ[key] for key in ("HSA_OVERRIDE_GFX_VERSION", "DTK_VERSION", "TORCH_COMPILE_DISABLE")},
               single_pair_idle_gb_s=pairs, pair_latency_us=pairs, boundary_payload_bytes=2**24,
               boundary_broadcast_us={"2": 50, "4": 100, "8": 150})
    comm = section_comm(p2p)
    timer = {run.relative_to(tmp_path).as_posix(): audit_run(run, comm) for run in runs}
    pg = tmp_path / "pg.log"
    pg.write_text("\n".join(f"[probe-pg-cost] rank={r} members={s} round={n} rccl={r+1}ms"
                            for s in (2, 4, 8) for n in range(3) for r in range(s)))

    def dump(name, data):
        path = tmp_path / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    opts = SimpleNamespace(**vars(dims), e1_fit_json=dump("fit.json", fit),
                           timer_diff_json=dump("timer.json", timer), p2p_bw_json=dump("p2p.json", p2p),
                           pg_cost_log=pg, recovery_measurement=[], world_probe_json=[], root=tmp_path / "library")
    library = json.loads(build(opts).read_text())
    assert "resident_fraction" not in library.get("memory", {})
    assert library["reduced_holdout"]["observed_profile_s"] == pytest.approx(9)
    timer["raw/holdout-2n-D/r1"]["median_wall_minus_compute_us"] = -1e12
    dump("timer.json", timer)
    assert json.loads(build(opts).read_text())["pipeline"] == library["pipeline"]
    dims.recovery_calibration_mode = "require"
    dims.recovery_calibration_root = str(opts.root)
    dims.recovery_mtti_seconds = 14400
    validate_recovery_startup(dims)
    assert dims.recovery_calibration_data["compute"] == fit["compute"]
    evidence = tmp_path / "fixed" / "measurements"
    evidence.mkdir(parents=True)
    for spec, measurement in (({"pin_resihp": "equal"}, {}), ({}, {"pin_resihp": "optimal"})):
        dump("fixed/spec.json", spec)
        opts.recovery_measurement = [dump("fixed/measurements/measurements.json", measurement)]
        with pytest.raises(ValueError, match="independent holdout"):
            build(opts)
    (runs[0] / "done").unlink()
    with pytest.raises(ValueError, match="repeats"):
        fit_grid(tmp_path)
