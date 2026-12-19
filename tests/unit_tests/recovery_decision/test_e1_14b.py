"""CPU-only checks for chain E1 calibration, including the independent holdout."""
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
from e1_grid import generate_reduced, model_dims, worker

from experiments.e2e_eval.chain_planner import load_library
from experiments.e2e_eval.planner_cpu.recovery_decision.stack import _model_fingerprint, validate_recovery_startup
from scripts.batch4_cluster import validate_profiles


def _profiles(run, stages):
    layers = stages[-1]["layers"][1]
    for index, stage in enumerate(stages):
        start, end = stage["layers"]
        tp = stage["tp_size"]
        assert len({r // 8 for r in stage["ranks"]}) == 1
        for rank in stage["ranks"]:
            data = []
            for iteration in range(3, 10):
                meta = dict(iter=iteration, rank=rank, replica_id=0, stage_id=index, local_pp_size=len(stages),
                            tp=tp, layer_start=start, layer_end=end, num_microbatches=16,
                            first_stage=int(start == 0), last_stage=int(end == layers))
                cost = 100 + (end - start) * 8000 / tp + (start == 0) * 500 + (end == layers) * 1000
                if "holdout" in run.parent.name:
                    cost *= 2
                data += [dict(meta, phase=phase, microbatch=mb, duration_us=cost * scale, kind="stage_service")
                         for mb in range(16) for phase, scale in (("fwd", 1), ("bwd", 2))]
                data.append(dict(meta, kind="step", wall_us=9e6, stage_pairs=32,
                                 sync_windows=0, reshard_windows=0, dropped_incomplete=0))
            (run / f"profile_rank{rank}.jsonl").write_text("\n".join(map(json.dumps, data)), encoding="utf-8")


@pytest.mark.parametrize("grid,target,nodes,mib,fingerprint", [
    ("8b-control", "8b", 2, 16, "94f2e39aa20230df"),
    ("14b", "14b", 2, 20, "854062fb7f84d1b4"),
    ("32b-control", "32b", 3, 20, "995a5c45071747fb"),
])
def test_e1_14b_grid_and_library(tmp_path, monkeypatch, grid, target, nodes, mib, fingerprint):
    monkeypatch.setattr(os, "environ", dict(os.environ, SLURM_PROCID="0", MASTER_ADDR="127.0.0.1",
                                            DTK_VERSION="dtk2610", HSA_OVERRIDE_GFX_VERSION=""))
    monkeypatch.setattr("e1_grid.check", lambda: None)
    monkeypatch.setattr("e1_grid.subprocess", SimpleNamespace(run=lambda *args, **kwargs: None, DEVNULL=-3))
    dims = model_dims(grid)
    model = _model_fingerprint(dims)
    assert model == fingerprint and dims.padded_vocab_size == 152576
    paths = generate_reduced(tmp_path / "grid", 30.6, grid)
    assert len(paths) == 5
    (tmp_path / "layouts.txt").write_text("\n".join(paths), encoding="utf-8")
    runs = []
    for layout in map(Path, paths):
        for rep in ([1] if layout.parent.name.startswith("holdout-") else [1, 2]):
            run = tmp_path / "raw" / layout.parent.name / f"r{rep}"
            runs.append(run)
            worker(layout, run, 10)
            context = json.loads((run / "context.json").read_text(encoding="utf-8"))
            argv = context["argv"]
            for key, value in [("recompute-granularity", "full"), ("nonuniform-overlap-grad-reduce", "off"),
                               ("global-batch-size", "16"), ("num-layers", str(dims.num_layers)),
                               ("hidden-size", str(dims.hidden_size))]:
                assert argv.count("--" + key) == 1 and argv[argv.index("--" + key) + 1] == value
            assert context["model_name"] == target and context["nodes"] == nodes
            if target != "14b":
                assert argv[argv.index("--padded-vocab-size") + 1] == "152576"
            assert context["stages"][0]["ranks"][0] == 0
            assert context["stages"][-1]["layers"][1] == dims.num_layers
            _profiles(run, context["stages"])
            validate_profiles(run, layout, nodes)
            (run / "train.log").write_text(
                f"recovery calibration miss (build): calibration_{model}_{context['hw_digest']}.json\n"
                "overlap_grad_reduce .... False\ntiming_log_level .... 2\nrecompute_granularity .... full\n"
                "recompute_method .... uniform\nrecompute_num_layers .... 1\nglobal_batch_size .... 16\n")
            (run / "done").touch()
    assert len(runs) == 9
    fit = fit_grid(tmp_path)
    assert fit["diagnostic_priors"] is None
    assert fit["compute"]["bwd"]["theta_us_per_layer"] == pytest.approx(
        {str(tp): 16000 / tp for tp in (1, 2, 4, 8)})
    assert fit["holdout_stage_median_relative_error"] == pytest.approx(0.5)
    pairs = {f"{i}->{j}": 10 for i in range(16) for j in range(16) if i != j}
    probe = dict(world=16, world_connect_s=1, mbytes=mib, rank_to_node=["a"] * 8 + ["b"] * 8,
                 throughput_unit="GiB/s", hw_env=context["hardware_env"], single_pair_idle_gb_s=pairs,
                 pair_latency_us=pairs, boundary_payload_bytes=mib * 2**20, boundary_broadcast_us={"2": 2, "4": 3, "8": 5})
    comm = section_comm(probe)
    timer = {run.relative_to(tmp_path).as_posix(): audit_run(run, comm) for run in runs}
    pg = tmp_path / "pg.log"
    pg.write_text("\n".join(f"[probe-pg-cost] rank={r} members={s} round={n} rccl={r+1}ms"
                            for s in (2, 4, 8) for n in range(3) for r in range(s)))

    def dump(name, data):
        path = tmp_path / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    opts = SimpleNamespace(e1_fit_json=dump("fit.json", fit), seq_length=2048, micro_batch_size=1, impl="local",
                           timer_diff_json=dump("timer.json", timer), p2p_bw_json=dump("probe.json", probe),
                           pg_cost_log=pg, recovery_measurement=[], world_probe_json=[], root=tmp_path / "library")
    library_file = build(opts)
    if os.name == "posix":
        assert library_file.stat().st_mode & 0o444 == 0o444
    library = json.loads(library_file.read_text(encoding="utf-8"))
    assert library["model_name"] == target and library["workload"]["nodes"] == nodes
    assert library["provenance"]["dp_gradient_sync"] == library["provenance"]["cross_layout_sync"] == "prior"
    assert library["workload"]["dp"] == 1
    holdout = f"holdout-{nodes}n-{target}-E"
    assert library["reduced_holdout"]["layout"] == holdout
    timer[f"raw/{holdout}/r1"]["median_wall_minus_compute_us"] = -1e12
    dump("timer.json", timer)
    assert json.loads(build(opts).read_text(encoding="utf-8"))["pipeline"] == library["pipeline"]
    dims.recovery_calibration_mode = "require"
    dims.recovery_calibration_root = str(opts.root)
    dims.recovery_mtti_seconds = 600
    validate_recovery_startup(dims)
    assert dims.recovery_calibration_data == library
    # A CPU control host need not have the training container's DTK settings.
    monkeypatch.setenv("DTK_VERSION", "cpu-host")
    assert load_library(opts.root, target) == library
    monkeypatch.setenv("DTK_VERSION", "dtk2610")
    dump("probe.json", dict(probe, boundary_payload_bytes=(36 - mib) * 2**20))
    with pytest.raises(ValueError, match="activation broadcasts"):
        build(opts)
    (runs[0] / "profile_rank15.jsonl").write_text("")
    with pytest.raises(ValueError, match="empty profile"):
        validate_profiles(runs[0], Path(paths[0]), nodes)
    with pytest.raises(ValueError, match="expected profile iterations"):
        fit_grid(tmp_path)
