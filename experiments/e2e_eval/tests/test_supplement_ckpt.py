"""CPU contract checks for native paired experiments."""

import json
import math
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from experiments.e2e_eval import supplement_ckpt as native
from experiments.e2e_eval import supplement_ckpt_worker as worker
from experiments.e2e_eval.supplement_preview import CASES


def _plan(tmp_path, name="tp-8b"):
    case = next(c for c in CASES if c.name == name)
    return native.dry_plan(case, tmp_path, tmp_path / "samples")


@pytest.mark.parametrize("name", ["tp-8b", "tp-14b", "pp-8b", "pp-32b", "dp-14b",
                                  "alt-14b-128", "alt-14b-128-t4"])
def test_native_branches(tmp_path, name):
    plan = _plan(tmp_path, name)
    dims = plan["training"]["model"]
    for label, phase in plan["phases"].items():
        argv = phase["argv"]
        assert "--overlap-grad-reduce" not in argv and "--nonuniform-parallel-layout" not in argv
        assert "--sequence-parallel" not in argv and "--async-save" not in argv
        assert argv[argv.index("--ckpt-format")+1] == "torch"
        assert int(argv[argv.index("--lr-decay-iters")+1]) == (164 if plan["world"] == 128 else 92)
        assert int(argv[argv.index("--make-vocab-size-divisible-by")+1]) * dims["tp"] == 1024
        assert int(argv[argv.index("--global-batch-size")+1]) == plan["gbs"]
        assert ("--save" in argv) == (label == "prefix")
        assert ("--load" in argv) == (label != "prefix")
        if label == "prefix":
            assert argv[argv.index("--save-interval")+1] == "20"
        else:
            assert argv[argv.index("--ckpt-step")+1] == "20"
            assert "--exit-on-missing-checkpoint" in argv
        layout = argv[argv.index("--pipeline-model-parallel-layout")+1]
        assert layout.count("|") == dims["pp"]-1 and layout.count("t") == dims["layers"]
        assert layout.startswith("E") and layout.endswith("L")
        if name == "tp-8b":
            assert [r.count("t") for r in layout.split("|")] == [5]*7 + [1]
        world = len(phase["physical_ranks"])
        active = [worker.worker_rank(phase, i) for i in range(math.ceil(world/8)*8)]
        assert active == [None]*(4 if label == "half" and plan["world"] == 56 else 0) + list(range(world))
        assert phase["physical_ranks"][phase["clock"]] == plan["clock_physical_rank"]
        if label == "half":
            assert world == plan["world"]//2
            assert set(plan["victims"]).isdisjoint(phase["physical_ranks"])


def _streams(plan, phase):
    data = []
    hashes = []
    for b in range(29 * plan["gbs"] // 128):
        hashes.append(native.cfg.digest([[i, 2048, "x"] for i in range(b*128, (b+1)*128)]))
    physical = plan["phases"][phase]["physical_ranks"]
    model = plan["training"]["model"]
    width = model["tp"] * model["pp"]
    dp = len(physical) // width
    for rank in range(len(physical)):
        location = plan["rank_mapping"][rank]
        rows = [dict(event="identity", node="node", boot="boot"),
                dict(event="training_ready", rank_location=location, padded_vocab_size=152576),
                dict(event="save" if phase == "prefix" else "load", iteration=20, duration_s=5.)]
        for i in (range(1, 21) if phase == "prefix" else range(21, 27)):
            samples = [[j, 2048, "x"] for j in range((i-1)*256+location[0], i*256, dp)]
            rows.append(dict(event="commit", iteration=i, consumed=i*256, end_s=100+i*4,
                             loss=1.2, duration_s=4., samples=samples if location[1:] == [0, 0] else []))
        rows.extend([dict(event="world_end", duration_s=1.),
                     dict(event="training_groups_end", duration_s=2.),
                     dict(event="state", scheduler_samples=5120, lr=1e-5,
                          sampled_main_m_v_sha256=str(rank % width), duration_s=.01)])
        if phase == "prefix":
            rows.append(dict(event="fault", iteration=21, victim=rank in plan["victims"],
                             injection_s=186.25, start_s=185.25, timer_start_s=185.25,
                             prefix_microbatches=25, reference_step_s=4., safe_point_s=186.5,
                             partial_samples=[[5120 + location[0] + j * dp, 2048, "x"]
                                              for j in range(25)] if location[1:] == [0, 0] else []))
        data.append(rows)
    return data, hashes


def test_interrupted_native_prefix(tmp_path):
    plan = _plan(tmp_path)
    streams, hashes = _streams(plan, "prefix")
    rows = native._validate(plan, "prefix", streams, hashes)
    assert rows[-1]["discarded_batch_sha256"] == native.cfg.digest([[5120+i, 2048, "x"] for i in range(50)])
    streams[0][-1]["partial_samples"][0][0] += 2
    with pytest.raises(ValueError, match="sample prefix"):
        native._validate(plan, "prefix", streams, hashes)
    streams[0][-1]["injection_s"] = 185.26
    with pytest.raises(ValueError, match="timer"):
        native._validate(plan, "prefix", streams, hashes)


def test_counters_strided_witness_and_restart_clock(tmp_path):
    plan = _plan(tmp_path)
    for phase in ("hot", "half"):
        streams, hashes = _streams(plan, phase)
        commits = native._validate(plan, phase, streams, hashes)
        prefix = dict(boot="boot", node="node", fault=dict(injection_s=50.), save_s=2., q0=128., prefix_s=.7)
        result = native._branch(plan, prefix, phase, streams, commits, excluded_s=20.)
        assert result["r_wall_s"] == 114.
        assert result["aftershock_s"] == [4., 4.]
        assert result["q_post"] == 64. and result["g_rec"] == 256
        with pytest.raises(ValueError, match="clock"):
            native._branch(plan, dict(prefix, boot="other"), phase, streams, commits, 0.)
        expected = native._audit(streams, plan)["saved_shards"]
        native._audit(streams, plan, expected)
        streams[0][-1]["sampled_main_m_v_sha256"] = "different"
        with pytest.raises(ValueError, match="loaded state"):
            native._audit(streams, plan, expected)
        streams[0][3]["samples"][0][0] += 1
        with pytest.raises(ValueError, match="sample IDs"):
            native._validate(plan, phase, streams, hashes)
        streams[0][2]["iteration"] = 19
        with pytest.raises(ValueError, match="load iteration"):
            native._validate(plan, phase, streams, hashes)


def test_native_manifest(tmp_path):
    plan = _plan(tmp_path, "pp-32b")
    root = tmp_path / "checkpoints"
    root.mkdir()
    (root / "latest_checkpointed_iteration.txt").write_text("20")
    for tp in range(2):
        for pp in range(14):
            d = root / f"iter_0000020/mp_rank_{tp:02d}_{pp:03d}"
            d.mkdir(parents=True)
            (d / "model_optim_rng.pt").write_bytes(b"torch")
    m = native._manifest(plan)
    assert m["bytes"] == 28*5 and len(m["shards"]) == 28
    (d / "model_optim_rng.pt").write_bytes(b"different")
    assert native._manifest(plan)["metadata_sha256"] != m["metadata_sha256"]


def test_state_witness_detects_corrupted_adam_moment(tmp_path):
    torch = pytest.importorskip("torch")
    x = torch.nn.Parameter(torch.ones(32))
    adam = torch.optim.AdamW([x], lr=1e-5)
    for _ in range(20):
        x.grad = torch.ones_like(x)
        adam.step()
    scheduler = SimpleNamespace(num_steps=20 * 256)

    def witness(optimizer):
        checkpoint = dict(opt_param_scheduler=scheduler, optimizer=SimpleNamespace(
            chained_optimizers=[SimpleNamespace(optimizer=optimizer)]))
        return worker._witness(checkpoint, 256)["sampled_main_m_v_sha256"]

    saved = witness(adam)
    path = tmp_path / "adam.pt"
    torch.save((x.detach(), adam.state_dict()), path)
    value, opt_state = torch.load(path, map_location="cpu", weights_only=True)
    y = torch.nn.Parameter(value)
    restored = torch.optim.AdamW([y])
    restored.load_state_dict(opt_state)
    assert witness(restored) == saved
    restored.state[y]["exp_avg"][0] += 1
    assert witness(restored) != saved
    scheduler.num_steps = 19 * 256
    with pytest.raises(ValueError, match="scheduler"):
        witness(restored)


def test_controller_full_prefix_hot_half(tmp_path, monkeypatch):
    case = next(c for c in CASES if c.name == "pp-32b")
    _, hashes = _streams(_plan(tmp_path, case.name), "prefix")
    native.cfg.write_json(tmp_path / "cache.json", dict(batch_sha256=hashes))
    monkeypatch.setattr(native.cache, "verify", lambda path: "cache")
    monkeypatch.setattr(native, "monotonic", iter([0, 100, 102, 275, 302, 500]).__next__)

    class FakeSuite:
        pool = True
        nodes = list(range(7))

        def step(self, count, log, command, worker_path, path, phase, fingerprint, timeout):
            assert command == "torchrun" and count == (4 if phase == "half" else 7)
            plan = native.cfg.read_json(path)
            assert native.cfg.digest(plan) == fingerprint
            if phase == "prefix":
                base = tmp_path / "checkpoints"
                (base / "latest_checkpointed_iteration.txt").write_text("20")
                for i in range(28):
                    shard = base / f"iter_0000020/mp_rank_{i%2:02d}_{i//2:03d}"
                    shard.mkdir(parents=True)
                    (shard / "model_optim_rng.pt").write_bytes(b"state")
            streams, _ = _streams(plan, phase)
            for rank, rows in enumerate(streams):
                rows[0].update(plan_sha256=fingerprint, physical_rank=plan["phases"][phase]["physical_ranks"][rank])
                rows.append(dict(event="process_complete"))
                for row in rows:
                    if row["event"] == "commit" and phase != "prefix":
                        row["end_s"] += 250 if phase == "half" else 50
                path = log.parent / "events" / f"rank-{rank}.jsonl"
                path.write_text("\n".join(json.dumps(dict(r, rank=rank)) for r in rows))

    suite = FakeSuite()
    result = native.run_pair(suite, case, tmp_path, tmp_path)
    assert result["status"] == "ok" and result["hot"]["r_wall_s"] == result["half"]["r_wall_s"] == 47.75
    assert result["prefix"]["prefix_s"] == 1.25  # includes 250 ms after save, excludes the 5 s save
    assert result["prefix"]["controller_checks_s"] == 2
    assert result["hot"]["excluded_between_launches_s"] == 0
    assert result["half"]["excluded_between_launches_s"] == 200
    assert suite.nodes == list(range(7))


def test_read_rejects_wrong_plan(tmp_path):
    plan = _plan(tmp_path)
    d = tmp_path / "events"
    d.mkdir()
    for i in range(32):
        (d / f"rank-{i}.jsonl").write_text(json.dumps(dict(
            event="identity", rank=i, plan_sha256="unrelated", physical_rank=i+32)) +
            "\n" + json.dumps(dict(event="process_complete", rank=i)))
    with pytest.raises(ValueError, match="rank evidence"):
        native._read_phase(plan, "half", tmp_path)


def test_helper_torchrun_cpu(tmp_path):
    """Two static slots emulate an idle helper and the first training rank."""
    pytest.importorskip("torch")
    marker = tmp_path / "passed"
    source = tmp_path / "worker.py"
    source.write_text("""
import os
from functools import partial
from pathlib import Path
import torch.distributed as dist
from experiments.e2e_eval.supplement_ckpt_worker import worker_rank, _control_store
if os.name == 'nt':
    dist.TCPStore = partial(dist.TCPStore, use_libuv=False)
store = _control_store()
slot = int(os.environ['RANK'])
rank = worker_rank(dict(skip_slots=1, first_node=0, physical_ranks=[1]), slot)
if rank is None:
    assert store.get('finished') == b'1'
else:
    os.environ.update(RANK=str(rank), WORLD_SIZE='1')
    dist.init_process_group('gloo', store=store, rank=rank, world_size=1)
    dist.barrier()
    dist.destroy_process_group()
    store.set('finished', '1')
    Path(os.environ['DONE']).touch()
""")
    env = dict(os.environ, PYTHONPATH=str(native.cfg.ROOT), USE_LIBUV="0", LAUNCH_BACKEND="torchrun",
               DONE=str(marker), GLOO_SOCKET_IFNAME="lo" if sys.platform == "linux" else "")
    if not env["GLOO_SOCKET_IFNAME"]:
        del env["GLOO_SOCKET_IFNAME"]
    # Use the real static agent and kernel-assigned port. Windows torch wheels
    # lack libuv, including in the internal rendezvous that ignores USE_LIBUV.
    script = """
import os
import sys
from functools import partial
from pathlib import Path
import torch.distributed as dist
import torch.distributed.elastic.rendezvous.static_tcp_rendezvous as static
from experiments.e2e_eval.store_launch import launch
if os.name == 'nt':
    static.TCPStore = dist.TCPStore = partial(dist.TCPStore, use_libuv=False)
launch(Path(sys.argv[1]), ['--nnodes', '1', '--nproc-per-node', '2', '--node-rank', '0',
                           '--master-addr', '127.0.0.1', '--master-port', '0', sys.argv[2]])
"""
    subprocess.run([sys.executable, "-c", script, str(tmp_path / "ep.json"), str(source)],
                   check=True, timeout=90, env=env)
    assert marker.is_file()
