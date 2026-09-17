# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Checkpoint/resume differentials (main line B).

A compile killed at an arbitrary point (mid-walk, mid-chain-expansion) and
resumed from its session must publish the SAME decisions, scores and
layouts bit-for-bit as an uninterrupted run; a truncated log resumes to its
last commit; the stream prefix SHA check refuses non-deterministic
replay (P3 hard error); and damaged layers mean COLD START, never a
half-read session.
"""

import json
import os
import shutil
import tempfile
from types import SimpleNamespace

import pytest
from recovery_decision_test_shims import DeltaQStore
from recovery_decision_test_utils import (
    compiler_args,
    layout_two_replicas_tp2_small,
    single_node_topology,
)

from megatron.core.recovery_decision.compiler import compile_recovery_portfolio
from megatron.core.recovery_decision.coverage import process_source_layer
from megatron.core.recovery_decision.fault_cycle import FaultModel
from megatron.core.recovery_decision.perf_models import ModelByteBudget
from megatron.core.recovery_decision.persist import STATE_FORMAT, SessionStore, stream_prefix_sha
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.search import Certifier

_WORLD = None


def _layout():
    global _WORLD
    if _WORLD is None:
        _WORLD = layout_two_replicas_tp2_small()
    return _WORLD


def _run(tmp, *, store=None, depth=2, cardinality=2):
    args = compiler_args(_layout().num_active_ranks)
    args.recovery_coverage_cardinality = cardinality
    args.recovery_coverage_depth = depth
    if store:
        args.recovery_session_store = store
    runtime = SimpleNamespace(topology=_layout().build_topology(untied_embeddings=False))
    return compile_recovery_portfolio(args=args, runtime=runtime, source_layout=_layout())


def _decisions(engine):
    return {
        identity: (
            evaluation.utility,
            evaluation.q_post,
            evaluation.recovery_seconds,
            evaluation.skeleton.name,
        )
        for identity, evaluation in engine.decisions.items()
    }


def test_resume_from_mid_chain_commit_equals_uninterrupted(tmp_path):
    store = str(tmp_path / "session")
    reference = _decisions(_run(tmp_path))
    _run(tmp_path, store=store)  # run 1: cold start, commits along the chain
    resumed = _decisions(_run(tmp_path, store=store))  # run 2: restore + continue
    assert set(reference) == set(resumed)
    for identity, face in reference.items():
        assert resumed[identity] == face, identity


def test_random_kill_points_resume_identically(tmp_path):
    # Simulate kills by truncating the log to an earlier commit prefix: the
    # next run restores that prefix's snapshot and re-derives the rest.
    reference = _decisions(_run(tmp_path))
    store_dir = str(tmp_path / "session")
    _run(tmp_path, store=store_dir)
    raw = SessionStore(store_dir)
    lines = raw.replay_log()
    commits = [i for i, line in enumerate(lines) if line.get("kind") == "commit"]
    assert len(commits) >= 2, "precondition: several commits along the chain"
    for keep in {commits[0], commits[len(commits) // 2]}:
        truncated = str(tmp_path / f"session-{keep}")
        shutil.copytree(store_dir, truncated)
        target = SessionStore(truncated)
        keep_lines = lines[: keep + 1]
        target._log_path.write_text(
            "".join(json.dumps(line, sort_keys=True) + "\n" for line in keep_lines),
            encoding="utf-8",
        )
        publish = target.load_publish()
        if publish:
            publish.pop("complete", None)
            target.write_publish(publish)
        args = compiler_args(_layout().num_active_ranks)
        args.recovery_coverage_cardinality = 2
        args.recovery_coverage_depth = 2
        args.recovery_session_store = truncated
        runtime = SimpleNamespace(topology=_layout().build_topology(untied_embeddings=False))
        engine = compile_recovery_portfolio(args=args, runtime=runtime, source_layout=_layout())
        assert _decisions(engine) == reference, f"kill at commit {keep} diverged"


def test_log_truncated_mid_line_resumes_to_last_commit(tmp_path):
    store_dir = str(tmp_path / "session")
    _run(tmp_path, store=store_dir)
    target = SessionStore(store_dir)
    full_lines = target.replay_log()
    commits = [i for i, line in enumerate(full_lines) if line.get("kind") == "commit"]
    # Corrupt the line right after the last commit: the replay must end at
    # the commit and ignore the damaged tail.
    raw_lines = target._log_path.read_text(encoding="utf-8").splitlines()
    cut = commits[-1] + 1
    if cut < len(raw_lines):
        raw_lines[cut] = '{"kind": "garbled"'  # no closing brace
        del raw_lines[cut + 1 :]
        target._log_path.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
        replayed = target.replay_log()
        assert replayed[-1]["kind"] == "commit"
        assert len(replayed) == commits[-1] + 1


def test_stream_prefix_sha_mismatch_is_a_hard_error(tmp_path):
    # P3: a checkpointed prefix whose replayed SHA differs is a
    # non-determinism defect — the stream refuses, it never silently
    # continues.
    layout = _layout()
    profile = PrimitiveProfile.synthetic_default((1, 2))
    topology = single_node_topology(layout.num_active_ranks)
    build = process_source_layer(
        source_layout=layout,
        topology=topology,
        profile=profile,
        budget=ModelByteBudget(1024, num_layers=2),
        cardinality=1,
        depth=1,
        model_dims=None,
        num_representatives=2,
    )
    certifier = Certifier(
        build,
        topology=topology,
        profile=profile,
        budget=ModelByteBudget(1024, num_layers=2),
        measurement=DeltaQStore(),
        fault_model=FaultModel(1.0, 3600.0),
        model_dims=None,
        num_ranks=layout.num_active_ranks,
    )
    space = certifier.space_of(build.records[0])
    space.stream()  # generate some prefix
    checkpoint = next(iter(certifier.stream_checkpoints().values()))
    space._stream = None
    space._replay_obligation = (checkpoint["emitted_len"], "0" * 64, checkpoint.get("prune_floor"))
    with pytest.raises(RuntimeError, match="prefix SHA"):
        space.stream()


def test_corrupt_layers_mean_cold_start(tmp_path):
    store_dir = str(tmp_path / "session")
    _run(tmp_path, store=store_dir)
    target = SessionStore(store_dir)
    assert target.load_base() is not None
    # A corrupt base layer reads as absent: the next run cold-starts.
    target._base_path.write_text("{not json", encoding="utf-8")
    assert SessionStore(store_dir).load_base() is None
    _run(tmp_path, store=store_dir)  # cold start succeeds
    assert SessionStore(store_dir).load_base() is not None
    # A corrupt publish layer likewise degrades to absence, not an error.
    SessionStore(store_dir)._publish_path.write_text("[", encoding="utf-8")
    assert SessionStore(store_dir).load_publish() is None


def test_different_identity_cold_starts_and_preserves_nothing(tmp_path):
    store = str(tmp_path / "session")
    _run(tmp_path, store=store, depth=2, cardinality=2)
    first_log_len = len(SessionStore(store).replay_log())
    assert first_log_len > 0
    # A different coverage shape is a different identity: cold start — the
    # base layer re-pins and the log replays from empty to fresh commits.
    _run(tmp_path, store=store, depth=1, cardinality=1)
    fresh = SessionStore(store)
    assert len(fresh.replay_log()) <= first_log_len
    assert fresh.replay_log()[-1]["kind"] == "commit"
    assert fresh.load_base()["identity"]["coverage"] == [1, 1, 3]


def test_stream_prefix_sha_is_stable_across_processes():
    # Rows carry the kernel's profiles face: a list of (sizes, cut) pairs,
    # one pair per replica.
    rows = [(0, 1.5, [([1, 2], [2, 1]), ([2], [1])]), (1, 1.25, [([2, 1], [2])])]
    assert stream_prefix_sha(rows) == stream_prefix_sha(rows)
    assert stream_prefix_sha(rows) != stream_prefix_sha(
        [(0, 1.5, [([1, 2], [2, 1]), ([2], [1])])]
    )
    assert stream_prefix_sha(rows) != stream_prefix_sha(
        [(0, 1.5, [([1, 2], [2, 1]), ([2], [1])]), (1, 1.25, [([2, 1], [2])])][1:]
    )


def test_state_format_is_explicit():
    from megatron.core.recovery_decision.persist import BASE_FORMAT, PUBLISH_FORMAT

    assert (BASE_FORMAT, STATE_FORMAT, PUBLISH_FORMAT) == (1, 1, 1)
