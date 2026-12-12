# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""CPU smoke for the executor's recovery-engine adapter seam.

The adapter (``hcu_megatron...nonuniform_recovery_engine``) is the only seam
the training loop's elastic orchestration calls: ``install_recovery_engine``
at startup and ``decide_recovery`` at the fault. Neither this seam nor its
``_param_schema_from_model`` live-model capture had ever been executed by
any test — the seam's first real exercise caught a missing required keyword
exactly there. These tests keep that regression class dead on CPU, end to
end: fake args + fake model chunks -> install -> decide -> policy contract.
"""

import re
from types import SimpleNamespace

import pytest
import torch
from megatron.core.nonuniform_parallel import NonuniformParallelLayout
from megatron.core.nonuniform_parallel_recovery_policy import (
    RecoveryAction, RecoveryDecision,
    load_nonuniform_parallel_prototype_elastic_config)

from hcu_megatron.features_manager.nonuniform.nonuniform_recovery_engine import (
    ENGINE_PLANNER, ENGINE_STUB, decide_recovery, install_recovery_engine)


@pytest.fixture(autouse=True)
def _single_node_launch(monkeypatch):
    # This suite runs under torch.distributed.run on one node, where every
    # rank is on node0 and install's launch check refuses any kill set;
    # these tests exercise the engine, not the launch topology.
    monkeypatch.delenv("TORCHELASTIC_RUN_ID", raising=False)


def _six_rank_layout():
    return NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": 0,
                    "num_microbatches": 4,
                    "stages": [
                        {"layers": [0, 2], "tp_size": 2, "ranks": [0, 1]},
                        {"layers": [2, 4], "tp_size": 2, "ranks": [2, 3]},
                    ],
                },
                {
                    "replica_id": 1,
                    "num_microbatches": 4,
                    "stages": [
                        {"layers": [0, 2], "tp_size": 2, "ranks": [4, 5]},
                        {"layers": [2, 4], "tp_size": 2, "ranks": [6, 7]},
                    ],
                },
            ],
        }
    )


def _write_fault_table(tmp_path, body):
    path = tmp_path / "elastic.yaml"
    path.write_text(body, encoding="utf-8")
    return str(path)


def _stub_args(config_path, layout):
    return SimpleNamespace(
        rank=0,
        recovery_engine=ENGINE_STUB,
        nonuniform_parallel_layout=layout,
        nonuniform_parallel_prototype_elastic_config=str(config_path),
        nonuniform_parallel_prototype_elastic=(
            load_nonuniform_parallel_prototype_elastic_config(
                config_path, source_layout=layout
            )
        ),
    )


def _runtime_for(layout):
    return SimpleNamespace(topology=SimpleNamespace(layout=layout))


def test_adapter_stub_path_installs_and_decides_policy_contract(tmp_path):
    layout = _six_rank_layout()
    path = _write_fault_table(
        tmp_path,
        """
faults:
  - iteration: 5
    kill_ranks: [5]
""",
    )
    args = _stub_args(path, layout)

    engine, artifacts = install_recovery_engine(
        args=args, runtime=_runtime_for(layout)
    )

    assert artifacts is None
    assert engine is not None

    decision = decide_recovery(layout, (5,), model=object(), args=args)

    assert isinstance(decision, RecoveryDecision)
    assert decision.action is RecoveryAction.RECONFIGURE
    assert decision.failed_ranks == frozenset({5})
    assert 5 not in decision.target_layout.active_ranks
    assert (
        decision.target_layout.total_num_microbatches
        == layout.total_num_microbatches
    )
    assert decision.source_layout == layout


def test_adapter_install_rejects_incoherent_fault_chain_at_startup(tmp_path):
    layout = _six_rank_layout()
    # The second fault kills a rank the first fault already removed: the
    # chain replay inside install must fail HERE, not at the fault.
    path = _write_fault_table(
        tmp_path,
        """
faults:
  - iteration: 5
    kill_ranks: [5]
  - iteration: 9
    kill_ranks: [5, 6]
""",
    )
    args = _stub_args(path, layout)

    with pytest.raises(ValueError, match="previous fault"):
        install_recovery_engine(args=args, runtime=_runtime_for(layout))


def test_adapter_install_rejects_unknown_engine(tmp_path):
    layout = _six_rank_layout()
    path = _write_fault_table(
        tmp_path,
        """
faults:
  - iteration: 5
    kill_ranks: [5]
""",
    )
    args = _stub_args(path, layout)
    args.recovery_engine = "regex"

    with pytest.raises(ValueError, match="--recovery-engine must be"):
        install_recovery_engine(args=args, runtime=_runtime_for(layout))


class _FakeGptChunk(torch.nn.Module):
    """Minimal dense-GPT chunk whose parameter names the capture path maps."""

    def __init__(self, num_layers, hidden, vocab):
        super().__init__()
        self.embedding = torch.nn.Module()
        self.embedding.word_embeddings = torch.nn.Linear(
            vocab, hidden, bias=False
        )
        self.decoder = torch.nn.Module()
        self.decoder.layers = torch.nn.ModuleList()
        for _ in range(num_layers):
            layer = torch.nn.Module()
            attention = torch.nn.Module()
            attention.linear_qkv = torch.nn.Linear(hidden, hidden, bias=False)
            layer.self_attention = attention
            mlp = torch.nn.Module()
            mlp.linear_fc1 = torch.nn.Linear(hidden, 4 * hidden, bias=False)
            layer.mlp = mlp
            self.decoder.layers.append(layer)
        self.decoder.final_layernorm = torch.nn.Linear(
            hidden, hidden, bias=False
        )
        self.output_layer = torch.nn.Linear(hidden, vocab, bias=False)


def _planner_args(config_path, layout, *, rank=0):
    return SimpleNamespace(
        rank=rank,
        recovery_engine=ENGINE_PLANNER,
        nonuniform_parallel_layout=layout,
        nonuniform_parallel_prototype_elastic_config=str(config_path),
        nonuniform_parallel_prototype_elastic=(
            load_nonuniform_parallel_prototype_elastic_config(
                config_path, source_layout=layout
            )
        ),
        hidden_size=64,
        num_attention_heads=4,
        num_query_groups=2,
        ffn_hidden_size=128,
        padded_vocab_size=256,
        seq_length=32,
        decoder_seq_length=32,
        micro_batch_size=1,
        global_batch_size=8,
    )


def test_adapter_planner_path_derives_schema_and_decides(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "hcu_megatron.features_manager.nonuniform.nonuniform_recovery_engine._recovery_hbm_bytes_per_gpu",
        lambda: 48 * 2**30,
    )
    layout = _six_rank_layout()
    path = _write_fault_table(
        tmp_path,
        """
faults:
  - iteration: 5
    kill_ranks: [5]
""",
    )
    args = _planner_args(path, layout)

    engine, artifacts = install_recovery_engine(
        args=args, runtime=_runtime_for(layout)
    )
    assert engine == ENGINE_PLANNER
    assert artifacts is None

    model = [_FakeGptChunk(num_layers=4, hidden=64, vocab=256)]
    decision = decide_recovery(
        layout, (5,), model=model, args=args, budget_ms=250.0
    )

    assert isinstance(decision, RecoveryDecision)
    assert decision.action is RecoveryAction.RECONFIGURE
    assert decision.failed_ranks == frozenset({5})
    assert 5 not in decision.target_layout.active_ranks
    assert set(decision.target_layout.active_ranks) <= set(layout.active_ranks)
    assert (
        decision.target_layout.total_num_microbatches
        == layout.total_num_microbatches
    )
    # The schema was derived from the live fake model (rank 0 owns layers
    # 0-1): the decision could only price through that non-empty schema.
    assert decision.reason.startswith("recovery_decision v1")
    assert re.search(
        r" decide_ms=\d+ cross_node_tp_groups=(\d+|unknown)$", decision.reason
    ), decision.reason


def test_adapter_planner_path_refuses_modelless_schema_derivation(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "hcu_megatron.features_manager.nonuniform.nonuniform_recovery_engine._recovery_hbm_bytes_per_gpu",
        lambda: 48 * 2**30,
    )
    layout = _six_rank_layout()
    path = _write_fault_table(
        tmp_path,
        """
faults:
  - iteration: 5
    kill_ranks: [5]
""",
    )
    args = _planner_args(path, layout)
    install_recovery_engine(args=args, runtime=_runtime_for(layout))

    with pytest.raises(ValueError, match="live model"):
        decide_recovery(layout, (5,), model=None, args=args)


class _FakeDist:
    """Two-rank stand-in: every rank holds `own`; ranks disagree iff `own`
    differs from the peer digest installed on the class."""

    peer_digest = None

    @staticmethod
    def is_initialized():
        return True

    @staticmethod
    def get_world_size(group=None):
        return 2

    @staticmethod
    def all_gather_object(out_list, obj, group=None):
        out_list[0] = obj
        out_list[1] = _FakeDist.peer_digest if _FakeDist.peer_digest else obj


class TestDecisionAgreement:
    def test_no_op_without_distributed(self):
        # dist not initialized in CPU tests: returns immediately.
        import types

        from hcu_megatron.features_manager.nonuniform.nonuniform_recovery_engine import \
            verify_recovery_decision_agreement
        verify_recovery_decision_agreement(
            types.SimpleNamespace(target_layout=_six_rank_layout()))

    def test_divergent_decisions_fail_loudly(self, monkeypatch, tmp_path):
        from megatron.core.nonuniform_parallel import NonuniformParallelLayout

        from hcu_megatron.features_manager.nonuniform import \
            nonuniform_recovery_engine as engine_mod

        other = NonuniformParallelLayout.from_dict(
            {
                "version": 2,
                "replicas": [
                    {
                        "replica_id": 0,
                        "num_microbatches": 4,
                        "stages": [
                            {"layers": [0, 4], "tp_size": 2, "ranks": [0, 1]},
                        ],
                    },
                    {
                        "replica_id": 1,
                        "num_microbatches": 4,
                        "stages": [
                            {"layers": [0, 4], "tp_size": 2, "ranks": [2, 3]},
                        ],
                    },
                ],
            }
        )
        _FakeDist.peer_digest = None
        monkeypatch.setattr(engine_mod, "dist", _FakeDist)

        mine = __import__("types").SimpleNamespace(target_layout=_six_rank_layout())
        # peer agrees: no raise
        engine_mod.verify_recovery_decision_agreement(mine)

        # peer derived a different target: loud RuntimeError, never a hang
        import hashlib
        import json
        payload = json.dumps(other.to_dict(), sort_keys=True)
        _FakeDist.peer_digest = hashlib.sha256(payload.encode()).hexdigest()
        with pytest.raises(RuntimeError, match="diverged"):
            engine_mod.verify_recovery_decision_agreement(mine)


def test_only_coordinator_searches_and_broadcasts_errors(monkeypatch):
    from hcu_megatron.features_manager.nonuniform import \
        nonuniform_recovery_engine as engine

    layout = _six_rank_layout()
    args = SimpleNamespace(recovery_engine=ENGINE_PLANNER)
    wire = []
    calls = []

    def broadcast(message, src):
        assert src == 0
        if rank == 0:
            wire[:] = message
        else:
            message[:] = wire

    def search(*unused):
        calls.append(rank)
        if len(calls) > 1:
            raise ValueError("no candidate")
        return SimpleNamespace(target_layout=layout)

    monkeypatch.setattr(engine.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(engine.dist, "get_rank", lambda: rank)
    monkeypatch.setattr(engine.dist, "broadcast_object_list", broadcast)
    monkeypatch.setattr(engine, "_planner_decision", search)
    for rank in (0, 1):
        assert engine.decide_recovery(layout, [5], args=args, param_schema={}).target_layout == layout
    assert calls == [0]
    for rank in (0, 1):
        with pytest.raises(RuntimeError, match="coordinator recovery search failed: ValueError: no candidate"):
            engine.decide_recovery(layout, [5], args=args, param_schema={})
    assert calls == [0, 0]


def test_planner_schema_uses_global_decoder_layer_ids_on_every_stage():
    from hcu_megatron.features_manager.nonuniform.nonuniform_recovery_engine import \
        _param_schema_from_model

    layout = _six_rank_layout()
    chunk = _FakeGptChunk(num_layers=2, hidden=64, vocab=256)
    for rank, expected in ((0, {0, 1}), (2, {2, 3})):
        schema = _param_schema_from_model(layout, rank, chunk)
        assert {key.layer_id for key in schema if key.component == "decoder"} == expected
