# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import json
from types import SimpleNamespace

import pytest

from megatron.core.recovery_decision.physical_topology import LinkClass, PhysicalTopology
from recovery_decision_test_utils import layout_three_replicas


def test_physical_topology_from_args_yaml(tmp_path):
    path = tmp_path / "topology.yaml"
    path.write_text(
        "num_nodes: 2\ngpus_per_node: 2\nrank_to_node: [0, 0, 1, 1]\n"
        "rank_to_local_gpu: [0, 1, 0, 1]\nnode_to_rack: [0, 1]\n",
        encoding="utf-8",
    )
    topology = PhysicalTopology.from_args(SimpleNamespace(recovery_physical_topology=str(path)))
    assert topology.rack_of(2) == 1


def test_physical_topology_from_args_env(monkeypatch):
    raw = {
        "num_nodes": 2,
        "gpus_per_node": 2,
        "rank_to_node": [0, 0, 1, 1],
        "rank_to_local_gpu": [0, 1, 0, 1],
        "node_to_rack": [0, 0],
    }
    monkeypatch.setenv("MEGATRON_RECOVERY_PHYSICAL_TOPOLOGY", json.dumps(raw))
    topology = PhysicalTopology.from_args(SimpleNamespace(recovery_physical_topology=None))
    assert topology.node_of(3) == 1


def test_physical_topology_from_args_single_node(monkeypatch):
    monkeypatch.delenv("MEGATRON_RECOVERY_PHYSICAL_TOPOLOGY", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    topology = PhysicalTopology.from_args(
        SimpleNamespace(recovery_physical_topology=None, world_size=6)
    )
    assert topology.num_nodes == 1
    assert topology.ranks == tuple(range(6))


def test_physical_topology_rejects_rank_layout_mismatch():
    topology = PhysicalTopology(1, 5, {i: 0 for i in range(5)}, {i: i for i in range(5)}, {0: 0})
    with pytest.raises(ValueError, match="absent"):
        topology.validate_against_layout(layout_three_replicas())


def test_link_class_classification():
    topology = PhysicalTopology(
        3,
        2,
        {0: 0, 1: 0, 2: 1, 3: 1, 4: 2, 5: 2},
        {0: 0, 1: 1, 2: 0, 3: 1, 4: 0, 5: 1},
        {0: 0, 1: 0, 2: 1},
    )
    assert topology.link_class(0, 1) is LinkClass.INTRA_NODE
    assert topology.link_class(0, 2) is LinkClass.CROSS_NODE
    assert topology.link_class(0, 4) is LinkClass.CROSS_RACK
