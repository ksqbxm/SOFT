"""The paper loss control must only shorten the reference measurement."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.e2e_eval import config
from scripts import batch4_cluster as cluster


def test_loss116_contract(tmp_path):
    def render(mode):
        suite = cluster.Collection(SimpleNamespace(dry_run=True, output=tmp_path / mode, only=(mode,),
                                                   world_size=128, build_missing_index=True))
        cluster.run_matrix(suite, (mode,))
        row, = suite.plan
        return row["result"]

    new, old = render("loss116-14b"), render("reference-14b")
    assert new["environment"] == old["environment"]
    assert "NCCL_MAX_NCHANNELS" not in new["environment"]
    args = new["training_argv"]
    for flag, expected in (("train-iters", "116"), ("lr-decay-iters", "164"), ("attention-dropout", "0.1"),
                           ("hidden-dropout", "0.1"), ("global-batch-size", "512")):
        assert args[args.index("--" + flag) + 1] == expected
    assert "--nonuniform-parallel-prototype-elastic-config" not in args
    args[args.index("--train-iters") + 1] = "164"
    idx = args.index("--nonuniform-parallel-layout") + 1
    assert config.read_json(Path(args[idx])) == config.read_json(Path(old["training_argv"][idx]))
    args[idx] = old["training_argv"][idx]
    assert args == old["training_argv"]
    for size in (64, 256):
        with pytest.raises(ValueError, match="128 cards"):
            config.run_window("loss116-14b", "no_fault", size)
