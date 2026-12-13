"""CPU checks for shared, physical fault traces."""

import hashlib
import subprocess
import sys

import pytest

from experiments.e2e_eval.faults.gen_sequences import (FROZEN, NAMES, generate,
                                                       read_sequence,
                                                       write_sequences)


@pytest.mark.parametrize("name", NAMES)
def test_frozen_faults(name):
    trace = read_sequence(FROZEN / f"{name}.json")
    assert trace == generate(name)
    assert trace["sequence_id"] == name and trace["repair"] is False
    assert trace["world_size"] == 256 and trace["gpus_per_node"] == 8
    short = name.endswith("-short")
    mixed = name.startswith("B")
    assert len(trace["events"]) == (4 if short else 18 if mixed else 32)
    lost = set()
    nodes = 0
    for i, event in enumerate(trace["events"], start=1):
        assert event["fault_index"] == i
        assert 0 <= event["offset"] < 1
        ranks = event["failed_ranks"]
        assert all(0 <= r < 256 and r not in lost for r in ranks)
        assert event["positions"] == [dict(node_index=r // 8, local_gpu=r % 8) for r in ranks]
        if event["kind"] == "node_failure":
            assert ranks[0] % 8 == 0 and ranks == list(range(ranks[0], ranks[0] + 8))
            nodes += 1
        else:
            assert event["kind"] == "single_gpu" and len(ranks) == 1
        lost.update(ranks)
        assert event["cumulative_lost"] == len(lost)
        assert event["lost_fraction"] == len(lost) / 256
    assert nodes == (2 if mixed else 0)
    assert len(lost) == (4 if short else 32)


def test_short_prefix_and_unfiltered_controller_node():
    events = generate("A-11")["events"]
    assert events[:4] == generate("A-11-short")["events"]
    assert [e["failed_ranks"] for e in events[:4]] == [[34], [32], [204], [128]]
    assert events[7]["failed_ranks"] == [7]
    mixed = generate("B-11")["events"]
    assert mixed[7]["failed_ranks"] == [6]
    assert [e["fault_index"] for e in mixed if e["kind"] == "node_failure"] == [3, 17]
    assert [e["offset"] for e in events[:18]] == [e["offset"] for e in mixed]


def test_regeneration_and_tampering(tmp_path):
    output = tmp_path / "fresh"
    write_sequences(output)
    with pytest.raises(FileExistsError):
        write_sequences(output)
    command = [sys.executable, "-I", "-B", "-S", str(FROZEN / "gen_sequences.py"), "--check", str(output)]
    subprocess.run(command, check=True, capture_output=True)
    path = output / "A-11.json"
    original = hashlib.sha256(path.read_bytes()).hexdigest()
    path.write_bytes(path.read_bytes().replace(b'"repair": false', b'"repair": true'))
    manifest = output / "SHA256SUMS"
    revised = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest.write_text(manifest.read_text().replace(original, revised))
    with pytest.raises(ValueError, match="altered"):
        read_sequence(path)
    assert subprocess.run(command, capture_output=True).returncode != 0
