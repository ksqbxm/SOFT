"""Synthetic commits for the paired 8B archive checks."""

import pytest

from scripts.check_sync_8b import compare, window


def _run(fault):
    steps = [5, 6, 7] if fault else [3, 4, 5]
    t = 3.4 if fault else 2.4
    params = [560370688] * 8 + [482429440] * 4 + [385909760] * 3 + [1008751104]
    params += [589900032] * 4 + [434186496] * 8 + [589904128] * 4
    return dict(meta=dict(status="ok", world_size=32, stages=[dict(t_s=t, window_iterations=steps)]),
                hosts={i: i // 8 for i in range(32)}, counts=dict(enumerate(params)),
                commits=[dict(iteration=i, rank=r, skipped=False, recovery=False, attempt=0,
                              consumed_samples=32*i, samples=[0]*16 if r % 16 == 0 else [],
                              commit_interval_s=t if r == 0 else t+0.01)
                         for i in steps for r in range(32) if not (fault and r == 13)])


def test_paired_sync_delta(monkeypatch):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    row = compare(_run(False), _run(True), 0)
    assert row["observed_delta_s"] == pytest.approx(1)
    assert row["observed_sync_delta_s"] is None
    # The last exposed owner is TP8 against TP4 on [0,20). The TP4
    # intervals on [20,30) stay in ordinary DP despite the different cuts.
    expected = 4 * (20 * 192946176 + 152064 * 4096) / 4 / 25.6e9
    assert row["predicted_sync_delta_s"] == pytest.approx(expected)
    assert row["delta_error_s"] == pytest.approx(row["predicted_sync_delta_s"] - row["residual_proxy_s"])


def test_invalid_window():
    run = _run(True)
    run["commits"].pop()
    with pytest.raises(ValueError, match="coverage"):
        window(run, True)
    run = _run(True)
    run["commits"].append(run["commits"][0])
    with pytest.raises(ValueError, match="duplicate"):
        window(run, True)
