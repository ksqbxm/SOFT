"""Consistency checks for the offline, uniform TP4 S15 replay."""
import pytest

from scripts.s15_sync_audit import step, sync_union_ms, totals


def test_common_ready_overlap():
    # [2, 9], [4, 10] and [11, 12] have total covered length 9, not 14.
    windows = [dict(duration_us=7, exposed_tail_us=9), dict(duration_us=6, exposed_tail_us=10),
               dict(duration_us=1, exposed_tail_us=12)]
    assert sync_union_ms(windows) == pytest.approx(0.009)


def test_step_rejects_mismatch_and_avoids_multibucket_union():
    rows = [dict(kind="stage_service", phase=phase, microbatch=i, duration_us=1000)
            for phase in ("fwd", "bwd") for i in range(16)]
    rows[-1]["duration_us"] = 5000
    rows += [dict(kind="sync_window", window_id=0, plan_count=2, duration_us=3000, exposed_tail_us=4000),
             dict(kind="step", stage_pairs=32, sync_windows=1, reshard_windows=1,
                  dropped_incomplete=1, wall_us=50000)]
    schedule = dict(ddp_buckets=1, windows=[dict(window_id=0, plans=2)])
    data = step(rows, schedule)
    assert data["sync_union_ms"] == 3
    assert data["bwd_extra_ms"] == 4
    assert "sync_union_ms" not in step(rows, dict(schedule, ddp_buckets=2))
    rows[-2]["plan_count"] = 1
    with pytest.raises(ValueError, match="differ from replay"):
        step(rows, schedule)


def test_collective_counts_are_per_group():
    # One AR on the leader pair, two on each of three other pairs.
    leader = dict(windows=[dict(ar_bytes=[7], broadcast_bytes=[1, 1])])
    peer = dict(windows=[dict(ar_bytes=[2, 3], broadcast_bytes=[1, 1])])
    assert totals({0: dict(leader=leader, peer=peer)}) == dict(
        two_rank_ar=7, four_rank_broadcast=4, unique_collectives=11)
