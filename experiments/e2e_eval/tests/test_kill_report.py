"""Reject incomplete kill evidence and recover only bounded cross-host timings."""

import hashlib
import json

import pytest

from experiments.e2e_eval.chain_report import PHASES, aggregate, verify
from experiments.e2e_eval.config import (digest, layout, rank_mapping,
                                         read_json, write_json)
from experiments.e2e_eval.faults.gen_sequences import (V2, read_sequence,
                                                       resolve_event)


def _fixture(run):
    path = V2 / "smoke.json"
    initial = layout(dict(tp=4, pp=2, layers=8), 16, ranges=[[0, 4], [4, 8]], gbs=256)
    new = json.loads(json.dumps(initial))
    new["replicas"][0]["stages"][1].update(tp_size=2, ranks=[4, 5])
    active = set(range(16))
    event = resolve_event(read_sequence(path)["events"][0], active, active, 16)
    assert event["failed_ranks"] == [7]
    survivors = sorted(active - {6, 7})
    event.update(status="selected", active_ranks=survivors, idle_ranks=[6], strategy="test", Q=128,
                 dp=2, min_copies=1, zero_copies=False, predicted_recovery_peak_bytes=400,
                 predicted_step_s=2., headroom_gib=10., layout=new, rank_mapping=rank_mapping(new, 16))
    table = dict(model="14b", initial_layout=initial, sequence_id="smoke", mtti_s=600, budget_gib=30.6,
                 sequence_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), fault_stream_version=2,
                 gbs=256, events=[event], padded_vocab_size=152576, rank_mapping=rank_mapping(initial, 16),
                 kill_windows=True)
    write_json(run / "online/1.json", dict(online_match=True, executed_layout=new, status="selected",
                                         online_layout=new, online_elapsed_s=.01))
    records = run / "attempts/0/events"
    records.mkdir(parents=True)
    folder = run / "measurements/kill"
    write_json(folder / "decision.json", dict(index=1, status="passed", all_exits_verified=True))
    op = dict(index=1, op="all_reduce", members=[4, 5, 6, 7], nbytes=32, ordinal=1)
    proof = dict(kind="late_peer", operation=op, rank=4, same_host=True, entry_s=50.46, notification_s=50.5)
    write_json(folder / "event-1.json", dict(
        index=1, target=7, domain="tp", step=21, status="hit", survivors=survivors, pid=107, returncode=-9,
        pending_s=50.4, signal_s=50.41, after_signal_s=50.42, reaped_s=50.45,
        recovery_ack_s=57.41, steady_ack_s=64.41, recovery_elapsed_s=57.41-50.41,
        steady_elapsed_s=64.41-50.41, operation=op, witness=proof))
    batches = [[j, 1, digest(j)] for j in range(26*256)]
    write_json(run / "shared_samples.json", dict(cache_sha256=digest("test"),
               batch_sha256=[digest(batches[j:j+128]) for j in range(0, len(batches), 128)]))
    for r in range(16):
        worker = dict(rank=r, pid=r+100, supervisor_pid=r+1, hostname=f"node{r//8}", run_id="run", start_ticks=5,
                      index=1, last_commit=26 if r in survivors else 20,
                      exit_kind="target" if r == 7 else "controlled", returncode=-9 if r == 7 else 0)
        write_json(folder / f"supervisor-{r}.json", worker)
        rows = [dict(event="runtime", memory_bytes=64*2**30)]
        if r == 0:
            rows.append(dict(event="chain_t0_verified", steps=20, samples=20*256))
            rows.append(dict(event="chain_recovery", fault_index=1, timings_ns=dict(decision_start_ns=51*10**9),
                             **dict.fromkeys(PHASES, .5)))
        if r != 7:
            drain = dict(domain="tp", pid=r+100, start_ticks=5, notified_s=50.5, abort_start_s=50.51,
                         abort_end_s=50.6, shutdown_start_s=50.62, shutdown_end_s=50.7, drained_s=50.9,
                         pre_step=20, planned_microbatches=128, consumed_samples=5120, state_verified=True)
            rows.append(dict(event="chain_fault", iteration=21, fault_index=1, kill_drain=drain,
                             requested_offset=None, actual_offset_s=.5, injection_s=50.5, exit_ready_s=50.95,
                             prefix_microbatches=0, reference_step_s=2.))
        start = 10.
        for i in range(1, worker["last_commit"]+1):
            d = {21: 7., 25: 4.}.get(i, 2.)
            placement = event["rank_mapping"] if i > 20 else table["rank_mapping"]
            j = (i-1)*256 + (128 if r == 8 else 0)
            rows.append(dict(event="commit", iteration=i, loss=1. if r == 4 else None,
                             interval_start_s=start, interval_end_s=start+d, commit_interval_s=d,
                             peak_allocated_bytes=10, peak_reserved_bytes=20, skipped=False,
                             recovery=i == 21, consumed_samples=i*256, padded_vocab_size=152576,
                             rank_location=placement[r], samples=batches[j:j+128] if r in (0, 8) else []))
            start += d
        clock = f"{worker['hostname']}:{worker['pid']}"
        (records / f"rank-{r}.jsonl").write_text("".join(
            json.dumps(dict(row, rank=r, clock_id=clock, attempt=0))+"\n" for row in rows))
    return table


@pytest.mark.parametrize("change", ["none", "early", "raw", "version", "strength", "peer", "post_abort"])
def test_trigger_witness_replays_from_raw_evidence(tmp_path, change):
    table = _fixture(tmp_path)
    path = tmp_path / "measurements/kill/event-1.json"
    event = read_json(path)
    query = event["signal_s"] if change == "early" else 50.415
    event.update(witness_version=1 if change == "version" else 2,
                 last_pending_start_s=50.413 if change == "raw" else query,
                 witness=dict(kind="target_work_incomplete" if change == "strength" else "target_pending_at_trigger",
                              before_query_s=query))
    entry = dict(operation=event["operation"], entry_s=50.2, submitted_s=50.3,
                 query_start_s=50.502, query_end_s=50.7 if change == "post_abort" else 50.503, work_status="pending")
    event["peer_evidence"] = {str(r): dict(pid=r+100, notification_s=50.5, entries=[entry]) for r in (4, 5, 6)}
    if change == "peer":
        event["peer_evidence"]["4"]["pid"] = 123456
    write_json(path, event)
    report = aggregate(tmp_path, table)
    if change == "none":
        assert report["status"] == "ok", report.get("failure_reason")
        assert verify(tmp_path) == report
    else:
        assert report["status"] == "failed"


def test_kill_summary(tmp_path):
    table = _fixture(tmp_path)
    result = aggregate(tmp_path, table)
    assert result["status"] == "ok", result.get("failure_reason")
    assert verify(tmp_path) == result
    fault, = result["faults"]
    assert result["fault_injection"]["mid_collective_kill"]
    assert fault["high_cv"] and not fault["cv_extended"]
    assert fault["R_eq_s"] is None and fault["R_wall_s"] is None
    assert fault["R_wall_bounds_s"] == pytest.approx([6.5, 7])
    assert fault["R_eq_bounds_s"] == pytest.approx([4.5, 5])
    assert fault["kill"]["receipt_to_first_steady_s"] == 12.5
    assert fault["kill"]["signal_to_notification_local_s"] == pytest.approx({str(r): .09 for r in range(7)})
    assert sum(fault["kill"]["receipt_phases_s"].values()) == pytest.approx(sum(fault["phases"].values()))


@pytest.mark.parametrize("file,change", [
    ("event-1", dict(min_nbytes=33)),
    ("event-1", dict(status="uncertain")), ("event-1", dict(recovery_elapsed_s=121, recovery_ack_s=171.41)),
    ("event-1", dict(steady_elapsed_s=181, steady_ack_s=231.41)), ("event-1", dict(returncode=0)),
    ("event-1", dict(witness=dict(kind="target_work_incomplete", before_query_s=50.4))),
    ("event-1", dict(domain="pp")), ("supervisor-1", dict(start_ticks=99)), ("supervisor-7", dict(last_commit=21)),
    ("decision", dict(all_exits_verified=False)),
])
def test_insufficient_evidence(tmp_path, file, change):
    table = _fixture(tmp_path)
    path = tmp_path / f"measurements/kill/{file}.json"
    write_json(path, dict(read_json(path), **change))
    assert aggregate(tmp_path, table)["status"] == "failed"
