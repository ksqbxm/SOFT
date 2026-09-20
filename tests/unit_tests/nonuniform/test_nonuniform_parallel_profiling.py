"""CPU tests for the three-timer profiling sink (design doc §5).

The sink is device-free: fake events and an injected ``elapsed_us`` resolver
exercise warmup gating, FIFO stage pairing, sync-window math, reshard
tokens, jsonl shape, and the disabled-by-default contract.
"""

import json

import pytest
from megatron.core import nonuniform_parallel_profiling as profiling


class FakeEvent:
    def __init__(self, tag: str):
        self.tag = tag


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture()
def sink(tmp_path):
    fake = FakeClock()
    instance = profiling.ProfileSink(
        output_path=str(tmp_path / "profile.jsonl"),
        rank=3,
        warmup_steps=0,
        elapsed_us=lambda a, b: float(b.tag) - float(a.tag),
        clock=fake,
    )
    yield instance, fake, tmp_path / "profile.jsonl"
    instance.close()


def _make_sink(tmp_path, *, warmup_steps):
    instance = profiling.ProfileSink(
        output_path=str(tmp_path / "profile.jsonl"),
        rank=0,
        warmup_steps=warmup_steps,
        elapsed_us=lambda a, b: float(b.tag) - float(a.tag),
        clock=FakeClock(),
    )
    return instance, tmp_path / "profile.jsonl"


def _read_lines(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


class TestWarmupGating:
    def test_warmup_steps_do_not_record(self, tmp_path):
        instance, path = _make_sink(tmp_path, warmup_steps=2)
        try:
            assert instance.begin_step(0) is False
            instance.note_stage_event("fwd", FakeEvent(0))
            instance.end_step()
            assert instance.begin_step(1) is False
            instance.end_step()
            assert instance.begin_step(2) is True
            instance.end_step()
            assert [l["kind"] for l in _read_lines(path)] == ["step"]
        finally:
            instance.close()

    def test_post_warmup_records(self, tmp_path):
        instance, path = _make_sink(tmp_path, warmup_steps=1)
        try:
            instance.begin_step(0)
            instance.end_step()
            assert instance.begin_step(1) is True
            instance.end_step()
            lines = _read_lines(path)
            assert len(lines) == 1 and lines[0]["kind"] == "step"
        finally:
            instance.close()

    def test_end_step_closes_the_step(self, sink):
        instance, _, _ = sink
        instance.begin_step(2)
        assert instance.recording
        instance.end_step()
        assert not instance.recording


class TestStagePairing:
    def test_fifo_pairs_per_phase(self, sink):
        instance, _, path = sink
        instance.begin_step(7)
        for tag in (10, 20):  # fwd microbatch 0
            instance.note_stage_event("fwd", FakeEvent(tag))
        for tag in (30, 45):  # bwd microbatch 0
            instance.note_stage_event("bwd", FakeEvent(tag))
        for tag in (60, 80):  # fwd microbatch 1
            instance.note_stage_event("fwd", FakeEvent(tag))
        instance.end_step()
        services = [l for l in _read_lines(path) if l["kind"] == "stage_service"]
        assert {(l["phase"], l["microbatch"], l["duration_us"]) for l in services} == {
            ("fwd", 0, 10.0),
            ("bwd", 0, 15.0),
            ("fwd", 1, 20.0),
        }

    def test_unpaired_events_are_dropped_and_counted(self, sink):
        instance, _, path = sink
        instance.begin_step(7)
        instance.note_stage_event("fwd", FakeEvent(10))
        instance.note_stage_event("fwd", FakeEvent(20))
        instance.note_stage_event("bwd", FakeEvent(30))  # never closed
        instance.end_step()
        lines = _read_lines(path)
        step = [l for l in lines if l["kind"] == "step"][0]
        assert step["stage_pairs"] == 1
        assert step["dropped_incomplete"] == 1

    def test_events_outside_recording_are_ignored(self, sink):
        instance, _, path = sink
        instance.note_stage_event("fwd", FakeEvent(10))  # before any begin_step
        instance.begin_step(0)
        instance.end_step()
        step = [l for l in _read_lines(path) if l["kind"] == "step"][0]
        assert step["stage_pairs"] == 0


class TestSyncWindow:
    def test_duration_and_exposed_tail(self, sink):
        instance, _, path = sink
        instance.begin_step(9)
        instance.note_sync_window(
            4,
            plan_count=3,
            ready_events=(FakeEvent(100), FakeEvent(150)),
            dispatch_event=FakeEvent(120),
            post_event=FakeEvent(200),
        )
        instance.end_step()
        window = [l for l in _read_lines(path) if l["kind"] == "sync_window"][0]
        assert window["window_id"] == 4
        assert window["plan_count"] == 3
        assert window["duration_us"] == 80.0  # 120 -> 200
        assert window["exposed_tail_us"] == 50.0  # max ready (150) -> 200

    def test_no_ready_events_means_zero_tail(self, sink):
        instance, _, path = sink
        instance.begin_step(9)
        instance.note_sync_window(
            0,
            plan_count=1,
            ready_events=(),
            dispatch_event=FakeEvent(10),
            post_event=FakeEvent(30),
        )
        instance.end_step()
        window = [l for l in _read_lines(path) if l["kind"] == "sync_window"][0]
        assert window["exposed_tail_us"] == 0.0


class TestReshardWindow:
    def test_start_end_token_pairing(self, sink):
        instance, _, path = sink
        instance.begin_step(1)
        token = instance.note_reshard_start(nbytes=1 << 20, roles=("send_next", "recv_prev"))
        instance.note_reshard_event(token, start=FakeEvent(5))
        instance.note_reshard_event(token, end=FakeEvent(25))
        instance.end_step()
        window = [l for l in _read_lines(path) if l["kind"] == "reshard_window"][0]
        assert window["bytes"] == 1 << 20
        assert window["roles"] == ["recv_prev", "send_next"]
        assert window["duration_us"] == 20.0

    def test_unwaited_window_counted_dropped(self, sink):
        instance, _, path = sink
        instance.begin_step(1)
        token = instance.note_reshard_start(nbytes=8, roles=())
        instance.note_reshard_event(token, start=FakeEvent(5))  # no end event
        instance.end_step()
        step = [l for l in _read_lines(path) if l["kind"] == "step"][0]
        assert step["dropped_incomplete"] == 1

    def test_start_while_not_recording_returns_sentinel(self, sink):
        instance, _, _ = sink
        assert instance.note_reshard_start(nbytes=8, roles=()) == -1


class TestOutputContract:
    def test_context_merged_into_every_line(self, sink):
        instance, _, path = sink
        instance.set_context_provider(
            lambda: {"rank": 3, "stage_id": 1, "layer_start": 2, "layer_end": 4}
        )
        instance.begin_step(11)
        instance.note_stage_event("fwd", FakeEvent(0))
        instance.note_stage_event("fwd", FakeEvent(1))
        instance.end_step()
        lines = _read_lines(path)
        assert all(
            l["rank"] == 3 and l["stage_id"] == 1 and l["layer_start"] == 2
            for l in lines
        )
        assert all("iter" in l and "kind" in l for l in lines)

    def test_step_wall_time_present(self, sink):
        instance, fake, path = sink
        instance.begin_step(11)
        fake.now += 1.5
        instance.end_step()
        step = [l for l in _read_lines(path) if l["kind"] == "step"][0]
        assert step["wall_us"] == pytest.approx(1.5e6, rel=1e-3)

    def test_jsonl_lines_parse(self, sink):
        instance, _, path = sink
        instance.begin_step(11)
        for _ in range(3):
            instance.note_stage_event("fwd", FakeEvent(0))
            instance.note_stage_event("fwd", FakeEvent(2))
        instance.end_step()
        with open(path) as fh:
            raw_lines = [l for l in fh.read().splitlines() if l]
        assert len(raw_lines) == 4
        for raw in raw_lines:
            json.loads(raw)


class TestGlobalSink:
    def test_disabled_by_default(self):
        assert profiling.get_sink() is None

    def test_configure_from_args_builds_and_resets(self, tmp_path):
        class Args:
            nonuniform_parallel_profile_timers = True
            nonuniform_parallel_profile_timers_output = str(
                tmp_path / "out.jsonl"
            )
            nonuniform_parallel_profile_timers_warmup = 1

        try:
            built = profiling.configure_from_args(Args(), rank=5)
            assert built is not None
            assert built.rank == 5
            assert built._warmup_steps == 1
            assert profiling.get_sink() is built
        finally:
            profiling.reset_sink()
        assert profiling.get_sink() is None

    def test_configure_from_args_off_returns_none(self):
        class Args:
            nonuniform_parallel_profile_timers = False

        assert profiling.configure_from_args(Args(), rank=0) is None
        assert profiling.get_sink() is None

    def test_default_output_path_contains_rank(self, tmp_path):
        class Args:
            nonuniform_parallel_profile_timers = True
            nonuniform_parallel_profile_timers_output = None
            nonuniform_parallel_profile_timers_warmup = 0

        cwd = tmp_path
        import os

        prev = os.getcwd()
        os.chdir(cwd)
        try:
            built = profiling.configure_from_args(Args(), rank=7)
            assert built is not None
            assert "rank7" in built._output_path
        finally:
            os.chdir(prev)
            profiling.reset_sink()

    def test_explicit_output_path_gets_rank_suffix(self, tmp_path):
        class Args:
            nonuniform_parallel_profile_timers = True
            nonuniform_parallel_profile_timers_output = str(
                tmp_path / "shared.jsonl"
            )
            nonuniform_parallel_profile_timers_warmup = 0

        try:
            built = profiling.configure_from_args(Args(), rank=3)
            assert built is not None
            assert built._output_path.endswith("shared_rank3.jsonl")
        finally:
            profiling.reset_sink()
