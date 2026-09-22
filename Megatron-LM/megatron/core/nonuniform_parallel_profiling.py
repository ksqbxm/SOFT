"""Three-timer profiling sink for the nu training path (design doc §5).

Records, as one jsonl line per record with microsecond device-event timing,
only after the warmup steps:

1. **stage service timer** — per microbatch per stage, the interval "recv
   dependency satisfied -> all local compute for that microbatch done",
   separately for the forward and backward phases. The pipeline communicator
   brackets it at its six schedule-facing methods (the engine boundary);
   pairing is FIFO per phase, which the 1F1B contract guarantees.
2. **family sync timer** — per gradient-exchange window: duration and exposed
   tail (window completion minus the latest plan-ready mark on the compute
   stream — the direct fit quantity for rho_sync).
3. **reshard timer** — per coalesced p2p exchange: bytes moved and duration
   (the batch_isend_irecv call site).

The sink itself never imports torch: device events are created, recorded and
waited by the callers (communicator / runtime), which pass opaque event pairs
in together with an ``elapsed_us(a, b)`` resolver injected at configure time.
CPU tests inject fakes through the same API.

Default off: every hook site gates on ``get_sink()`` and ``sink.recording``,
so the disabled path costs one attribute test per hook and produces zero
device events.
"""

import json
import os
import time
from collections import deque
from typing import Any, Callable

DEFAULT_WARMUP_STEPS = 3


def _torch_elapsed_us(start_event: Any, end_event: Any) -> float:
    """Device-event pair to microseconds (synchronizes both first)."""
    import torch

    assert torch.cuda.is_available()
    start_event.synchronize()
    end_event.synchronize()
    return start_event.elapsed_time(end_event) * 1e3  # ms -> us


def stage_context_from_runtime(runtime: Any) -> dict:
    """Per-rank stage context merged into every record of this sink."""

    stage_rank = runtime.metadata.stage_rank
    layout = runtime.topology.layout
    replica = next(
        replica
        for replica in layout.replicas
        if replica.replica_id == stage_rank.replica_id
    )
    stage = replica.stages[stage_rank.stage_id]
    return {
        "rank": stage_rank.global_rank,
        "replica_id": stage_rank.replica_id,
        "stage_id": stage_rank.stage_id,
        "local_pp_size": stage_rank.local_pp_size,
        "layer_start": stage.layer_start,
        "layer_end": stage.layer_end,
        "tp": stage.tp_size,
        "first_stage": int(stage_rank.stage_id == 0),
        "last_stage": int(stage_rank.stage_id == stage_rank.local_pp_size - 1),
        "num_microbatches": replica.num_microbatches,
    }


class ProfileSink:
    """Collects per-step timing records and flushes them as jsonl."""

    def __init__(
        self,
        *,
        output_path: str,
        rank: int,
        warmup_steps: int = DEFAULT_WARMUP_STEPS,
        elapsed_us: Callable[[Any, Any], float] = _torch_elapsed_us,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
        self._output_path = output_path
        self.rank = rank
        self._warmup_steps = warmup_steps
        self._elapsed_us = elapsed_us
        self._clock = clock
        self._context_provider: Callable[[], dict] | None = None
        self._fh = open(output_path, "w", encoding="utf-8")
        self.recording = False
        self._step_recorded = False
        self._steps_seen = 0
        self._iter: int | None = None
        self._wall_start = 0.0
        self._pending_stage: dict[str, deque] = {"fwd": deque(), "bwd": deque()}
        self._completed_stage: list[tuple[str, int, Any, Any]] = []
        self._sync_windows: list[tuple[int, int, tuple, Any, Any]] = []
        self._reshard: dict[int, dict] = {}
        self._reshard_seq = 0

    # -- lifecycle ---------------------------------------------------------

    def set_context_provider(self, provider: Callable[[], dict]) -> None:
        self._context_provider = provider

    def begin_step(self, iteration: int) -> bool:
        """Open one training step; True iff this step records (past warmup)."""
        self._steps_seen += 1
        self._iter = iteration
        self._step_recorded = self._steps_seen > self._warmup_steps
        self.recording = self._step_recorded
        self._wall_start = self._clock()
        self._pending_stage = {"fwd": deque(), "bwd": deque()}
        self._completed_stage.clear()
        self._sync_windows.clear()
        self._reshard.clear()
        return self.recording

    def end_step(self) -> None:
        """Resolve pending device-event pairs and flush one step's records."""
        if not self._step_recorded:
            # Warmup steps record nothing at all (design doc §5).
            self.recording = False
            return
        wall_us = (self._clock() - self._wall_start) * 1e6
        context = self._context_provider() if self._context_provider else {}

        for phase, queue in self._pending_stage.items():
            while len(queue) >= 2:
                start = queue.popleft()
                end = queue.popleft()
                microbatch = len(
                    [p for p in self._completed_stage if p[0] == phase]
                )
                self._completed_stage.append((phase, microbatch, start, end))

        lines = []
        for phase, microbatch, start, end in self._completed_stage:
            duration = self._elapsed_us(start, end)
            lines.append(
                {
                    "kind": "stage_service",
                    "iter": self._iter,
                    "phase": phase,
                    "microbatch": microbatch,
                    "duration_us": round(duration, 1),
                }
            )
        dropped = 0
        for phase, queue in self._pending_stage.items():
            dropped += len(queue)

        for window_id, plan_count, ready_events, dispatch, post in self._sync_windows:
            duration = self._elapsed_us(dispatch, post)
            # Exposed tail = window completion minus the LATEST plan-ready
            # mark (the compute stream's completion for this window). Every
            # ready precedes the dispatch, so post - max(ready) equals the
            # minimum of the per-ready elapsed durations.
            tail = min(
                (self._elapsed_us(ready, post) for ready in ready_events),
                default=0.0,
            )
            lines.append(
                {
                    "kind": "sync_window",
                    "iter": self._iter,
                    "window_id": window_id,
                    "plan_count": plan_count,
                    "duration_us": round(duration, 1),
                    "exposed_tail_us": round(tail, 1),
                }
            )

        for token, entry in sorted(self._reshard.items()):
            if entry["end"] is None:
                dropped += 1
                continue
            lines.append(
                {
                    "kind": "reshard_window",
                    "iter": self._iter,
                    "token": token,
                    "bytes": entry["bytes"],
                    "roles": sorted(entry["roles"]),
                    "duration_us": round(
                        self._elapsed_us(entry["start"], entry["end"]), 1
                    ),
                }
            )

        lines.append(
            {
                "kind": "step",
                "iter": self._iter,
                "wall_us": round(wall_us, 1),
                "stage_pairs": len(self._completed_stage),
                "sync_windows": len(self._sync_windows),
                "reshard_windows": len(self._reshard),
                "dropped_incomplete": dropped,
            }
        )
        for line in lines:
            self._fh.write(
                json.dumps({**context, **line}, ensure_ascii=False) + "\n"
            )
        self._fh.flush()
        self.recording = False

    def close(self) -> None:
        self._fh.close()

    # -- hook-side recorders (no-ops unless recording) ----------------------

    def note_stage_event(self, phase: str, event: Any) -> None:
        if not self.recording:
            return
        self._pending_stage[phase].append(event)

    def note_sync_window(
        self,
        window_id: int,
        *,
        plan_count: int,
        ready_events: tuple,
        dispatch_event: Any,
        post_event: Any,
    ) -> None:
        if not self.recording:
            return
        self._sync_windows.append(
            (window_id, plan_count, ready_events, dispatch_event, post_event)
        )

    def note_reshard_start(self, *, nbytes: int, roles) -> int:
        self._reshard_seq += 1
        if not self.recording:
            return -1
        token = self._reshard_seq
        self._reshard[token] = {
            "bytes": int(nbytes),
            "roles": tuple(roles),
            "start": None,
            "end": None,
        }
        return token

    def note_reshard_event(self, token: int, *, start: Any = None, end: Any = None) -> None:
        if token < 0 or token not in self._reshard:
            return
        entry = self._reshard[token]
        if start is not None:
            entry["start"] = start
        if end is not None:
            entry["end"] = end


_SINK: ProfileSink | None = None


def configure_from_args(
    args,
    *,
    rank: int,
    context_provider: Callable[[], dict] | None = None,
) -> ProfileSink | None:
    """Build and install the global sink from parsed training args."""
    global _SINK
    if not getattr(args, "nonuniform_parallel_profile_timers", False):
        return None
    output = getattr(args, "nonuniform_parallel_profile_timers_output", None)
    if output is None:
        output = f"nu_profile_rank{rank}.jsonl"
    else:
        # torchrun hands every rank identical args; split the explicit path
        # per rank so ranks never share one file.
        root, ext = os.path.splitext(output)
        output = f"{root}_rank{rank}{ext or '.jsonl'}"
    if _SINK is not None and _SINK._output_path == output:
        # Damaged ranks re-run setup_model_and_optimizer after a recovery;
        # rebuilding the sink would truncate the jsonl (mode "w") and reset
        # the warmup — losing exactly the pre-fault records on the ranks
        # that rebuilt. Keep the live handle and its step counter.
        return _SINK
    directory = os.path.dirname(os.path.abspath(output))
    os.makedirs(directory, exist_ok=True)
    sink = ProfileSink(
        output_path=output,
        rank=rank,
        warmup_steps=getattr(
            args, "nonuniform_parallel_profile_timers_warmup", DEFAULT_WARMUP_STEPS
        ),
    )
    if context_provider is not None:
        sink.set_context_provider(context_provider)
    _SINK = sink
    return sink


def get_sink() -> ProfileSink | None:
    return _SINK


def reset_sink() -> None:
    """Test hook: drop the global sink (closes it if open)."""
    global _SINK
    if _SINK is not None:
        try:
            _SINK.close()
        except Exception:
            pass
    _SINK = None
