# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Boundary tensor resharder for nonuniform parallel pipeline communication.

The communicator moves the layer-boundary tensor across every pipeline
boundary as a *reshard* between two rank partitions of the same logical
tensor (C5), not as a fixed leader-to-leader relay:

* both sides replicated (sequence parallel off) — the degenerate "aligned"
  path keeps the legacy behavior: the TP leader single-sends to the peer
  stage's leader and the received tensor is broadcast inside the TP group;
* sequence-sharded boundaries (sequence parallel on, per-stage TP widths may
  differ) — the C5 segment plan drives pairwise asynchronous transfers
  per boundary: rank-to-rank slices, equal widths degenerate to matched
  mirror sends, unequal widths reshard through segment intersections.

Non-interleaved overlap defers send completion until the bounded send queue
is drained. Receive handles are waited before the schedule consumes a tensor.
Detached send views retain storage even when the schedule deallocates outputs.
"""

from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from typing import Any

import torch
import torch.distributed as dist

from megatron.core import nonuniform_parallel_profiling
from megatron.core.nonuniform_parallel_reshard import (
    ReshardSegment,
    TensorPartition,
    build_reshard_segments,
    segment_p2p_ops,
)
from megatron.core.pipeline_parallel.p2p_communication import is_single_shape


class _P2PWaitHandle:
    """Waitable returned by overlapped exchanges.

    ``wait()`` orders the calling stream after the communication and
    releases retained send storage with the same stream dependency.
    """

    def __init__(self, works, tensors=(), *, profile_token: int = -1):
        self._works = tuple(work for work in works if work is not None)
        self._tensors = tuple(tensors)
        self._done = False
        self._completion = None
        self._profile_token = profile_token

    def wait(self) -> None:
        if self._done:
            if self._completion is not None:
                torch.cuda.current_stream().wait_event(self._completion)
            return
        for work in self._works:
            wait = getattr(work, "wait", None)
            if wait is not None:
                wait()
        if torch.cuda.is_available():
            self._completion = torch.cuda.Event(
                enable_timing=self._profile_token >= 0
            )
            self._completion.record()
            if self._profile_token >= 0:
                sink = nonuniform_parallel_profiling.get_sink()
                if sink is not None:
                    sink.note_reshard_event(self._profile_token, end=self._completion)
        # Work.wait orders the current stream, not every device stream.
        # Retain/record storage until that dependency has completed.
        for tensor in self._tensors:
            if tensor.is_cuda:
                tensor.record_stream(torch.cuda.current_stream(tensor.device))
        self._tensors = ()
        self._done = True


class _BoundaryExchangePlan:
    """Static per-boundary C5 plan shared by the forward and backward directions."""

    def __init__(self, link, *, sharded: bool, logical_shape: tuple[int, ...]):
        self.link = link
        self.sharded = sharded
        self.logical_shape = tuple(int(dim) for dim in logical_shape)
        self.logical_numel = 1
        for dim in self.logical_shape:
            self.logical_numel *= dim
        self.src_degree = len(link.sender_tp_group)
        self.dst_degree = len(link.receiver_tp_group)
        src_partition = (
            TensorPartition.sharded(self.src_degree)
            if sharded
            else TensorPartition.replicated()
        )
        dst_partition = (
            TensorPartition.sharded(self.dst_degree)
            if sharded
            else TensorPartition.replicated()
        )
        self.segments: tuple[ReshardSegment, ...] = build_reshard_segments(
            self.logical_numel, src_partition, dst_partition
        )
        # The backward direction moves the same flat ranges the opposite way:
        # destination positions send their slices back to source positions.
        self.backward_segments: tuple[ReshardSegment, ...] = tuple(
            ReshardSegment(
                src_position=segment.dst_position,
                dst_position=segment.src_position,
                src_start=segment.dst_start,
                dst_start=segment.src_start,
                length=segment.length,
            )
            for segment in self.segments
        )

    def side_numel(self, *, src_side: bool, position: int) -> int:
        """Flat numel held by one position on the requested side of the boundary."""

        if not self.sharded:
            return self.logical_numel
        degree = self.src_degree if src_side else self.dst_degree
        start, end = TensorPartition.sharded(degree).position_range(self.logical_numel, position)
        return end - start

    def side_shape(self, *, src_side: bool, position: int) -> tuple[int, ...]:
        leading_dim, *trailing = self.logical_shape
        trailing_numel = 1
        for dim in trailing:
            trailing_numel *= dim
        side_numel = self.side_numel(src_side=src_side, position=position)
        if side_numel % trailing_numel != 0:
            raise RuntimeError(
                f"boundary slice numel {side_numel} is not a whole number of rows "
                f"({trailing_numel} trailing elements)"
            )
        return (side_numel // trailing_numel, *trailing)


class NonuniformPipelineCommunicator:
    """Boundary resharding pipeline communicator for dense GPT nonuniform parallel v2."""

    supports_noninterleaved_overlap = True

    def __init__(
        self,
        runtime: "NonuniformParallelRuntime",
        config: Any,
        *,
        boundary_logical_shape: tuple[int, ...] | None = None,
    ):
        self.runtime = runtime
        self.pp_group = runtime.pp_group
        self.config = config
        self.virtual_pipeline_model_parallel_size = getattr(
            config, "virtual_pipeline_model_parallel_size", None
        )
        self._sequence_sharded = bool(getattr(config, "sequence_parallel", False))
        self._boundary_plans: dict[tuple[bool, tuple[int, ...]], _BoundaryExchangePlan] = {}
        self._pending_sends = deque()
        self._p2p_timers = []
        self._exchange_seq = 0
        self._stream_pool_depth = max(2, self.pp_group.size() + 2)
        if torch.cuda.is_available():
            self._stream_pool = [torch.cuda.Stream() for _ in range(self._stream_pool_depth)]
        else:
            self._stream_pool = None
        # The schedule derives tensor shapes once globally (one TP size for
        # every stage); heterogeneous stages disagree, so the communicator
        # owns the logical boundary shape. Prefer the explicit shape captured
        # from args; fall back to undoing the schedule's uniform division.
        self._explicit_logical_shape = (
            tuple(int(dim) for dim in boundary_logical_shape)
            if boundary_logical_shape is not None
            else None
        )
        self._derived_logical_shape: tuple[int, ...] | None = None

    # ------------------------------------------------------------------
    # Properties used by the schedules
    # ------------------------------------------------------------------

    @property
    def is_pp_first_stage(self) -> bool:
        """Return whether this rank belongs to the first pipeline stage."""

        return self.runtime.is_pipeline_first_stage()

    @property
    def is_pp_last_stage(self) -> bool:
        """Return whether this rank belongs to the last pipeline stage."""

        return self.runtime.is_pipeline_last_stage()

    @property
    def total_stages(self) -> int:
        """Return this replica's pipeline size."""

        return self.pp_group.size()

    @property
    def current_stage(self) -> int:
        """Return this rank's replica-local pipeline stage."""

        return self.pp_group.rank()

    # ------------------------------------------------------------------
    # Shape and boundary metadata
    # ------------------------------------------------------------------

    def _empty_tensor(self, tensor_shape) -> torch.Tensor:
        if self.config.pipeline_dtype is None:
            raise RuntimeError(
                "pipeline_dtype must be provided for nonuniform parallel pipeline receives"
            )
        if tensor_shape is None:
            raise RuntimeError(
                "tensor_shape must be provided for nonuniform parallel pipeline receives"
            )
        device = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"
        return torch.empty(
            tensor_shape, requires_grad=True, device=device, dtype=self.config.pipeline_dtype
        )

    def _resolve_logical_shape(self, tensor_shape) -> tuple[int, ...]:
        """Return the replicated logical boundary shape for one exchange.

        The explicit construction shape wins; without it, the schedule's
        per-stage-uniform shape is un-divided by this stage's TP width. A send
        carries no shape at all, and a local sequence slice does not determine
        the global partition (an uneven C5 split is not invertible from the
        slice numel), so that case must be given the shape explicitly instead
        of guessing one.
        """

        if self._explicit_logical_shape is not None:
            return self._explicit_logical_shape
        if self._derived_logical_shape is None:
            if tensor_shape is None:
                raise RuntimeError(
                    "nonuniform parallel boundary communication needs the replicated "
                    "logical boundary shape: pass boundary_logical_shape=... to the "
                    "communicator for sends that carry no tensor_shape"
                )
            shape = [int(dim) for dim in tensor_shape]
            tp_size = self.runtime.metadata.stage_rank.local_tp_size if self._sequence_sharded else 1
            shape[0] *= tp_size
            self._derived_logical_shape = tuple(shape)
        return self._derived_logical_shape

    def _boundary_link(self, *, outgoing: bool):
        stage_rank = self.runtime.metadata.stage_rank
        wanted_src = stage_rank.stage_id if outgoing else stage_rank.stage_id - 1
        for link in self.runtime.topology.stage_boundary_links:
            if link.replica_id == stage_rank.replica_id and link.src_stage_id == wanted_src:
                return link
        raise RuntimeError(
            f"no stage boundary link for replica {stage_rank.replica_id} "
            f"stage transition {wanted_src}->{wanted_src + 1}"
        )

    def _boundary_plan(self, *, outgoing: bool, logical_shape) -> _BoundaryExchangePlan:
        key = (outgoing, tuple(int(dim) for dim in logical_shape))
        plan = self._boundary_plans.get(key)
        if plan is None:
            plan = _BoundaryExchangePlan(
                self._boundary_link(outgoing=outgoing),
                sharded=self._sequence_sharded,
                logical_shape=logical_shape,
            )
            self._boundary_plans[key] = plan
        return plan

    def _p2p_group(self, *, outgoing: bool):
        link = self._boundary_link(outgoing=outgoing)
        ranks = ((*link.sender_tp_group, *link.receiver_tp_group) if self._sequence_sharded
                 else (link.sender_rank, link.receiver_rank))
        return self.runtime.process_groups.boundary_groups[tuple(sorted(ranks))]

    def _peer_rank_fn(self, plan: _BoundaryExchangePlan, *, data_forward: bool = True):
        from megatron.core.nonuniform_parallel import nonuniform_parallel_distributed_rank

        src_ranks = plan.link.sender_tp_group
        dst_ranks = plan.link.receiver_tp_group
        my_stage = self.runtime.metadata.stage_rank.stage_id

        def peer_rank_of(src_position: int, dst_position: int) -> int:
            if not data_forward:
                src_position, dst_position = dst_position, src_position
            if plan.link.src_stage_id == my_stage:
                return nonuniform_parallel_distributed_rank(dst_ranks[dst_position])
            return nonuniform_parallel_distributed_rank(src_ranks[src_position])

        return peer_rank_of

    def _local_recv_shape(self, *, outgoing: bool, logical_shape) -> tuple[int, ...]:
        """Allocate shape for a receive on the incoming or outgoing boundary.

        Replicated boundaries receive the full logical shape (the legacy
        leader path never consults boundary links). ``recv_prev`` on a
        sequence-sharded boundary receives the destination-side slice of the
        incoming link; ``recv_next`` receives the source-side slice of the
        outgoing link (the backward exchange returns the gradient of this
        side's output shape).
        """

        if not self._sequence_sharded:
            return tuple(int(dim) for dim in logical_shape)
        plan = self._boundary_plan(outgoing=outgoing, logical_shape=logical_shape)
        position = self.runtime.metadata.stage_rank.tp_rank
        return plan.side_shape(src_side=outgoing, position=position)

    def _communicate(
        self,
        *,
        tensor_send_next: torch.Tensor | None,
        tensor_send_prev: torch.Tensor | None,
        recv_prev: bool,
        recv_next: bool,
        tensor_shape,
        wait_on_reqs: bool = True,
    ):
        if self.config.variable_seq_lengths or getattr(self.config, "mtp_standalone", False):
            raise RuntimeError(
                "--nonuniform-parallel-layout does not support variable pipeline tensor shapes"
            )
        # Receives need the shape to allocate, and a sequence-sharded boundary
        # needs it to plan the segments. A replicated send needs neither, so
        # resolving lazily keeps the default (shape-less) constructor usable
        # for the send-only calls the schedule makes.
        logical_shape = (
            self._resolve_logical_shape(tensor_shape)
            if self._sequence_sharded or recv_prev or recv_next
            else None
        )
        ops = []
        roles = set()
        send_buffers = []
        broadcasts = []
        stream_ctx = nullcontext()
        if not wait_on_reqs and self._stream_pool is not None:
            stream = self._stream_pool[self._exchange_seq % self._stream_pool_depth]
            self._exchange_seq += 1
            stream.wait_stream(torch.cuda.current_stream())
            stream_ctx = torch.cuda.stream(stream)

        tensor_recv_prev = None
        tensor_recv_next = None
        with stream_ctx:
            if recv_prev:
                tensor_recv_prev = self._empty_tensor(
                    self._local_recv_shape(outgoing=False, logical_shape=logical_shape)
                )
            if recv_next:
                tensor_recv_next = self._empty_tensor(
                    self._local_recv_shape(outgoing=True, logical_shape=logical_shape)
                )

            def _exchange(send_tensor, recv_tensor, *, outgoing, direction, data_forward):
                sending = send_tensor is not None
                role = f"send_{direction}" if sending else f"recv_{direction}"
                group = self._p2p_group(outgoing=outgoing)
                if sending:
                    # The schedule may replace output.data immediately after
                    # this call. Keep an independent view of the sent storage.
                    send_tensor = send_tensor.detach()
                    if send_tensor.is_cuda:
                        send_tensor.record_stream(torch.cuda.current_stream())
                    send_tensor = send_tensor.contiguous()
                    send_buffers.append(send_tensor)
                if self._sequence_sharded:
                    plan = self._boundary_plan(outgoing=outgoing, logical_shape=logical_shape)
                    tp_rank = self.runtime.metadata.stage_rank.tp_rank
                    ops.extend(segment_p2p_ops(
                        plan.segments if data_forward else plan.backward_segments,
                        send_flat=send_tensor.view(-1) if sending else None,
                        recv_flat=recv_tensor.view(-1) if not sending else None,
                        my_src_position=tp_rank if sending else None,
                        my_dst_position=tp_rank if not sending else None,
                        peer_rank_of=self._peer_rank_fn(plan, data_forward=data_forward),
                        group=group,
                    ))
                    roles.add(role)
                else:
                    if self.runtime.is_tp_leader():
                        peer = (self.runtime.next_stage_leader_rank() if outgoing
                                else self.runtime.prev_stage_leader_rank())
                        ops.append(dist.P2POp(
                            dist.isend if sending else dist.irecv,
                            send_tensor if sending else recv_tensor, peer, group,
                        ))
                        roles.add(role)
                    if not sending:
                        broadcasts.append((role, recv_tensor))

            # Submit the complete duplex exchange before waiting for receives.
            # In particular, send dgrad before waiting for the next activation.
            if tensor_send_next is not None:
                _exchange(tensor_send_next, None, outgoing=True, direction="next", data_forward=True)
            if tensor_send_prev is not None:
                _exchange(tensor_send_prev, None, outgoing=False, direction="prev", data_forward=False)
            if recv_prev:
                _exchange(None, tensor_recv_prev, outgoing=False, direction="prev", data_forward=True)
            if recv_next:
                _exchange(None, tensor_recv_next, outgoing=True, direction="next", data_forward=False)

            # Group both directions so large sends cannot block each other.
            # Boundary groups exclude unrelated replicas/world collectives.
            # Both directions stay in one coalesced batch per group: RCCL
            # enqueues a P2P send at launch time, so submitting sends in their
            # own batches would block before the matching receives are posted.
            grouped_ops = {}
            for op in ops:
                grouped_ops.setdefault(op.group, []).append(op)
            sink = nonuniform_parallel_profiling.get_sink()
            profile_token = -1
            if sink is not None and sink.recording:
                nbytes = sum(
                    op.tensor.nbytes for op in ops if op.tensor is not None
                )
                profile_token = sink.note_reshard_start(nbytes=nbytes, roles=roles)
                if profile_token >= 0:
                    start_event = torch.cuda.Event(enable_timing=True)
                    start_event.record(torch.cuda.current_stream())
                    sink.note_reshard_event(profile_token, start=start_event)
            requests = []
            for group_ops in grouped_ops.values():
                requests.extend(dist.batch_isend_irecv(group_ops))
            batch = _P2PWaitHandle(
                requests, send_buffers, profile_token=profile_token
            )
            handles = {role: batch for role in roles}
            for role, tensor in (("recv_prev", tensor_recv_prev), ("recv_next", tensor_recv_next)):
                if tensor is not None:
                    handles[role] = _P2PWaitHandle([batch], [tensor])
            if broadcasts:
                batch.wait()
                for role, tensor in broadcasts:
                    work = self.runtime.broadcast_tensor_in_tp_group_async(tensor)
                    handles[role] = _P2PWaitHandle([batch, work], [tensor])

        if wait_on_reqs:
            for handle in handles.values():
                handle.wait()
            return tensor_recv_prev, tensor_recv_next, None
        return tensor_recv_prev, tensor_recv_next, (handles or None)

    def _timed_exchange(self, name, exchange, **kwargs):
        """Measure scheduler-visible dependencies without synchronizing an in-flight send."""
        timers = getattr(self.config, "timers", None)
        if timers is None or getattr(timers, "_log_level", 0) < 2:
            return exchange(**kwargs)
        timer = timers(name, log_level=2)
        if not getattr(self.config, "overlap_p2p_comm", False):
            timer.start()
            try:
                return exchange(**kwargs)
            finally:
                timer.stop()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        result = exchange(**kwargs)
        end.record()
        self._p2p_timers.append((timer, begin, end))
        return result

    def _communicate_for_schedule(self, **kwargs):
        """Wait for consumed receives, retaining asynchronous send storage."""

        overlap = getattr(self.config, "overlap_p2p_comm", False)
        if len(self._pending_sends) >= self._stream_pool_depth:
            self._pending_sends.popleft().wait()
        prev, next_, handles = self._communicate(wait_on_reqs=not overlap, **kwargs)
        for role, handle in (handles or {}).items():
            if role.startswith("recv_"):
                handle.wait()
            else:
                self._pending_sends.append(handle)
        return prev, next_, None

    def finish_sends(self) -> None:
        """Drain outstanding sends before gradient finalization or evaluation exit."""

        while self._pending_sends:
            self._pending_sends.popleft().wait()
        if self._p2p_timers:
            # Resolve events only after all schedule sends and receives have been submitted.
            self._p2p_timers[-1][2].synchronize()
            for timer, begin, end in self._p2p_timers:
                timer.set_elapsed(timer.elapsed(reset=False) + begin.elapsed_time(end) / 1000)
            self._p2p_timers.clear()

    def _profile_stage_mark(self, phase: str) -> None:
        """Record one stage-service boundary event (no-op unless profiling).

        Boundary semantics per design doc §5: the interval "recv dependency
        satisfied -> all local compute for that microbatch done" is bracketed
        at this engine boundary — a mark after a recv-bearing method means the
        dependency is satisfied (interval start); a mark at a send-bearing
        method entry means the local compute just finished (interval end).
        First/last stages skip the communicator call but still mark, so the
        interval stays defined there too. Pairing is FIFO per phase.
        """
        sink = nonuniform_parallel_profiling.get_sink()
        if sink is None or not sink.recording:
            return
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream())
        sink.note_stage_event(phase, event)

    # ------------------------------------------------------------------
    # Schedule-facing API (vanilla 1F1B contract)
    # ------------------------------------------------------------------

    def recv_forward(self, tensor_shapes, is_first_stage: bool):
        """Receive forward activations from the previous pipeline stage."""

        unwrap_tensor_shapes = False
        if is_single_shape(tensor_shapes):
            unwrap_tensor_shapes = True
            tensor_shapes = [tensor_shapes]
        input_tensors = []
        for tensor_shape in tensor_shapes:
            if is_first_stage:
                input_tensors.append(None)
            else:
                input_tensor, _, _ = self._timed_exchange(
                    "forward-recv", self._communicate_for_schedule,
                    tensor_send_next=None,
                    tensor_send_prev=None,
                    recv_prev=True,
                    recv_next=False,
                    tensor_shape=tensor_shape,
                )
                input_tensors.append(input_tensor)
        self._profile_stage_mark("fwd")
        return input_tensors[0] if unwrap_tensor_shapes else input_tensors

    def recv_backward(self, tensor_shapes, is_last_stage: bool):
        """Receive activation gradients from the next pipeline stage."""

        unwrap_tensor_shapes = False
        if is_single_shape(tensor_shapes):
            unwrap_tensor_shapes = True
            tensor_shapes = [tensor_shapes]
        output_tensor_grads = []
        for tensor_shape in tensor_shapes:
            if is_last_stage:
                output_tensor_grads.append(None)
            else:
                _, output_tensor_grad, _ = self._timed_exchange(
                    "backward-recv", self._communicate_for_schedule,
                    tensor_send_next=None,
                    tensor_send_prev=None,
                    recv_prev=False,
                    recv_next=True,
                    tensor_shape=tensor_shape,
                )
                output_tensor_grads.append(output_tensor_grad)
        self._profile_stage_mark("bwd")
        return output_tensor_grads[0] if unwrap_tensor_shapes else output_tensor_grads

    def send_forward(self, output_tensors, is_last_stage: bool) -> None:
        """Send forward activations to the next pipeline stage."""

        self._profile_stage_mark("fwd")
        if not isinstance(output_tensors, list):
            output_tensors = [output_tensors]
        for output_tensor in output_tensors:
            if not is_last_stage:
                self._timed_exchange(
                    "forward-send", self._communicate_for_schedule,
                    tensor_send_next=output_tensor,
                    tensor_send_prev=None,
                    recv_prev=False,
                    recv_next=False,
                    tensor_shape=None,
                )

    def send_backward(self, input_tensor_grads, is_first_stage: bool) -> None:
        """Send activation gradients to the previous pipeline stage."""

        self._profile_stage_mark("bwd")
        if not isinstance(input_tensor_grads, list):
            input_tensor_grads = [input_tensor_grads]
        for input_tensor_grad in input_tensor_grads:
            if not is_first_stage:
                self._timed_exchange(
                    "backward-send", self._communicate_for_schedule,
                    tensor_send_next=None,
                    tensor_send_prev=input_tensor_grad,
                    recv_prev=False,
                    recv_next=False,
                    tensor_shape=None,
                )

    def send_forward_recv_backward(self, output_tensors, tensor_shapes, is_last_stage: bool):
        """Send forward activations and receive their gradients."""

        self._profile_stage_mark("fwd")
        unwrap_output_tensors = False
        if not isinstance(output_tensors, list):
            unwrap_output_tensors = True
            output_tensors = [output_tensors]
        if not isinstance(tensor_shapes, list):
            tensor_shapes = [tensor_shapes]
        output_tensor_grads = []
        for output_tensor, tensor_shape in zip(output_tensors, tensor_shapes):
            if is_last_stage:
                output_tensor_grads.append(None)
            else:
                _, output_tensor_grad, _ = self._timed_exchange(
                    "forward-send-backward-recv", self._communicate_for_schedule,
                    tensor_send_next=output_tensor,
                    tensor_send_prev=None,
                    recv_prev=False,
                    recv_next=True,
                    tensor_shape=tensor_shape,
                )
                output_tensor_grads.append(output_tensor_grad)
        self._profile_stage_mark("bwd")
        return output_tensor_grads[0] if unwrap_output_tensors else output_tensor_grads

    def send_backward_recv_forward(self, input_tensor_grads, tensor_shapes, is_first_stage: bool):
        """Send activation gradients and receive forward activations."""

        self._profile_stage_mark("bwd")
        unwrap_input_tensor_grads = False
        if not isinstance(input_tensor_grads, list):
            unwrap_input_tensor_grads = True
            input_tensor_grads = [input_tensor_grads]
        if not isinstance(tensor_shapes, list):
            tensor_shapes = [tensor_shapes]
        input_tensors = []
        for input_tensor_grad, tensor_shape in zip(input_tensor_grads, tensor_shapes):
            if is_first_stage:
                input_tensors.append(None)
            else:
                input_tensor, _, _ = self._timed_exchange(
                    "backward-send-forward-recv", self._communicate_for_schedule,
                    tensor_send_next=None,
                    tensor_send_prev=input_tensor_grad,
                    recv_prev=True,
                    recv_next=False,
                    tensor_shape=tensor_shape,
                )
                input_tensors.append(input_tensor)
        self._profile_stage_mark("fwd")
        return input_tensors[0] if unwrap_input_tensor_grads else input_tensors

    def send_forward_recv_forward(
        self,
        output_tensor: torch.Tensor,
        recv_prev: bool,
        tensor_shape,
        overlap_p2p_comm: bool = False,
    ):
        """Send and receive forward activations across adjacent stages."""

        input_tensor, _, handles = self._timed_exchange(
            "forward-send-forward-recv", self._communicate,
            tensor_send_next=output_tensor,
            tensor_send_prev=None,
            recv_prev=recv_prev,
            recv_next=False,
            tensor_shape=tensor_shape,
            wait_on_reqs=not overlap_p2p_comm,
        )
        if overlap_p2p_comm:
            return input_tensor, handles
        return input_tensor

    def send_backward_recv_backward(
        self,
        input_tensor_grad: torch.Tensor,
        recv_next: bool,
        tensor_shape,
        overlap_p2p_comm: bool = False,
    ):
        """Send and receive activation gradients across adjacent stages."""

        _, output_tensor_grad, handles = self._timed_exchange(
            "backward-send-backward-recv", self._communicate,
            tensor_send_next=None,
            tensor_send_prev=input_tensor_grad,
            recv_prev=False,
            recv_next=recv_next,
            tensor_shape=tensor_shape,
            wait_on_reqs=not overlap_p2p_comm,
        )
        if overlap_p2p_comm:
            return output_tensor_grad, handles
        return output_tensor_grad

    def send_forward_backward_recv_forward_backward(
        self,
        output_tensor: torch.Tensor,
        input_tensor_grad: torch.Tensor,
        recv_prev: bool,
        recv_next: bool,
        tensor_shape,
    ):
        """Exchange forward activations and backward gradients together."""

        input_tensor, output_tensor_grad, _ = self._timed_exchange(
            "forward-backward-send-forward-backward-recv", self._communicate,
            tensor_send_next=output_tensor,
            tensor_send_prev=input_tensor_grad,
            recv_prev=recv_prev,
            recv_next=recv_next,
            tensor_shape=tensor_shape,
        )
        return input_tensor, output_tensor_grad
