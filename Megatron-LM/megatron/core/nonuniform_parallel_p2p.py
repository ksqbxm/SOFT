# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Leader-only pipeline communication for nonuniform parallel replicas."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from megatron.core.pipeline_parallel.p2p_communication import is_single_shape


class NonuniformPipelineCommunicator:
    """Leader-only pipeline communicator for dense GPT nonuniform parallel v2."""

    def __init__(self, runtime: "NonuniformParallelRuntime", config: Any):
        self.runtime = runtime
        self.pp_group = runtime.pp_group
        self.config = config
        self.virtual_pipeline_model_parallel_size = getattr(
            config, "virtual_pipeline_model_parallel_size", None
        )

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

    def _empty_tensor(self, tensor_shape) -> torch.Tensor:
        if self.config.pipeline_dtype is None:
            raise RuntimeError(
                "pipeline_dtype must be provided for nonuniform parallel pipeline receives"
            )
        if tensor_shape is None:
            raise RuntimeError(
                "tensor_shape must be provided for nonuniform parallel pipeline receives"
            )
        return torch.empty(
            tensor_shape,
            requires_grad=True,
            device=torch.cuda.current_device(),
            dtype=self.config.pipeline_dtype,
        )

    def _communicate_one(
        self,
        *,
        tensor_send_next: torch.Tensor | None,
        tensor_send_prev: torch.Tensor | None,
        recv_prev: bool,
        recv_next: bool,
        tensor_shape,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self.config.variable_seq_lengths or self.config.mtp_standalone:
            raise RuntimeError(
                "--nonuniform-parallel-layout does not support variable pipeline tensor shapes"
            )

        tensor_recv_prev = self._empty_tensor(tensor_shape) if recv_prev else None
        tensor_recv_next = self._empty_tensor(tensor_shape) if recv_next else None
        ops = []
        if self.runtime.is_tp_leader():
            if tensor_send_next is not None:
                ops.append(
                    dist.P2POp(dist.isend, tensor_send_next, self.runtime.next_stage_leader_rank())
                )
            if tensor_recv_prev is not None:
                ops.append(
                    dist.P2POp(dist.irecv, tensor_recv_prev, self.runtime.prev_stage_leader_rank())
                )
            if tensor_send_prev is not None:
                ops.append(
                    dist.P2POp(dist.isend, tensor_send_prev, self.runtime.prev_stage_leader_rank())
                )
            if tensor_recv_next is not None:
                ops.append(
                    dist.P2POp(dist.irecv, tensor_recv_next, self.runtime.next_stage_leader_rank())
                )
            if ops:
                for req in dist.batch_isend_irecv(ops):
                    req.wait()

        if tensor_recv_prev is not None:
            self.runtime.broadcast_tensor_in_tp_group(tensor_recv_prev)
        if tensor_recv_next is not None:
            self.runtime.broadcast_tensor_in_tp_group(tensor_recv_next)
        return tensor_recv_prev, tensor_recv_next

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
        if not wait_on_reqs:
            raise RuntimeError(
                "--nonuniform-parallel-layout does not support overlapped P2P communication"
            )
        tensor_recv_prev, tensor_recv_next = self._communicate_one(
            tensor_send_next=tensor_send_next,
            tensor_send_prev=tensor_send_prev,
            recv_prev=recv_prev,
            recv_next=recv_next,
            tensor_shape=tensor_shape,
        )
        return tensor_recv_prev, tensor_recv_next, None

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
                input_tensor, _, _ = self._communicate(
                    tensor_send_next=None,
                    tensor_send_prev=None,
                    recv_prev=True,
                    recv_next=False,
                    tensor_shape=tensor_shape,
                )
                input_tensors.append(input_tensor)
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
                _, output_tensor_grad, _ = self._communicate(
                    tensor_send_next=None,
                    tensor_send_prev=None,
                    recv_prev=False,
                    recv_next=True,
                    tensor_shape=tensor_shape,
                )
                output_tensor_grads.append(output_tensor_grad)
        return output_tensor_grads[0] if unwrap_tensor_shapes else output_tensor_grads

    def send_forward(self, output_tensors, is_last_stage: bool) -> None:
        """Send forward activations to the next pipeline stage."""

        if not isinstance(output_tensors, list):
            output_tensors = [output_tensors]
        for output_tensor in output_tensors:
            if not is_last_stage:
                self._communicate(
                    tensor_send_next=output_tensor,
                    tensor_send_prev=None,
                    recv_prev=False,
                    recv_next=False,
                    tensor_shape=None,
                )

    def send_backward(self, input_tensor_grads, is_first_stage: bool) -> None:
        """Send activation gradients to the previous pipeline stage."""

        if not isinstance(input_tensor_grads, list):
            input_tensor_grads = [input_tensor_grads]
        for input_tensor_grad in input_tensor_grads:
            if not is_first_stage:
                self._communicate(
                    tensor_send_next=None,
                    tensor_send_prev=input_tensor_grad,
                    recv_prev=False,
                    recv_next=False,
                    tensor_shape=None,
                )

    def send_forward_recv_backward(self, output_tensors, tensor_shapes, is_last_stage: bool):
        """Send forward activations and receive their gradients."""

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
                _, output_tensor_grad, _ = self._communicate(
                    tensor_send_next=output_tensor,
                    tensor_send_prev=None,
                    recv_prev=False,
                    recv_next=True,
                    tensor_shape=tensor_shape,
                )
                output_tensor_grads.append(output_tensor_grad)
        return output_tensor_grads[0] if unwrap_output_tensors else output_tensor_grads

    def send_backward_recv_forward(self, input_tensor_grads, tensor_shapes, is_first_stage: bool):
        """Send activation gradients and receive forward activations."""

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
                input_tensor, _, _ = self._communicate(
                    tensor_send_next=None,
                    tensor_send_prev=input_tensor_grad,
                    recv_prev=True,
                    recv_next=False,
                    tensor_shape=tensor_shape,
                )
                input_tensors.append(input_tensor)
        return input_tensors[0] if unwrap_input_tensor_grads else input_tensors

    def send_forward_recv_forward(
        self,
        output_tensor: torch.Tensor,
        recv_prev: bool,
        tensor_shape,
        overlap_p2p_comm: bool = False,
    ):
        """Send and receive forward activations across adjacent stages."""

        input_tensor, _, _ = self._communicate(
            tensor_send_next=output_tensor,
            tensor_send_prev=None,
            recv_prev=recv_prev,
            recv_next=False,
            tensor_shape=tensor_shape,
            wait_on_reqs=not overlap_p2p_comm,
        )
        return input_tensor

    def send_backward_recv_backward(
        self,
        input_tensor_grad: torch.Tensor,
        recv_next: bool,
        tensor_shape,
        overlap_p2p_comm: bool = False,
    ):
        """Send and receive activation gradients across adjacent stages."""

        _, output_tensor_grad, _ = self._communicate(
            tensor_send_next=None,
            tensor_send_prev=input_tensor_grad,
            recv_prev=False,
            recv_next=recv_next,
            tensor_shape=tensor_shape,
            wait_on_reqs=not overlap_p2p_comm,
        )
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

        input_tensor, output_tensor_grad, _ = self._communicate(
            tensor_send_next=output_tensor,
            tensor_send_prev=input_tensor_grad,
            recv_prev=recv_prev,
            recv_next=recv_next,
            tensor_shape=tensor_shape,
        )
        return input_tensor, output_tensor_grad
