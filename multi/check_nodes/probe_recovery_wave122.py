#!/usr/bin/env python3
"""Replay the e118075 Wave 122 P2P graph on one node with eight DCUs.

See docs/recovery_wave122_probe.md for the container launch and evidence limits.
This probe deliberately does not import Megatron or change recovery scheduling.
"""

import argparse
import faulthandler
import json
import os
import socket
import time
import traceback
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

WORLD_SIZE = 8
STATES = ("master", "model", "exp_avg", "exp_avg_sq")
QKV_PAIRS = ((4, 0), (4, 1), (5, 2), (5, 3), (6, 4), (6, 5), (7, 6))


@dataclass(frozen=True)
class Message:
    """One matched send/receive, in the original global message order."""

    source: int
    target: int
    layer: int
    parameter: str
    state: str
    numel: int
    offset: int
    length: int

    @property
    def dtype(self) -> torch.dtype:
        return torch.bfloat16 if self.state == "model" else torch.float32

    @property
    def nbytes(self) -> int:
        return self.numel * (2 if self.state == "model" else 4)

    @property
    def payload_key(self) -> tuple:
        # Unpartitioned layer norms reuse the same source for all four targets.
        # Partitioned payloads have different offsets and separate allocations,
        # as in _extract_segment_payload's torch.cat path.
        return (self.source, self.layer, self.parameter, self.state, self.offset, self.length)

    def describe(self, rank: int, index: int) -> dict:
        """Describe a local endpoint without reading tensor contents."""
        sending = rank == self.source
        peer = self.target if sending else self.source
        return dict(
            index=index,
            op="isend" if sending else "irecv",
            logical_peer=peer,
            distributed_peer=peer,
            source_rank=self.source,
            target_rank=self.target,
            layer=self.layer,
            parameter=self.parameter,
            state=self.state,
            dtype=str(self.dtype),
            numel=self.numel,
            nbytes=self.nbytes,
            chunk_offset=0,
            reduced_axis_offset=self.offset,
            reduced_axis_length=self.length,
        )


def build_waves(case: str) -> dict[int, list[Message]]:
    """Reconstruct the logged batches without regrouping messages by peer."""
    qkv = [
        Message(source, target, 12, "self_attention.linear_qkv.weight", state,
                3 * 1024 * 1024, target * 768, 768)
        for state in STATES
        for source, target in QKV_PAIRS
    ]
    # Wave 121 ends after the first three exp_avg_sq messages. The last
    # Wave 122 QKV message (7 -> 6) is reconstructed from rank 7's intact log
    # and the prior dc6d0f1 rank 6 trace; the new rank 6 JSON was truncated.
    wave122 = qkv[24:]
    for layer, parameter, numel in (
        (12, "self_attention.q_layernorm.weight", 128),
        (13, "input_layernorm.weight", 4096),
    ):
        for state in STATES:
            wave122.extend(Message(4, target, layer, parameter, state, numel, 0, 1)
                           for target in range(4))
    wave122.extend(
        Message(source, target, 13, "mlp.linear_fc1.weight", "master",
                12 * 1024 * 1024, target * 1536, 1536)
        for source, target in QKV_PAIRS[:4]
    )
    return {121: qkv[:24], 122: wave122} if case == "wave121-122" else {122: wave122}


def prepare_buffers(
    waves: dict[int, list[Message]], rank: int, device: torch.device
) -> tuple[dict[Message, torch.Tensor], dict[Message, torch.Tensor]]:
    """Allocate all payloads and references before any P2P is in flight."""
    messages = [message for wave in waves.values() for message in wave]
    seeds = {key: i for i, key in enumerate(dict.fromkeys(m.payload_key for m in messages))}
    payloads = {}
    buffers = {}
    expected = {}
    for message in messages:
        if rank not in (message.source, message.target):
            continue
        key = message.payload_key
        if key not in payloads:
            # All values are exactly representable in BF16. The pattern varies
            # across elements and payloads, detecting reordered/partial data.
            pattern = torch.arange(message.numel, dtype=torch.int32, device=device)
            pattern.add_(seeds[key]).remainder_(251).sub_(125)
            payloads[key] = pattern.to(message.dtype)
        if rank == message.source:
            buffers[message] = payloads[key]
        else:
            expected[message] = payloads[key]
            buffers[message] = torch.full_like(payloads[key], float("nan"))
    return buffers, expected


class EventLog:
    """One flushed JSONL file per worker; no interleaved multi-rank writes."""

    def __init__(self, output, **context):
        self.output = output
        self.context = context
        self.last_event = None

    def write(self, event: str, **fields) -> None:
        print(json.dumps(dict(self.context, event=event, time_ns=time.time_ns(),
                              monotonic_ns=time.monotonic_ns(), **fields), sort_keys=True),
              file=self.output, flush=True)
        self.last_event = event


def submit_and_wait(ops: list, device: torch.device, log: EventLog) -> None:
    """Keep Work and device completion distinguishable in the failure logs."""
    log.write("BATCH_START", op_count=len(ops))
    requests = dist.batch_isend_irecv(ops) if ops else []
    log.write("BATCH_SUBMITTED", work_count=len(requests))
    for index, request in enumerate(requests):
        log.write("WORK_WAIT_START", work_index=index)
        request.wait()
        log.write("WORK_WAIT_DONE", work_index=index)
    log.write("DEVICE_WAIT_START")
    torch.cuda.synchronize(device)
    log.write("DEVICE_WAIT_DONE")


def align(store: dist.Store, key: str, rank: int, timeout: timedelta, log: EventLog) -> None:
    """Wait for all eight participants through the independent Store connection."""
    keys = [f"{key}/{peer}" for peer in range(WORLD_SIZE)]
    store.set(keys[rank], "1")
    log.write("STORE_WAIT_START", key=key, participants=list(range(WORLD_SIZE)))
    store.wait(keys, timeout)
    log.write("STORE_WAIT_DONE", key=key)


def replay(
    waves: dict[int, list[Message]], rank: int, device: torch.device,
    group: dist.ProcessGroup, store: dist.Store, repeat: int,
    timeout: timedelta, log: EventLog,
) -> None:
    """Preallocate, preconnect, then replay complete waves with host alignment."""
    log.context.update(phase="prepare", iteration=None, wave=None)
    log.write("PREPARE_START")
    buffers, expected = prepare_buffers(waves, rank, device)
    local = {wave: [m for m in messages if m in buffers] for wave, messages in waves.items()}
    batches = {
        wave: [dist.P2POp(dist.isend if m.source == rank else dist.irecv, buffers[m],
                         m.target if m.source == rank else m.source, group) for m in messages]
        for wave, messages in local.items()
    }
    probe = torch.zeros(1, dtype=torch.uint8, device=device)
    torch.cuda.synchronize(device)
    log.write("PREPARE_DONE")
    align(store, "prepared", rank, timeout, log)

    log.context["phase"] = "preconnect"
    pairs = sorted({(m.source, m.target) for messages in waves.values() for m in messages})
    for source, target in pairs:
        if rank not in (source, target):
            continue
        log.write("PRECONNECT_START", source=source, target=target)
        sending = rank == source
        op = dist.P2POp(dist.isend if sending else dist.irecv, probe,
                       target if sending else source, group)
        submit_and_wait([op], device, log)
        log.write("PRECONNECT_DONE", source=source, target=target)
    align(store, "preconnected", rank, timeout, log)

    for iteration in range(repeat):
        for wave, messages in local.items():
            log.context.update(phase="replay", iteration=iteration, wave=wave)
            key = f"iteration/{iteration}/wave/{wave}"
            # Reset receives every time so an old successful replay cannot mask
            # a missing write. No other rank has unfinished work at this point.
            log.write("RESET_START")
            for message in messages:
                if message in expected:
                    buffers[message].fill_(float("nan"))
            torch.cuda.synchronize(device)
            align(store, f"{key}/ready", rank, timeout, log)
            log.write("WAVE_START", ops=[m.describe(rank, i) for i, m in enumerate(messages)])
            submit_and_wait(batches[wave], device, log)
            log.write("WAVE_DONE")
            align(store, f"{key}/done", rank, timeout, log)
            log.write("WAVE_ALIGNED")
            # Validation launches device operations only after EVERY peer has
            # fenced the wave; a successful sender must not perturb a stuck receiver.
            log.write("VERIFY_START")
            for message in messages:
                if message in expected and not torch.equal(buffers[message], expected[message]):
                    raise RuntimeError(f"received data mismatch: {message}")
            log.write("VERIFY_DONE", received_count=sum(m in expected for m in messages))
            align(store, f"{key}/verified", rank, timeout, log)


def positive_int(value: str) -> int:
    """Accept positive CLI limits, rejecting zero and negative timeouts/repeats."""
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the two exact replay cases, without altering the captured batches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("wave122", "wave121-122"), default="wave122")
    parser.add_argument("--repeat", type=positive_int, default=1)
    parser.add_argument("--timeout-seconds", type=positive_int, default=60)
    parser.add_argument("--log-dir", type=Path, required=True, help="fresh directory for this run")
    return parser.parse_args(argv)


def main() -> None:
    """Run under one torchrun worker per DCU, using the existing container torch."""
    args = parse_args()
    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != WORLD_SIZE:
        raise ValueError("this captured graph requires exactly 8 workers")
    args.log_dir.mkdir(parents=True, exist_ok=True)
    # Exclusive creation rejects accidentally reusing a prior run's output.
    with (args.log_dir / f"rank{rank}.jsonl").open("x", encoding="utf-8") as output:
        log = EventLog(output, logical_rank=rank, distributed_rank=rank, local_rank=local_rank,
                       case=args.case, phase="init", iteration=None, wave=None)
        faulthandler.enable()
        faulthandler.dump_traceback_later(args.timeout_seconds + 5, repeat=True)
        try:
            log.write("INIT_START", hostname=socket.gethostname(), pid=os.getpid(),
                      timeout_seconds=args.timeout_seconds, repeat=args.repeat,
                      torch_version=torch.__version__, torch_git=torch.version.git_version,
                      hip_version=torch.version.hip,
                      environment={k: v for k, v in sorted(os.environ.items())
                                   if k.startswith(("NCCL_", "RCCL_", "TORCH_NCCL_", "HSA_",
                                                    "HIP_", "CUDA_", "ROCR_"))
                                   or k in ("LAUNCH_BACKEND", "OMP_NUM_THREADS")})
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            timeout = timedelta(seconds=args.timeout_seconds)
            dist.init_process_group("nccl", timeout=timeout, device_id=device)
            store = dist.PrefixStore(f"wave122-probe/{args.case}",
                                     dist.distributed_c10d._get_default_store().clone())
            group = dist.new_group(list(range(WORLD_SIZE)), backend="nccl", timeout=timeout)
            # Initialize the group with all ranks before subset P2P preconnections.
            warmup = torch.ones(1, device=device)
            dist.all_reduce(warmup, group=group)
            torch.cuda.synchronize(device)
            log.write("INIT_DONE", device=str(device),
                      device_properties=str(torch.cuda.get_device_properties(device)),
                      nccl_version=torch.cuda.nccl.version())
            waves = build_waves(args.case)
            log.write("MANIFEST", waves={wave: dict(
                message_count=len(messages), nbytes=sum(m.nbytes for m in messages),
                ops=[m.describe(rank, i) for i, m in enumerate(
                    m for m in messages if rank in (m.source, m.target))])
                for wave, messages in waves.items()})
            with torch.cuda.stream(torch.cuda.Stream(device=device)):
                replay(waves, rank, device, group, store, args.repeat, timeout, log)
            log.context.update(phase="teardown", iteration=None, wave=None)
            log.write("TEARDOWN_START")
            dist.destroy_process_group(group)
            dist.destroy_process_group()
            log.write("RUN_PASS")
            print(f"rank={rank} case={args.case} repeat={args.repeat} PASS", flush=True)
        except BaseException as error:
            log.write("RUN_ERROR", failed_after=log.last_event,
                      error=repr(error), traceback=traceback.format_exc())
            # Do not attempt collective cleanup on a failed communicator. The
            # torchrun supervisor and outer timeout terminate the worker group.
            raise
        finally:
            faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
