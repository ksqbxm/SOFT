# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""C5: the unified reshard primitive for nonuniform parallel exchanges.

Every exchange in the executor that moves a logical tensor between two rank
partitions — pipeline-boundary activations (sequence-sharded or replicated),
staged gradient reshard segments, and recovery parameter migration — reduces
to the same static question: given how the logical flat index space is split
across the source ranks and how it is split across the destination ranks,
which (source position, destination position) pairs exchange which flat
ranges?  This module is the single answer (C5); callers only supply the two
partitions and execute the returned segments on their transport of choice
(pairwise ``isend``/``irecv``, ``all_to_all_single`` splits, or plain copies).

The flat model: a logical tensor whose leading axis carries the partition is
viewed as its flat ``numel`` with dim-0-major contiguity, so every shard is
one contiguous flat range.  ``rank_logical_range`` uses the same
floor-division formula everywhere (``_rank_logical_range`` semantics kept
bit-identical), which is what makes chunk boundaries rank-invariant.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist


def rank_logical_range(length: int, degree: int, position: int) -> tuple[int, int]:
    """Floor-division [start, end) range of ``position`` in a ``degree``-way split."""

    if length <= 0:
        return (0, 0)
    base, remainder = divmod(length, degree)
    start = position * base + min(position, remainder)
    end = start + base + (1 if position < remainder else 0)
    return (start, end)


@dataclass(frozen=True)
class TensorPartition:
    """How a logical flat index space is split across a rank group.

    ``axis is None`` marks a replicated partition: every position holds the
    full range.  For an axis partition, position ``p`` holds
    ``rank_logical_range(numel, degree, p)``.
    """

    degree: int
    axis: int | None = None

    @staticmethod
    def replicated() -> "TensorPartition":
        return TensorPartition(degree=1, axis=None)

    @staticmethod
    def sharded(degree: int) -> "TensorPartition":
        if degree < 1:
            raise ValueError(f"sharded partition degree must be >= 1, got {degree}")
        return TensorPartition(degree=degree, axis=0)

    def position_range(self, total_numel: int, position: int) -> tuple[int, int]:
        if self.axis is None:
            return (0, total_numel)
        return rank_logical_range(total_numel, self.degree, position)


@dataclass(frozen=True)
class ReshardSegment:
    """One flat-range exchange between a source position and a destination position."""

    src_position: int
    dst_position: int
    src_start: int
    dst_start: int
    length: int

    def __post_init__(self) -> None:
        if self.length < 0:
            raise ValueError(f"segment length must be >= 0, got {self.length}")


def build_reshard_segments(
    total_numel: int, src: TensorPartition, dst: TensorPartition
) -> tuple[ReshardSegment, ...]:
    """Intersect two partitions of the same logical flat space into exchange segments.

    The returned segments tile the destination exactly: every destination
    position's range is covered once, sliced at source-range boundaries.  A
    replicated source originates only from position 0 (single leader copy); a
    replicated destination receives the full range from every source owner on
    position 0 only when the destination truly has one holder — fan-out to
    every replicated holder is the caller's broadcast decision, not the
    primitive's (exchanges must stay point-to-point).
    """

    if total_numel < 0:
        raise ValueError(f"total_numel must be >= 0, got {total_numel}")
    if src.degree < 1 or dst.degree < 1:
        raise ValueError("partition degrees must be >= 1")
    segments: list[ReshardSegment] = []
    src_origins = (0,) if src.axis is None else tuple(range(src.degree))
    dst_holders = (0,) if dst.axis is None else tuple(range(dst.degree))
    for dst_position in dst_holders:
        dst_start, dst_end = dst.position_range(total_numel, dst_position)
        for src_position in src_origins:
            src_start, src_end = src.position_range(total_numel, src_position)
            lo = max(src_start, dst_start)
            hi = min(src_end, dst_end)
            if hi <= lo:
                continue
            segments.append(
                ReshardSegment(
                    src_position=src_position,
                    dst_position=dst_position,
                    src_start=lo - src_start,
                    dst_start=lo - dst_start,
                    length=hi - lo,
                )
            )
    return tuple(segments)


def segments_all_to_all_splits(
    segments: tuple[ReshardSegment, ...], *, src_degree: int, dst_degree: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Fold segments into (send_splits, recv_splits) for ``dist.all_to_all_single``.

    The group must contain ``src_degree * dst_degree`` ranks addressed as
    ``src_position * dst_degree + dst_position`` (source-major).  Ranks with
    no segments contribute zero-sized splits, keeping the collective flat.
    """

    send = [0] * (src_degree * dst_degree)
    recv = [0] * (src_degree * dst_degree)
    for segment in segments:
        send[segment.src_position * dst_degree + segment.dst_position] += segment.length
        recv[segment.src_position * dst_degree + segment.dst_position] += segment.length
    return tuple(send), tuple(recv)


def segment_p2p_ops(
    segments: tuple[ReshardSegment, ...],
    *,
    send_flat: torch.Tensor | None,
    recv_flat: torch.Tensor | None,
    my_src_position: int | None,
    my_dst_position: int | None,
    peer_rank_of,
    group: Any = None,
) -> list[Any]:
    """Build the pairwise ``P2POp`` list for the segments this rank participates in.

    ``peer_rank_of(src_position, dst_position)`` maps a segment to the peer's
    distributed rank (the other side of the pair).  Returns ops ready for
    ``dist.batch_isend_irecv``; empty list when this rank exchanges nothing.
    """

    ops: list[Any] = []
    for segment in segments:
        if segment.length == 0:
            continue
        if my_src_position is not None and segment.src_position == my_src_position:
            if send_flat is None:
                raise RuntimeError("send segment matched but no send tensor was provided")
            ops.append(
                dist.P2POp(
                    dist.isend,
                    send_flat.narrow(0, segment.src_start, segment.length),
                    peer_rank_of(segment.src_position, segment.dst_position),
                    group,
                )
            )
        if my_dst_position is not None and segment.dst_position == my_dst_position:
            if recv_flat is None:
                raise RuntimeError("recv segment matched but no recv tensor was provided")
            ops.append(
                dist.P2POp(
                    dist.irecv,
                    recv_flat.narrow(0, segment.dst_start, segment.length),
                    peer_rank_of(segment.src_position, segment.dst_position),
                    group,
                )
            )
    return ops
