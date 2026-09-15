# Copyright (c) 2026, Hygon Information Technology Co., Ltd.

"""Distributed regression: ``dist.split_group`` across a default-world rebuild.

The destroy-and-rebuild recovery path replaces the default world, and the
reconfigure that follows re-creates every subgroup through the batched
``dist.split_group`` path. That combination used to kill all survivors with
SIGSEGV, with no failed rank involved at all:

* torch's ``ProcessGroupNCCL::groupRanks()`` only synthesises the iota rank
  mapping when the process group is the process's FIRST one (``local_id_ == 0``,
  from the process-wide ``process_group_id`` counter). Every later default
  world falls through to ``options_->global_ranks_in_group``, which
  ``init_process_group`` leaves empty — only ``ProcessGroupNCCL::split()``
  ever fills it.
* ``split()`` then walks ``globalRanksInGroup.emplace_back(groupRanks()[rank])``
  over that empty vector, i.e. dereferences ``nullptr + rank * 8``.

``reinitialize_nonuniform_distributed_world`` therefore hands the replacement
world a ``ProcessGroupNCCL.Options`` with the identity mapping pre-seeded
(``_replacement_default_world_pg_options``). This test is the RCCL-level guard
for that contract: it rebuilds the default world exactly like the production
recovery path and then expects the batched split path to still be usable.

The rebuild runs in one spawned child process per outer rank, because the
assertion is about the PROCESS's first default group: a pytest session where an
earlier test already initialized the default group (or only created NCCL
groups) leaves the process-wide counter non-zero, so even the unseeded
generation-1 world is no longer the first one and the process dies in ``split``
for reasons that have nothing to do with this regression.

Must be launched with ``torchrun --nproc-per-node 8`` (same as the rest of the
distributed nonuniform suite); a regression here does not fail an assertion, it
kills the rank with SIGSEGV inside ``ProcessGroupNCCL::split``.
"""

import os
import time
from queue import Empty

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import megatron.core.nonuniform_parallel as nonuniform_parallel

pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="nonuniform parallel distributed tests require CUDA"
    ),
    pytest.mark.skipif(
        int(os.environ.get("WORLD_SIZE", "1")) != 8,
        reason="nonuniform parallel distributed tests must be launched with torchrun --nproc-per-node 8",
    ),
]

# Read at import time, before any test runs. The hcu ``parse_args`` mpirun
# branch rewrites RANK/WORLD_SIZE in the process environment when
# LAUNCH_BACKEND is not torchrun (see AGENTS.md), so an earlier test in the
# same session can leave RANK=-1 behind — inheriting that would hand every
# child the same bogus rank and hang its world.
_LAUNCH_RANK = int(os.environ.get("RANK", "-1"))
_LAUNCH_WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
_LAUNCH_MASTER_PORT = int(os.environ.get("MASTER_PORT", "29500"))


def _split_rounds(split_ranks: list[list[int]]) -> None:
    """One batched split round that every rank enters, then a sanity reduce."""

    local_group = dist.split_group(split_ranks=split_ranks)
    if local_group is None:
        return
    expected = float(dist.get_world_size(group=local_group))
    value = torch.ones(4, device="cuda")
    dist.all_reduce(value, group=local_group)
    torch.cuda.synchronize()
    assert value[0].item() == expected, f"split group SUM {value[0].item()} != {expected}"


def _rebuild_worker(rank: int, world_size: int, port: int, result_queue) -> None:
    """One rank of an isolated world that rebuilds its default group in-process."""

    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        WORLD_SIZE=str(world_size),
        # The child rendezvouses on its own store; the torchrun agent store
        # belongs to the outer world and must not be picked up here.
        TORCHELASTIC_USE_AGENT_STORE="False",
    )
    try:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device_id = torch.device(f"cuda:{local_rank}")

        # Generation 1: a plain default world (device-bound, like
        # initialize_nonuniform_distributed) and its batched subgroups.
        dist.init_process_group(backend="nccl", device_id=device_id)
        rendezvous_store = dist.distributed_c10d._get_default_store()
        dist.barrier()
        _split_rounds([[0, 1], [2, 3], [4, 5], [6, 7]])
        _split_rounds([[0, 1, 2, 3], [4, 5, 6, 7]])
        dist.barrier()

        # Generation 2: destroy the default world and rebuild it in the same
        # process, exactly like reinitialize_nonuniform_distributed_world does
        # (PrefixStore over the captured store, identity rank mapping seeded).
        dist.destroy_process_group()
        dist.init_process_group(
            backend="nccl",
            store=dist.PrefixStore(
                "nonuniform-parallel-recovery/regression-epoch-2", rendezvous_store
            ),
            rank=rank,
            world_size=world_size,
            device_id=device_id,
            pg_options=nonuniform_parallel._replacement_default_world_pg_options(world_size),
        )
        try:
            assert dist.get_world_size() == world_size
            dist.barrier()

            # The whole point of the seed: the batched split path must survive
            # the rebuild instead of dereferencing an empty groupRanks().
            _split_rounds([[0, 1], [2, 3], [4, 5], [6, 7]])
            _split_rounds([[0, 2, 4, 6], [1, 3, 5, 7]])
            dist.barrier()

            value = torch.ones(1024, device="cuda")
            for _ in range(4):
                dist.all_reduce(value)
            torch.cuda.synchronize()
            assert value[0].item() == float(
                world_size**4
            ), f"rebuilt default world is not fully functional: {value[0].item()}"
        finally:
            dist.destroy_process_group()
        result_queue.put((rank, True, None))
    except Exception:
        import traceback

        result_queue.put((rank, False, traceback.format_exc()))


def _child_rendezvous_port() -> int:
    """Port the isolated child world rendezvouses on.

    Every outer rank hands its child the SAME port — the children form one
    world, so unlike the spawned-oracle suites this base must not be offset per
    rank. Deriving it from the torchrun master port keeps it unique per job;
    the outer default group, if any, answers on that master port itself.
    """

    return _LAUNCH_MASTER_PORT + 1


def test_split_group_after_default_world_rebuild() -> None:
    world_size = _LAUNCH_WORLD_SIZE
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    process = context.Process(
        target=_rebuild_worker,
        args=(_LAUNCH_RANK, world_size, _child_rendezvous_port(), result_queue),
    )
    process.start()
    try:
        report = None
        deadline = time.monotonic() + 600
        while report is None:
            try:
                report = result_queue.get(timeout=5)
            except Empty:
                # A SIGSEGV inside ProcessGroupNCCL::split reports nothing, so
                # the child's exit is the only failure signal available.
                if not process.is_alive():
                    pytest.fail(
                        f"rebuild worker died without reporting (exitcode {process.exitcode})"
                    )
                if time.monotonic() > deadline:
                    pytest.fail("rebuild worker did not report within 600s")
        _, ok, traceback_text = report
        assert ok, "rebuild worker failed:\n" + traceback_text
        process.join(timeout=60)
        assert process.exitcode == 0, f"rebuild worker exited with {process.exitcode}"
    finally:
        if process.is_alive():
            process.terminate()
        process.join(timeout=10)
