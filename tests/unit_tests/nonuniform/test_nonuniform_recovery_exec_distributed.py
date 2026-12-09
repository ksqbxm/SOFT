"""8-rank recovery leg on the RESTORED executor transfer path.

Gated like the other distributed files (torchrun --nproc-per-node 8). Rank 0
parks alive after a full-world barrier; the seven survivors rebuild the
default world over a PrefixStore rendezvous, then drive the restored
``nonuniform_parallel_recovery_transfer`` machinery end to end —
``build_recovery_transfer_handle`` + phased ``launch_async_segments`` in the
production order (DONOR batch on every survivor first, then the rebuilding
SELF/INTRA_REPLICA batch, each followed by ``handle.wait()``) — for ALL FOUR
migrated state kinds (model, master, exp_avg, exp_avg_sq), verifying byte-exact arrival
against per-kind full-tensor oracles sliced under the NEW layout's ownership.

Two scaffold invariants the corruption hunt established (the wire path is
byte-exact on torch 2.10 + RCCL 2.22 once these hold):

- the oracle seed must be process-stable: torchrun does NOT pin
  PYTHONHASHSEED, so a ``hash()``-seeded oracle differs in every worker and
  poisons every cross-rank byte comparison;
- ``state_keys`` must be the GLOBAL schedule (one MODEL key per schema
  semantic plus every migrated optimizer kind), exactly what
  ``prepare_recovery_transfer`` derives via ``_derive_recovery_state_keys``.
  A rank-local key set drops the receive schedule of ranks whose stage
  ownership moved between layouts; the handle now rejects it loudly.
"""

import os
import zlib

import pytest
import torch
import torch.distributed as dist
from megatron.core.nonuniform_parallel import \
    reinitialize_nonuniform_distributed_world
from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout
from megatron.core.nonuniform_parallel_migration import (DONOR, INTRA_REPLICA,
                                                         SELF,
                                                         ParameterSemanticId,
                                                         ParameterSpec,
                                                         build_migration_plan,
                                                         build_ownership_index)
from megatron.core.nonuniform_parallel_recovery_transfer import (
    RecoveryContext, RecoveryStateKey, RecoveryStateKind,
    build_recovery_transfer_handle, connect_recovery_peers,
    launch_async_segments)

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs DCUs"),
    pytest.mark.skipif(
        int(os.environ.get("WORLD_SIZE", "1")) != 8,
        reason="must be launched with torchrun --nproc-per-node 8",
    ),
]

OLD = NonuniformParallelLayout.from_dict(
    {
        "version": 2,
        "replicas": [
            {
                "replica_id": 0,
                "num_microbatches": 2,
                "stages": [
                    {"layers": [0, 2], "tp_size": 2, "ranks": [0, 1]},
                    {"layers": [2, 4], "tp_size": 2, "ranks": [2, 3]},
                ],
            },
            {
                "replica_id": 1,
                "num_microbatches": 2,
                "stages": [
                    {"layers": [0, 4], "tp_size": 4, "ranks": [4, 5, 6, 7]},
                ],
            },
        ],
    }
)
NEW = NonuniformParallelLayout.from_dict(
    {
        "version": 2,
        "replicas": [
            {
                "replica_id": 0,
                "num_microbatches": 2,
                "stages": [
                    {"layers": [0, 2], "tp_size": 2, "ranks": [1, 2]},
                    {"layers": [2, 4], "tp_size": 2, "ranks": [3, 5]},
                ],
            },
            {
                "replica_id": 1,
                "num_microbatches": 2,
                "stages": [
                    {"layers": [0, 2], "tp_size": 2, "ranks": [4, 6]},
                    {"layers": [2, 4], "tp_size": 1, "ranks": [7]},
                ],
            },
        ],
    }
)

KIND_FACTOR = {
    RecoveryStateKind.MODEL: lambda t: t,
    RecoveryStateKind.MASTER: lambda t: t * 2.0,
    RecoveryStateKind.EXP_AVG: lambda t: t + 1.0,
    RecoveryStateKind.EXP_AVG_SQ: lambda t: t * 0.5,
}


def _schema():
    schema = {
        ParameterSemanticId("embedding", None, "emb.weight"): ParameterSpec(
            0, 1, (64, 12)
        ),
        ParameterSemanticId("final_norm", None, "norm.weight"): ParameterSpec(
            None, 1, (12,)
        ),
        ParameterSemanticId("output", None, "lm_head.weight"): ParameterSpec(
            0, 1, (12, 64)
        ),
    }
    for layer in range(4):
        schema[
            ParameterSemanticId("decoder", layer, f"l{layer}.weight")
        ] = ParameterSpec(0, 1, (24, 12))
    return schema


def _base_oracle(semantic_id, spec):
    # Process-stable seed: PYTHONHASHSEED is not pinned by torchrun, so
    # hash() would seed a different oracle in every worker.
    seed = zlib.crc32(
        f"{semantic_id.component}|{semantic_id.layer_id}|"
        f"{semantic_id.parameter_path}".encode()
    )
    gen = torch.Generator().manual_seed(seed % 2**31)
    return torch.randn(spec.logical_shape, generator=gen, dtype=torch.float32)


def _local_slice(full, spec, entry):
    """N-D local shard view, matching local_shard_shape's convention."""
    if spec.partition_dim is None:
        return full.clone()
    lo, hi = entry.reduced_range()
    dim, stride = spec.partition_dim, spec.partition_stride
    return full.narrow(dim, lo * stride, (hi - lo) * stride).contiguous().clone()


def test_restored_transfer_after_world_rebuild_all_state_kinds():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(
            backend="nccl", device_id=torch.device(f"cuda:{local_rank}")
        )
    rank = dist.get_rank()
    schema = _schema()
    old_index = build_ownership_index(OLD, schema)
    new_index = build_ownership_index(NEW, schema)

    local_source = {}
    expected = {}
    for (semantic_id, owner_rank), entry in old_index.items():
        if owner_rank != rank:
            continue
        spec = schema[semantic_id]
        base = _base_oracle(semantic_id, spec)
        for kind, transform in KIND_FACTOR.items():
            key = RecoveryStateKey(semantic_id, kind, torch.float32)
            local_source[key] = _local_slice(
                transform(base), spec, entry
            ).cuda()
    for (semantic_id, owner_rank), entry in new_index.items():
        if owner_rank != rank:
            continue
        spec = schema[semantic_id]
        base = _base_oracle(semantic_id, spec)
        for kind, transform in KIND_FACTOR.items():
            key = RecoveryStateKey(semantic_id, kind, torch.float32)
            expected[key] = _local_slice(transform(base), spec, entry)

    dist.barrier()
    if rank == 0:
        # The fault: rank 0 goes silent after the barrier — never touches a
        # collective again. It cannot exit the process either: torchrun's
        # agent tears the whole group down the moment any worker exits, which
        # would SIGTERM the survivors mid-transfer. Park alive instead (the
        # repo's proven silent-rank pattern, cf. probe_torchrun_exit).
        import time as _time

        _time.sleep(60)
        return

    survivors = tuple(sorted(set(OLD.active_ranks) - {0}))
    # The rendezvous id must be IDENTICAL on every survivor: it keys the
    # PrefixStore namespace the replacement world meets under (a per-rank
    # uuid would strand each rank in its own namespace). Static is safe
    # because each pytest invocation runs under a fresh torchrun TCPStore.
    mapping = reinitialize_nonuniform_distributed_world(
        survivors,
        rendezvous_id="recovery-exec-test/1",
        logical_rank=rank,
        local_rank=local_rank,
    )
    assert mapping.logical_ranks == survivors
    plan = build_migration_plan(OLD, NEW, schema, frozenset({0}))
    context = RecoveryContext(
        old_layout=OLD,
        new_layout=NEW,
        plan=plan,
        failed_ranks=frozenset({0}),
        epoch=1,
        step=7,
        recovery_group=dist.group.WORLD,
    )
    # Global state schedule: one key per schema semantic per migrated kind,
    # identical on every rank — what prepare_recovery_transfer derives from
    # the gathered schema + observed kinds (_derive_recovery_state_keys).
    state_keys = tuple(
        sorted(
            RecoveryStateKey(semantic_id, kind, torch.float32)
            for semantic_id in schema
            for kind in KIND_FACTOR
        )
    )
    handle = build_recovery_transfer_handle(
        context,
        schema,
        state_keys,
        local_source,
        {},
        rank=rank,
        device=torch.device(f"cuda:{local_rank}"),
        allocate_local_targets=True,
    )
    # Production call sequence (cf. training_nu.py): prepare_recovery_transfer
    # opens every connection, the DONOR batch goes on every survivor first,
    # then rebuilding ranks add SELF/INTRA_REPLICA, each phase host-waited —
    # every rank here rebuilds, so both batches run everywhere.
    connect_recovery_peers(handle)
    launch_async_segments(handle, {DONOR})
    handle.wait()
    launch_async_segments(handle, {SELF, INTRA_REPLICA})
    handle.wait()

    assert set(handle.local_targets) == set(expected)
    for key, want in expected.items():
        got = handle.local_targets[key].cpu()
        assert got.shape == want.shape, key
        if not torch.equal(got, want):
            bad = (got != want).flatten().nonzero().flatten()
            print(
                f"[mismatch rank={rank}] {key} first_bad_flat={bad[0].item()} "
                f"of {got.numel()} bad={bad.numel()} "
                f"got={got.flatten()[bad[0]].item():.4f} "
                f"want={want.flatten()[bad[0]].item():.4f}",
                flush=True,
            )
        assert torch.equal(got, want), (key, "byte-exact oracle mismatch")
    assert handle.report.bytes_moved > 0
    dist.barrier()
    dist.destroy_process_group()
