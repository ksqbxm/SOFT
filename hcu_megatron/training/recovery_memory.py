"""Rank-local diagnostic inventory for the BF16 model and its Adam state."""
import json
import os

import torch
from torch.multiprocessing.reductions import StorageWeakRef


def local_state(model, optimizer):
    """Inventory unique storages without retaining any tensor or device allocation."""
    tensors = {key: [] for key in ("parameters", "fp32_master", "exp_avg", "exp_avg_sq", "gradients")}
    for chunk in model:
        for param in chunk.parameters():
            tensors["parameters"].append(param)
            tensors["gradients"].extend([getattr(param, "main_grad", None), param.grad])
    for child in getattr(optimizer, "chained_optimizers", [optimizer]):
        for group in getattr(child, "fp32_from_float16_groups", ()):
            tensors["fp32_master"].extend(group)
        for state in child.optimizer.state.values():
            for kind in ("exp_avg", "exp_avg_sq"):
                tensors[kind].append(state.get(kind))
    storages = {}
    logical = dict.fromkeys(tensors, 0)
    for kind, values in tensors.items():
        seen = set()
        for tensor in values:
            if tensor is None or not tensor.numel():
                continue
            storage = tensor.untyped_storage()
            ref = StorageWeakRef(storage)
            key = (ref.cdata, tensor.storage_offset(), tensor.numel(), tensor.element_size())
            if key not in seen:
                logical[kind] += tensor.numel() * tensor.element_size()
                seen.add(key)
            storages.setdefault(ref.cdata, (ref, kind, storage.nbytes()))
    return logical, storages


def live_old_only_bytes(logical, current, old):
    retained = dict.fromkeys(logical, 0)
    for key, (ref, kind, size) in (old or {}).items():
        if key not in current and not ref.expired():
            retained[kind] += size
    return retained


def report_release(iteration, rank, model, optimizer, old, allocator):
    """Verify replaced ranks once, after commit, without a device or rank barrier."""
    logical, current = local_state(model, optimizer)
    retained = live_old_only_bytes(logical, current, old)
    print(json.dumps(dict(event="recovery_state_release", iteration=iteration, rank=rank,
                          live_old_only_storage_bytes=retained, **allocator)), flush=True)


def snapshot(phase, iteration, rank, runtime, model, optimizer, old=None, role=None):
    logical, current = local_state(model, optimizer)
    retained = live_old_only_bytes(logical, current, old)
    stage = runtime.metadata.stage_rank
    layout = runtime.topology.layout
    slot = layout.get_replica(stage.replica_id).stages[stage.stage_id]
    free_bytes, capacity_bytes = torch.cuda.mem_get_info()
    print(json.dumps(dict(event="recovery_memory_rank", phase=phase, iteration=iteration,
                          rank=rank, epoch=runtime.membership_epoch.epoch_id, role=role,
                          replica=stage.replica_id, stage=stage.stage_id, tp=stage.local_tp_size,
                          layers=[slot.layer_start, slot.layer_end], ranks=list(slot.tp_ranks),
                          logical_bytes=logical, live_old_only_storage_bytes=retained if old is not None else None,
                          device_free_bytes=free_bytes, device_capacity_bytes=capacity_bytes,
                          allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                          peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                          prealloc_gib=int(os.getenv("NU_PREALLOC_VRAM_GB", "0") or 0))), flush=True)
    return current
