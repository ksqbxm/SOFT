"""Parameter-count and memory-shape model for layout generation (§6 E1).

Planning-grade arithmetic only: exact parameter counts per stage role (first
stage carries the embedding, last stage the untied output head + final norm)
and a conservative bytes-per-parameter factor for the bf16-param / fp32
grad+master+Adam-state training configuration. The E1 runs refine this into
the measured ``mem(l, tp)`` table; until then these formulas decide grid
embeddability.
"""

from dataclasses import dataclass

from ..nonuniform_parallel_layout import rank_ownership_index

# bf16 params (2) + fp32 main-grad (4) + fp32 master (4) + Adam m (4) + v (4)
DEFAULT_BYTES_FACTOR = 18.0


@dataclass(frozen=True)
class ModelShape:
    """Stage-role-aware parameter accounting for one dense GPT model."""

    decoder_params_per_layer: float
    embedding_params: float
    output_params: float
    final_norm_params: float
    bytes_factor: float = DEFAULT_BYTES_FACTOR
    hidden_size: int = 0
    padded_vocab_size: int = 0
    num_attention_heads: int = 0
    recompute_full: bool = False
    sequence_parallel: bool = False
    flash_attention: bool = False
    learned_positions: int = 0


def qwen3_8b_shape(*, hidden_size=4096, num_attention_heads=32, num_query_groups=8,
                   ffn_hidden_size=12288, vocab_size=152064, kv_channels=None,
                   recompute_full=False, sequence_parallel=False, flash_attention=False, learned_positions=0) -> ModelShape:
    """Untied Qwen3-8B parameter counts (36 layers; design doc §0-3 anchor)."""
    head_dim = kv_channels or hidden_size // num_attention_heads
    kv = num_query_groups * head_dim
    attention = (
        hidden_size * num_attention_heads * head_dim  # Wq
        + 2 * hidden_size * kv     # Wk, Wv
        + hidden_size * num_attention_heads * head_dim  # Wo
    )
    # The v5 GPT workload uses GELU and affine LayerNorm instead of SwiGLU and RMSNorm.
    mlp = (2 if learned_positions else 3) * hidden_size * ffn_hidden_size
    per_layer = attention + mlp + (4 if learned_positions else 2) * hidden_size
    return ModelShape(
        decoder_params_per_layer=float(per_layer),
        embedding_params=float(vocab_size * hidden_size),
        output_params=float(vocab_size * hidden_size),
        final_norm_params=float((2 if learned_positions else 1) * hidden_size),
        learned_positions=learned_positions,
        hidden_size=hidden_size,
        padded_vocab_size=vocab_size,
        num_attention_heads=num_attention_heads,
        recompute_full=recompute_full,
        sequence_parallel=sequence_parallel,
        flash_attention=flash_attention,
    )


QWEN3_8B_SHAPE = qwen3_8b_shape()


def stage_param_count(
    num_layers: int, *, first: bool, last: bool, model: ModelShape, tp: int = 1
) -> float:
    """Parameters held by one stage of ``num_layers`` layers with the role bits."""
    count = num_layers * model.decoder_params_per_layer
    if first:
        count += model.embedding_params
    if last:
        count += model.output_params + model.final_norm_params
    if model.learned_positions:
        # Replicated tensors are paid once per TP rank in the aggregate stage count.
        count += first * model.learned_positions * model.hidden_size * tp
        count += (tp - 1) * (4 * num_layers * model.hidden_size + last * model.final_norm_params)
    return count


def stage_memory_bytes(
    num_layers: int,
    tp: int,
    *,
    first: bool,
    last: bool,
    model: ModelShape,
    seq_length: int = 2048,
    micro_batch_size: int = 1,
    inflight_microbatches: int = 1,
    resident_bytes: float = 0.0,
) -> float:
    """Planning estimate per rank, in bytes, for dense GPT training.

    The transformer activation prior separates replicated and TP-sharded
    tensors and the materialized attention matrix. With per-layer full
    recompute, count checkpoint inputs plus one layer of transient workspace.
    The last stage additionally holds fp32 vocabulary-parallel logits.
    """
    params = stage_param_count(num_layers, first=first, last=last, model=model, tp=tp)
    tokens = seq_length * micro_batch_size
    replicated = 1 if not model.sequence_parallel else tp
    layer_activations = tokens * model.hidden_size * (10 / replicated + 24 / tp)
    if not model.flash_attention:
        layer_activations += 5 * tokens * seq_length * model.num_attention_heads / tp
    if model.recompute_full:
        checkpoints = 2 * tokens * model.hidden_size * num_layers * inflight_microbatches / replicated
        activations = checkpoints + layer_activations
    else:
        activations = layer_activations * num_layers * inflight_microbatches
    logits = 4 * tokens * model.padded_vocab_size / tp if last else 0
    return params * model.bytes_factor / tp + activations + logits + resident_bytes


class ReplicaStageMemoryEstimator:
    """Estimate peak for the busiest rank of a stage, including old-layout residency."""

    def __init__(
        self, model, num_layers, *, seq_length=2048, micro_batch_size=1,
        source=None, resident_fraction=0.0,
    ):
        self.model = model
        self.num_layers = num_layers
        self.seq_length = seq_length
        self.micro_batch_size = micro_batch_size
        self.old_bytes = {}
        self.old_ownership = {}
        # B7 covers this exact recovery workload, not the single-replica E1 grid.
        self.b7 = (source is not None and model == QWEN3_8B_SHAPE and num_layers == 36
                   and seq_length == 2048 and micro_batch_size == 1)
        self.hbm_budget_fraction = 0.85 if self.b7 else 1.0
        if not 0 <= resident_fraction <= 1:
            raise ValueError("resident_fraction must be in [0, 1]")
        if source is not None and resident_fraction:
            self.old_ownership = rank_ownership_index(source)
            for replica in source.replicas:
                for stage in replica.stages:
                    params = stage_param_count(
                        stage.num_layers, first=stage.local_stage_id == 0,
                        last=stage.layer_end == num_layers, model=model, tp=stage.tp_size,
                    )
                    old = params * model.bytes_factor * resident_fraction / stage.tp_size
                    self.old_bytes.update(dict.fromkeys(stage.tp_ranks, old))

    def __call__(self, stage):
        return self.for_replica_stage(stage, None)

    def for_replica_stage(self, stage, replica):
        inflight = 1 if replica is None else min(
            replica.num_microbatches, len(replica.stages) - stage.local_stage_id
        )
        resident = 0.0
        if self.old_bytes and replica is not None:
            rebuilt = any(
                self.old_ownership.get(rank) != (s.layer_start, s.layer_end, s.tp_size, i)
                for s in replica.stages for i, rank in enumerate(s.tp_ranks)
            )
            if rebuilt:
                resident = max(self.old_bytes.get(rank, 0.0) for rank in stage.tp_ranks)
        return self._peak(stage.num_layers, stage.tp_size, stage.local_stage_id == 0,
                          stage.layer_end == self.num_layers, inflight, resident)

    def _peak(self, layers, tp, first, last, inflight, resident):
        # B7 least-squares residuals after subtracting old-only storage;
        # see test_b7_memory.py. Live migration buffers are a separate phase.
        extra = 0
        if self.b7:
            workspace_mib = 2926 if first or last else 1701
            extra = (workspace_mib + 292 * layers * inflight / tp) * 2**20
        return extra + stage_memory_bytes(
            layers, tp, first=first, last=last, model=self.model,
            seq_length=self.seq_length, micro_batch_size=self.micro_batch_size,
            inflight_microbatches=inflight, resident_bytes=resident,
        )

    def layer_caps(self, groups, budget):
        """Affine layer limits for rebuilt replicas at full 1F1B occupancy.

        Only guides the additional cost-based cuts. The checker validates all
        actual assignments using min(PP - stage, assigned microbatches).
        """
        if not self.b7 or budget is None:
            return None
        limits = []
        for i, ranks in enumerate(groups):
            resident = max(self.old_bytes.get(rank, 0.0) for rank in ranks)
            args = len(ranks), i == 0, i == len(groups) - 1, len(groups) - i, resident
            fixed = self._peak(0, *args)
            slope = self._peak(1, *args) - fixed
            limits.append(int((budget - fixed) // slope))
        return tuple(limits)


# Preserve the factory name used by existing planner and diagnostic callers.
replica_stage_memory_estimator = ReplicaStageMemoryEstimator
