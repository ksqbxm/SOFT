"""Parameter-count and memory-shape model for layout generation (§6 E1).

Planning-grade arithmetic only: exact parameter counts per stage role (first
stage carries the embedding, last stage the untied output head + final norm)
and a conservative bytes-per-parameter factor for the bf16-param / fp32
grad+master+Adam-state training configuration. The E1 runs refine this into
the measured ``mem(l, tp)`` table; until then these formulas decide grid
embeddability.
"""

from dataclasses import dataclass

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


def qwen3_8b_shape(*, hidden_size=4096, num_attention_heads=32, num_query_groups=8,
                   ffn_hidden_size=12288, vocab_size=151936) -> ModelShape:
    """Untied Qwen3-8B parameter counts (36 layers; design doc §0-3 anchor)."""
    head_dim = hidden_size // num_attention_heads
    kv = num_query_groups * head_dim
    attention = (
        hidden_size * hidden_size  # Wq
        + 2 * hidden_size * kv     # Wk, Wv
        + hidden_size * hidden_size  # Wo
    )
    mlp = 3 * hidden_size * ffn_hidden_size  # gate, up, down (swiglu)
    per_layer = attention + mlp + 2 * hidden_size  # input + post-attn norms
    return ModelShape(
        decoder_params_per_layer=float(per_layer),
        embedding_params=float(vocab_size * hidden_size),
        output_params=float(vocab_size * hidden_size),
        final_norm_params=float(hidden_size),
    )


QWEN3_8B_SHAPE = qwen3_8b_shape()


def stage_param_count(
    num_layers: int, *, first: bool, last: bool, model: ModelShape
) -> float:
    """Parameters held by one stage of ``num_layers`` layers with the role bits."""
    count = num_layers * model.decoder_params_per_layer
    if first:
        count += model.embedding_params
    if last:
        count += model.output_params + model.final_norm_params
    return count


def stage_memory_bytes(
    num_layers: int,
    tp: int,
    *,
    first: bool,
    last: bool,
    model: ModelShape,
) -> float:
    """Planning estimate of per-rank memory for one stage at TP width ``tp``."""
    return (
        stage_param_count(num_layers, first=first, last=last, model=model)
        / tp
        * model.bytes_factor
    )


def replica_stage_memory_estimator(model: ModelShape, num_layers: int):
    """``stage_memory_bytes`` for the constraint checker: ``ReplicaStage`` -> per-rank bytes.

    The stage's roles follow from its position: local stage 0 holds the
    embedding, and the stage ending at ``num_layers`` holds the output head.
    """

    def estimate(stage) -> float:
        return stage_memory_bytes(
            stage.num_layers,
            stage.tp_size,
            first=stage.local_stage_id == 0,
            last=stage.layer_end == num_layers,
            model=model,
        )

    return estimate
