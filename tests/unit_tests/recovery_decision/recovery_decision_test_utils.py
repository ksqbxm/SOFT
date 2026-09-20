"""Shared fixtures for recovery_decision tests (pure CPU)."""

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout
from megatron.core.nonuniform_parallel_migration import (ParameterSemanticId,
                                                         ParameterSpec)
from megatron.core.recovery_decision.constraints import ModelDims

QWEN3_8B_DIMS = ModelDims(
    hidden_size=4096,
    num_attention_heads=32,
    ffn_hidden_size=12288,
    num_query_groups=8,
    padded_vocab_size=151936,
)

# gcd(120, 40, 240) = 40 -> legal tp among sizes <= 5 is {1, 2, 4}; 3 is illegal.
SMALL_DIMS = ModelDims(
    hidden_size=120, num_attention_heads=40, ffn_hidden_size=240
)


def layout_from_spec(spec):
    """spec: [(replica_id, num_microbatches, [(l0, l1, tp, ranks), ...]), ...]"""
    return NonuniformParallelLayout.from_dict(
        {
            "version": 2,
            "replicas": [
                {
                    "replica_id": replica_id,
                    "num_microbatches": num_microbatches,
                    "stages": [
                        {"layers": [l0, l1], "tp_size": tp, "ranks": list(ranks)}
                        for l0, l1, tp, ranks in stages
                    ],
                }
                for replica_id, num_microbatches, stages in spec
            ],
        }
    )


def param_schema_for_layers(num_layers):
    schema = {
        ParameterSemanticId("embedding", None, "word_embeddings.weight"): ParameterSpec(
            0, 1, (240, 120)
        ),
        ParameterSemanticId("final_norm", None, "norm.weight"): ParameterSpec(
            None, 1, (120,)
        ),
        ParameterSemanticId("output", None, "lm_head.weight"): ParameterSpec(
            0, 1, (120, 240)
        ),
    }
    for layer in range(num_layers):
        schema[
            ParameterSemanticId("decoder", layer, f"layers.{layer}.weight")
        ] = ParameterSpec(0, 1, (240, 120))
    return schema
