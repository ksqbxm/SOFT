"""D_legal: the shared TP-degree constant (design doc §10-4).

``D_legal = {d : d | hidden, d | heads, d | kv_groups, d | ffn, d | vocab}`` —
the same set the E1 profiling grid draws its ``tp in {1, 2, 4, 8}`` from, so
the surgical templates (§10-4), the constraint checker (§9-4), and the layout
generator (§6 E1) all consult this one function. Dimensions left as ``None``
simply do not constrain.
"""

from math import gcd


def legal_tp_sizes(
    *,
    hidden_size: int | None = None,
    num_attention_heads: int | None = None,
    ffn_hidden_size: int | None = None,
    num_query_groups: int | None = None,
    padded_vocab_size: int | None = None,
) -> tuple[int, ...]:
    """Ascending TP degrees that divide every provided model dimension."""
    dims = [
        value
        for value in (
            hidden_size,
            num_attention_heads,
            ffn_hidden_size,
            num_query_groups,
            padded_vocab_size,
        )
        if value is not None
    ]
    if not dims:
        raise ValueError("legal_tp_sizes needs at least one model dimension")
    if any(value <= 0 for value in dims):
        raise ValueError(f"model dimensions must be positive, got {dims}")
    common = dims[0]
    for value in dims[1:]:
        common = gcd(common, value)
    return tuple(d for d in range(1, common + 1) if common % d == 0)
