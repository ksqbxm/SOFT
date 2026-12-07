"""Cross-node TP group count logged with every recovery decision."""

from megatron.core.nonuniform_parallel_layout import cross_node_tp_group_count
from recovery_decision_test_utils import layout_from_spec


def test_counts_stages_whose_tp_ranks_span_nodes():
    layout = layout_from_spec([
        (0, 1, [(0, 2, 4, [0, 1, 2, 3]), (2, 4, 2, [8, 9])]),
        (1, 1, [(0, 2, 2, [7, 12]), (2, 4, 4, [10, 11, 14, 15])]),
    ])
    # 8 ranks/node: only [7, 12] spans; 4 ranks/node: [7, 12] and [10, 11, 14, 15]
    assert cross_node_tp_group_count(layout, ranks_per_node=8) == 1
    assert cross_node_tp_group_count(layout, ranks_per_node=4) == 2
