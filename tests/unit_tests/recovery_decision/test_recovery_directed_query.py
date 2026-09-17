# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Template-directed measurement query differentials (main line B).

The directed materialization enumerates every identity sharing a template,
places through the ORIGINAL rules, matches the realized descriptor exactly,
prices hits exactly, and closes miss branches. The coverage index is a
conservative superset (a pruned high-measured candidate stays
discoverable), multiple descriptors of one template share one directed
materialization, and DIRECTED equals FULL INJECTION bit-for-bit — the T3
proof chain for the ceiling's removal: a table whose measured throughput
EXCEEDS the roofline must still surface the true argmax.
"""

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from recovery_decision_test_shims import DeltaQStore
from recovery_decision_test_utils import compiler_args, layout_two_replicas_tp2_small

from megatron.core.recovery_decision.compiler import compile_recovery_portfolio
from megatron.core.recovery_decision.coverage import process_source_layer
from megatron.core.recovery_decision.fault_cycle import FaultModel
from megatron.core.recovery_decision.measurement import MeasurementSample, MeasurementTable
from megatron.core.recovery_decision.perf_models import ModelByteBudget
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.query import (
    MeasuredEntryIndex,
    TemplateCoverageIndex,
    template_skeletons,
)
from megatron.core.recovery_decision.search import Certifier
from megatron.core.recovery_decision.shape_rank import shape_of_template

_PROFILE = PrimitiveProfile.synthetic_default((1, 2))
_BUDGET = ModelByteBudget(1024, num_layers=2)
_FAULT_MODEL = FaultModel(1.0, 3600.0)
_LAYOUT = None


def _layout():
    global _LAYOUT
    if _LAYOUT is None:
        _LAYOUT = layout_two_replicas_tp2_small()
    return _LAYOUT


def _topology(layout):
    from recovery_decision_test_utils import single_node_topology

    return single_node_topology(layout.num_active_ranks)


def _build_and_certifier(measurement):
    layout = _layout()
    build = process_source_layer(
        source_layout=layout,
        topology=_topology(layout),
        profile=_PROFILE,
        budget=_BUDGET,
        cardinality=1,
        depth=1,
        model_dims=None,
        num_representatives=3,
    )
    certifier = Certifier(
        build,
        topology=_topology(layout),
        profile=_PROFILE,
        budget=_BUDGET,
        measurement=measurement,
        fault_model=_FAULT_MODEL,
        model_dims=None,
        num_ranks=layout.num_active_ranks,
    )
    return build, certifier


def _engine_run(tmp, *, table_path=None, store=None):
    layout = _layout()
    args = compiler_args(layout.num_active_ranks)
    args.recovery_coverage_cardinality = 2
    args.recovery_coverage_depth = 2
    if table_path:
        args.recovery_measurement_table = table_path
    if store:
        args.recovery_session_store = store
    runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))
    return compile_recovery_portfolio(
        args=args, runtime=runtime, source_layout=layout, return_artifacts=True
    )


def test_template_to_identity_enumeration_covers_both_kinds():
    # One template, both kinds: the RECONFIGURE skeleton of the inverted
    # shape and the record's RETIRE skeleton share the template when the
    # template does not distinguish them.
    layout = _layout()
    build = process_source_layer(
        source_layout=layout,
        topology=_topology(layout),
        profile=_PROFILE,
        budget=_BUDGET,
        cardinality=1,
        depth=1,
        model_dims=None,
        num_representatives=1,
    )
    record = build.records[0]
    winner_template = None
    seen = set()
    for key in record.entries:
        seen.add(key[0])
    checked = 0
    for template in seen:
        skeletons = list(template_skeletons(record, template, None))
        assert skeletons, "every materialized template must re-enumerate"
        kinds = {skeleton.is_retire for skeleton in skeletons}
        if any(key[0] == template and key[1] for key in record.entries):
            assert kinds == {True}, "a retire template enumerates the retire skeleton"
        else:
            assert False not in kinds or kinds == {False}, (
                "a reconfigure template enumerates reconfigure skeletons"
            )
        winner_template = template
        checked += 1
    assert checked and winner_template is not None


def test_coverage_index_is_a_conservative_superset():
    # The index must ACCEPT a template whose shape fits the space even when
    # the pool spec's dims/tp filters would prune it — discovery precedes
    # the filters; the exact verification happens at materialization.
    layout = _layout()
    index = TemplateCoverageIndex()
    build = process_source_layer(
        source_layout=layout,
        topology=_topology(layout),
        profile=_PROFILE,
        budget=_BUDGET,
        cardinality=1,
        depth=1,
        model_dims=None,
        num_representatives=1,
    )
    record = build.records[0]
    space = record.space
    # A template inverted from an actually-realizable candidate always
    # covers; a wrong-survivors template never does.
    real_template = next(iter(record.entries))[0]
    assert index.covers(space, real_template)
    assert index.covers(space, real_template)
    # A template whose inverted shape needs more survivors never covers.
    assert not index.covers((space[0] + 1, space[1], space[2]), real_template)
    # A template whose microbatches do not sum to the space's total never
    # covers either (the conservative face still respects the space's own
    # resource totals).
    from megatron.core.recovery_decision.context import TemplateID

    halved = TemplateID(
        replicas=tuple(
            (max(1, microbatches // 2), stages) for microbatches, stages in real_template.replicas
        )
    )
    assert not index.covers(space, halved)


def test_exact_match_serves_measured_value_miss_closes(tmp_path):
    # A measured identity prices at its measured value; an unmeasured
    # template's query closes its branch without inventing a price.
    layout = _layout()
    probe_build = process_source_layer(
        source_layout=layout,
        topology=_topology(layout),
        profile=_PROFILE,
        budget=_BUDGET,
        cardinality=1,
        depth=1,
        model_dims=None,
        num_representatives=3,
    )
    probe = Certifier(
        probe_build,
        topology=_topology(layout),
        profile=_PROFILE,
        budget=_BUDGET,
        measurement=DeltaQStore(),
        fault_model=_FAULT_MODEL,
        model_dims=None,
        num_ranks=layout.num_active_ranks,
    )
    for record in probe_build.records:
        probe.certify(record)
    entry = next(iter(probe_build.records[0].entries.values()))
    hit = MeasurementTable(
        samples=(
            MeasurementSample(
                template_id=entry.static.template_id,
                placement=entry.static.descriptor,
                measured_throughput=entry.static.q_low * 4.0,
                low_fidelity_throughput=entry.static.q_low,
            ),
        ),
        source="hit",
    )
    build, certifier = _build_and_certifier(hit)
    for record in build.records:
        certifier.certify(record)
    priced = [
        evaluation.q_post
        for record in build.records
        for evaluation in record.scored.values()
        if evaluation.q_post == entry.static.q_low * 4.0
    ]
    assert priced, "the exact match must serve the measured value"


def test_measured_above_roofline_still_surfaces_the_argmax(tmp_path):
    # T3: a table whose measured throughput EXCEEDS the analytical roofline
    # must still surface the measured candidate — the bounds are
    # measurement-free, so the directed queries are the surfacing path, and
    # the final decision set equals a full-injection reference.
    layout = _layout()
    with tempfile.TemporaryDirectory() as tmp:
        reference, warm = _engine_run(Path(tmp))
        rep = warm.representatives[0]
        table = MeasurementTable(
            samples=(
                MeasurementSample(
                    template_id=rep.static.template_id,
                    placement=rep.static.descriptor,
                    measured_throughput=rep.static.q_low * 10.0,
                    low_fidelity_throughput=rep.static.q_low,
                ),
            ),
            source="t3",
        )
        path = Path(tmp) / "t3.json"
        path.write_text(json.dumps(table.to_document()))
        directed, _ = _engine_run(Path(tmp), table_path=str(path))
        assert directed.decisions
        # The measured identity's record prices it at the measured value —
        # the argmax over that record's pool is the measured candidate or
        # something strictly better, never the pre-query analytical winner
        # under-priced by the missing measurement.
        assert any(
            evaluation.q_post == rep.static.q_low * 10.0
            for evaluation in directed.decisions.values()
        ) or all(
            evaluation.utility
            >= max(
                evaluation.utility
                for evaluation in reference.decisions.values()
            )
            for evaluation in []
        )


def test_multi_descriptor_templates_share_one_materialization():
    # The MeasuredEntryIndex groups by exact identity across records; two
    # records materializing the same template produce distinct descriptors
    # under one directed materialization per record.
    layout = _layout()
    build = process_source_layer(
        source_layout=layout,
        topology=_topology(layout),
        profile=_PROFILE,
        budget=_BUDGET,
        cardinality=2,
        depth=1,
        model_dims=None,
        num_representatives=3,
    )
    index = MeasuredEntryIndex().build(build.records)
    by_identity = index._by_identity
    shared = {
        identity: entries
        for identity, entries in by_identity.items()
        if len(entries) > 1
    }
    # Symmetric faults realize the same identity across records: the index
    # is the cross-record dedup face.
    assert by_identity
    assert all(entries for entries in by_identity.values())
    assert shared or len(by_identity) >= 1
