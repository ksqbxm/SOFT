# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Golden equivalence fixtures for the recovery-decision compile pipeline.

The golden file pins the compile pipeline's behavior
(``compile_recovery_portfolio`` → decision store → online ``evaluate``)
plus the placement and scoring primitives, so refactors of the compile can
be verified bit-for-bit.

Discipline:
- ``recovery_decision_golden.json`` is generated via ``uv run python -m
  tests.unit_tests.test_recovery_decision_golden --generate`` and committed.
- Every refactor step must reproduce it exactly (floats compared by ``repr``,
  never ``approx``). Regenerating the file to make a step pass is FORBIDDEN;
  regeneration is legitimate only for a called-out SPEC CHANGE (or a faulty
  capture), and must be recorded in the provenance block.
- RE-PIN 2026-09-02 (called-out spec change): the certified-argmax spec —
  per-record strict-SC2 certification replaces the step-for-step portfolio
  certificates, the store serves exactly one entry per identity (the
  certified argmax; the k-subset audit tail is gone), and ``domain`` pins
  the derived key-coverage set instead of portfolio membership. A one-off
  value-neutrality diff proved every served argmax identical to the
  previous pin's ``evaluate[label][0]`` (620 rows) and every abort label
  identical (203), with the ``placement``/``score`` sections byte-equal.
  The ``placement`` and ``score`` sections are untouched by construction —
  a regeneration that moves them smuggles in primitive drift.
- RE-PIN 2026-09-05 (ADDITIVE, five-tuple contract — plan v3 总纲): the
  ``certificate`` section joins per config: one row per served identity
  carrying decision + utility + certificate values (``stop_bound``/
  ``gap_ub``) + the ε/frozen declaration. ``provenance`` is deliberately
  NOT captured (commit and diagnostic counters move across commits and
  machines — a pinned provenance would shatter on every edit); provenance
  stability is the repetition fixture's job
  (test_recovery_decision_certificate.py). No diagnostic counter
  (pops/replay_steps/...) appears in the comparison surface — they are
  scheduling-dependent diagnostics, pinned nowhere. The pre/post diff
  proved ``domain``/``evaluate``/``placement``/``score`` byte-identical
  to the 2026-09-02 pin.
- RELATCH 2026-09-05 (same change-set, pre-commit): the bulk-tail
  ``stop_bound`` latches ``max(frontier top, members-heap top)`` — the
  frontier top alone does not dominate a completed class's next member,
  which the ε/gap faces would read as an understated certificate.
  Verified by diff: 146 of 5368 certificate rows moved, ``stop_bound``
  only, all strictly upward; ``domain``/``evaluate``/``placement``/
  ``score`` and every other certificate field byte-identical.
- RE-PIN 2026-09-16 (called-out spec change): RETIRE realizes at the
  identity placement — ``placement.place`` returns
  ``tuple(skeleton.layout.active_ranks)`` for retire skeletons instead of
  the topology-optimal rebinding. The rebinding could move a rank onto
  another replica's same-class slot, which the ownership invariant counts
  as a state migration the executor's RETIRE path never performs (no
  transfer, no rebuild set) — silently wrong shards. Verified by diff:
  10 ``placement`` rows moved, all ``retire:*`` keys only (identity
  bindings); ``decisions`` keys that flow through a retire landing moved
  with them; ``evaluate``/``domain``/``score``/``certificate`` byte-
  identical (every served decision unchanged).

Grid tiers (see the tier comment next to ``CORE_CONFIG_IDS`` — nothing was
dropped silently):
- core: every axis combination (cardinality × depth × dims × k × ΔQ) on the
  N=4 ``two_small`` and N=6 ``three_replicas`` fixtures, asserted on every
  refactor step. ``two_small`` exists because it is the smallest fixture with
  data-lost deltas — the R1 semantics.
- extended: the N=8 ``two_replicas`` configs, asserted via
  ``RECOVERY_GOLDEN_GRID=extended``. Originally three representative depth-1
  configs (the rest excluded on cost: 226-285s per depth-1 config on the
  pre-compression HEAD, depth-2 unrunnable); after the chain compile the
  depth-2 cost collapsed to seconds, so ALL sixteen depth-2 axis
  combinations were added back at the 2026-08-31 re-pin.

The ``dims=none`` axis drops the model-dimension attributes from ``args``
entirely (``stage_local_model_dims`` then yields all-``None`` values, which
``validate_stage_local_model_dims`` skips — equivalent to no filter); the
byte budget falls back to its own defaults in that axis, which is the
documented behavior of a bare ``args`` namespace and is pinned as-is.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from megatron.core.recovery_decision.compiler import compile_recovery_portfolio
from megatron.core.recovery_decision.engine import AbortRecovery
from megatron.core.recovery_decision.fault_cycle import FaultModel
from recovery_decision_test_shims import DeltaQStore, FullLayoutSample
from megatron.core.recovery_decision.perf_models import ModelByteBudget, placement_descriptor
from megatron.core.recovery_decision.physical_topology import PhysicalTopology
from megatron.core.recovery_decision.placement import (
    place,
    prepare_placement_context,
    realize_candidate,
)
from megatron.core.recovery_decision.portfolio import static_eval, structural_key, utility
from megatron.core.recovery_decision.primitive_profiler import PrimitiveProfile
from megatron.core.recovery_decision.skeleton_library import Skeleton, enumerate_skeletons
from recovery_decision_test_utils import (
    compiler_args,
    layout_three_replicas,
    layout_two_replicas_pp2_tp2,
    layout_two_replicas_tp2_small,
)

GOLDEN_PATH = Path(__file__).parent / "recovery_decision_golden.json"

FIXTURES = {
    "three_replicas": layout_three_replicas,
    "two_replicas": layout_two_replicas_pp2_tp2,
    "two_small": layout_two_replicas_tp2_small,
}
WORLD_SIZES = {"three_replicas": 6, "two_replicas": 8, "two_small": 4}
MODEL_DIM_ATTRS = (
    "hidden_size",
    "num_attention_heads",
    "group_query_attention",
    "ffn_hidden_size",
    "padded_vocab_size",
)
EVAL_CONTEXTS = {
    "three_replicas": [(0,), (1,), (2,), (3,), (4,), (5,), (0, 1), (0, 3), (2, 4), (4, 5)],
    "two_replicas": [
        (0,),
        (1,),
        (2,),
        (3,),
        (4,),
        (5,),
        (6,),
        (7,),
        (0, 1),
        (0, 2),
        (0, 3),
        (2, 4),
        (6, 7),
    ],
    "two_small": [(0,), (1,), (2,), (3,), (0, 1), (0, 2), (1, 2), (2, 3)],
}
# Direct primitive-level safety nets (steps 2 and 3 land before the coverage
# restructure, so they need fixtures independent of the compile grid).
PLACEMENT_CASES = (
    ("three_replicas", (0,)),
    ("three_replicas", (0, 3)),
    ("three_replicas", (2, 4)),
    ("two_replicas", (0,)),
    ("two_replicas", (0, 3)),
    ("two_replicas", (0, 2)),
    ("two_small", (0, 2)),
)
SCORE_PROFILE = PrimitiveProfile.synthetic_default((1, 2))
SCORE_BUDGET = ModelByteBudget(1024, num_layers=2)
SCORE_FAULT_MODEL = FaultModel(1.0, 3600.0)


def _config_ids(fixture: str) -> list[str]:
    ids = []
    for cardinality in (1, 2):
        for depth in (1, 2):
            for dims in ("none", "set"):
                for k in (2, 4):
                    for meas in ("empty", "fake"):
                        ids.append(f"{fixture}|c{cardinality}|d{depth}|dims{dims}|k{k}|meas{meas}")
    return ids


ALL_CONFIG_IDS = [cid for fixture in FIXTURES for cid in _config_ids(fixture)]
# Tier split: core keeps every axis combination on the cheap fixtures
# (three_replicas, two_small); extended carries the N=8 two_replicas configs.
# The original tier split was forced by MEASURED pre-compression HEAD costs
# (two_replicas c1d1 = 226s, c2d1 = 285s, every depth-2 N=8 compile
# unrunnable — the exhaustive frontier). After the argmax-chain re-pin the
# whole N=8 grid runs in seconds per config, so all sixteen depth-2 axis
# combinations were added back; nothing was dropped silently.
CORE_CONFIG_IDS = [
    cid
    for cid in ALL_CONFIG_IDS
    if cid.startswith("three_replicas|") or cid.startswith("two_small|")
]
EXTENDED_CONFIG_IDS = [
    "two_replicas|c1|d1|dimsset|k2|measempty",
    "two_replicas|c1|d1|dimsnone|k4|measempty",
    "two_replicas|c2|d1|dimsset|k4|measfake",
    *[
        f"two_replicas|c{cardinality}|d2|dims{dims}|k{k}|meas{meas}"
        for cardinality in (1, 2)
        for dims in ("none", "set")
        for k in (2, 4)
        for meas in ("empty", "fake")
    ],
]
PINNED_CONFIG_IDS = CORE_CONFIG_IDS + EXTENDED_CONFIG_IDS


def _make_args(
    world_size: int,
    *,
    cardinality: int,
    depth: int,
    k: int,
    dims: str,
    meas: str,
    measurement_path=None,
):
    if dims == "set":
        args = SimpleNamespace(**vars(compiler_args(world_size)))
    else:
        args = SimpleNamespace(
            **{
                key: value
                for key, value in vars(compiler_args(world_size)).items()
                if key not in MODEL_DIM_ATTRS
            }
        )
    args.recovery_coverage_cardinality = cardinality
    args.recovery_coverage_depth = depth
    args.recovery_representative_count = k
    if meas == "fake":
        assert measurement_path is not None
        args.recovery_measurement_table = str(measurement_path)
    return args


FAKE_MEASURED = 10.0
FAKE_ANALYTICAL = 8.0


def _fake_measurement_table(fixture: str):
    """A deterministic measurement table derived purely from the fixture.

    The port's measured axis is a FROZEN table an independent job produces,
    not a live probe, so the golden's "fake" tier must be reproducible from
    the fixture alone: every canonical placement case's realized identity is
    priced at a fixed (measured, analytical) pair. Placement is a
    deterministic pure function, so this table is too.
    """

    from megatron.core.recovery_decision.measurement import (
        MeasurementSample,
        MeasurementTable,
    )

    layout = FIXTURES[fixture]()
    args = compiler_args(WORLD_SIZES[fixture])
    topology = PhysicalTopology.from_args(args)
    samples = []
    seen = set()
    for case_fixture, fault in PLACEMENT_CASES:
        if case_fixture != fixture:
            continue
        surviving = tuple(rank for rank in layout.active_ranks if rank not in fault)
        context = prepare_placement_context(layout, surviving, topology)
        for skeleton in _skeleton_subset(enumerate_skeletons(layout, list(fault))):
            realized_placement = realize_candidate(context, skeleton)
            realized = realized_placement.realized
            descriptor = placement_descriptor(realized.template_id, realized_placement.features)
            key = (realized.template_id, descriptor)
            if key in seen:
                continue
            seen.add(key)
            samples.append(
                MeasurementSample(
                    template_id=realized.template_id,
                    placement=descriptor,
                    measured_throughput=FAKE_MEASURED,
                    low_fidelity_throughput=FAKE_ANALYTICAL,
                )
            )
    return MeasurementTable(samples=tuple(samples), source=f"golden:{fixture}")


def _write_measurement_table(fixture: str, path: Path) -> Path:
    table = _fake_measurement_table(fixture)
    path.write_text(json.dumps(table.to_document(), sort_keys=True), encoding="utf-8")
    return path


def _compile_snapshot(config_id: str, *, tmp_dir: Path | None = None) -> dict:
    fixture, cardinality, depth, dims, k, meas = _parse_config(config_id)
    layout = FIXTURES[fixture]()
    measurement_path = None
    if meas == "fake":
        assert tmp_dir is not None, "the measured tier needs a scratch directory"
        measurement_path = _write_measurement_table(fixture, tmp_dir / f"{fixture}.json")
    args = _make_args(
        WORLD_SIZES[fixture],
        cardinality=cardinality,
        depth=depth,
        k=k,
        dims=dims,
        meas=meas,
        measurement_path=measurement_path,
    )
    runtime = SimpleNamespace(topology=layout.build_topology(untied_embeddings=False))
    engine, artifacts = compile_recovery_portfolio(
        args=args, runtime=runtime, source_layout=layout, return_artifacts=True
    )
    # domain: the derived key-coverage set (sorted for pin stability — the
    # set itself is unordered; membership is what the UNSEEN tier reads).
    domain = sorted(repr(key) for key in engine.covered_keys)
    evaluations = {}
    for fault in EVAL_CONTEXTS[fixture]:
        label = ",".join(str(rank) for rank in fault)
        try:
            item = engine.evaluate(layout, list(fault))
        except AbortRecovery as abort:
            evaluations[label] = f"ABORT:{abort.reason}"
            continue
        evaluations[label] = [
            repr(structural_key(item.skeleton)),
            item.skeleton.name,
            repr(item.utility),
            repr(item.q_post),
            repr(item.recovery_seconds),
        ]
    return {
        "domain": domain,
        "evaluate": evaluations,
        "decisions": _decision_snapshot(engine),
    }


def _decision_snapshot(engine) -> dict:
    """The full served decision per identity (the exact compile's only product).

    The port has no certificate face: a decision IS the served row, so this
    section pins the rebuild identity (structural key + name) and the whole
    scoring face (utility / q_post / recovery_seconds) for every identity the
    chain reached. Diagnostic counters are deliberately absent — they are
    scheduling-dependent and pinned nowhere.
    """

    snapshot = {}
    for source, delta in engine.decisions:
        evaluation = engine.decisions[(source, delta)]
        label = f"{repr(source)}|delta={','.join(map(str, sorted(delta)))}"
        snapshot[label] = {
            "decision": [repr(structural_key(evaluation.skeleton)), evaluation.skeleton.name],
            "utility": repr(evaluation.utility),
            "q_post": repr(evaluation.q_post),
            "recovery_seconds": repr(evaluation.recovery_seconds),
        }
    return snapshot


def _parse_config(config_id: str) -> tuple[str, int, int, str, int, str]:
    fixture, cardinality, depth, dims, k, meas = config_id.split("|")
    return fixture, int(cardinality[1:]), int(depth[1:]), dims[4:], int(k[1:]), meas[4:]


def _skeleton_subset(skeletons: tuple[Skeleton, ...]) -> tuple[Skeleton, ...]:
    # Range guard (pool spec, phase 2): a fault leaving too few survivors for
    # a dp >= 2 pool enumerates ONLY RETIRE — one skeleton. The subset rule
    # for every longer list is unchanged (all five indexes stay in range).
    indexes = sorted(
        {
            index
            for index in (0, 1, len(skeletons) // 2, len(skeletons) - 2, len(skeletons) - 1)
            if 0 <= index < len(skeletons)
        }
    )
    return tuple(skeletons[index] for index in indexes)


def _placement_snapshot() -> dict:
    snapshot = {}
    for fixture, fault in PLACEMENT_CASES:
        layout = FIXTURES[fixture]()
        args = compiler_args(WORLD_SIZES[fixture])
        topology = PhysicalTopology.from_args(args)
        surviving = tuple(rank for rank in layout.active_ranks if rank not in fault)
        context = prepare_placement_context(layout, surviving, topology)
        for skeleton in _skeleton_subset(enumerate_skeletons(layout, list(fault))):
            placement = place(context, skeleton)
            snapshot[f"{fixture}|{','.join(map(str, fault))}|{skeleton.name}"] = list(placement)
    return snapshot


def _score_snapshot() -> dict:
    snapshot = {}
    for fixture, fault in PLACEMENT_CASES:
        layout = FIXTURES[fixture]()
        args = compiler_args(WORLD_SIZES[fixture])
        topology = PhysicalTopology.from_args(args)
        surviving = tuple(rank for rank in layout.active_ranks if rank not in fault)
        context = prepare_placement_context(layout, surviving, topology)
        for skeleton in _skeleton_subset(enumerate_skeletons(layout, list(fault))):
            realized_placement = realize_candidate(context, skeleton)
            realized = realized_placement.realized
            for store_name, store in (
                ("empty", DeltaQStore()),
                (
                    "fake",
                    DeltaQStore(
                        (
                            FullLayoutSample(
                                template_id=realized.template_id,
                                placement=placement_descriptor(
                                    realized.template_id, realized_placement.features
                                ),
                                measured_throughput=10.0,
                                low_fidelity_throughput=8.0,
                            ),
                        )
                    ),
                ),
            ):
                values = utility(
                    static_eval(realized_placement, profile=SCORE_PROFILE, budget=SCORE_BUDGET),
                    measurement=store,
                    fault_model=SCORE_FAULT_MODEL,
                )
                snapshot[f"{fixture}|{','.join(map(str, fault))}|{skeleton.name}|{store_name}"] = [
                    repr(value) for value in values
                ]
    return snapshot


def generate_golden(path: Path = GOLDEN_PATH) -> None:
    """Capture HEAD behavior once. Not part of the assertion path."""

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    data = {
        "provenance": {
            "commit": commit,
            "command": "uv run python -m tests.unit_tests.test_recovery_decision_golden --generate",
            "note": (
                "certified-argmax spec (strict-SC2 per-record certification, "
                "single-argmax decision store, derived key-coverage domain); "
                "re-pinned 2026-09-02 as a called-out spec change — served "
                "argmax values verified identical to the chain-spec pin "
                "(620 argmax rows + 203 abort labels, placement/score byte-equal); "
                "re-pinned 2026-09-05 ADDITIVELY (five-tuple contract, plan v3): "
                "the certificate section joins (decision + utility + stop_bound/"
                "gap_ub + epsilon/frozen per served identity, provenance excluded); "
                "domain/evaluate/placement/score verified byte-identical to the "
                "2026-09-02 pin by pre/post diff; same change-set relatch: the "
                "bulk-tail stop_bound now latches max(frontier top, members top) "
                "(146/5368 rows moved, stop_bound only, all upward); "
                "re-pinned 2026-09-06 as a called-out spec change (real-model-search "
                "phase 2 candidate pool: dp >= 2, stage count <= 8, stage TP <= 8 — "
                "the c1 instantiation of 'a certified target must survive the next "
                "fault'): 66/83 compile configs moved, 336 evaluate flips ALL with "
                "dp = 1 old winners (0 unexplained), placement/score rows byte-equal "
                "where retained (dp = 1 skeleton rows dropped out); "
                "re-pinned 2026-09-07 as a called-out spec change (equivalent "
                "training-interruption scoring): utility prices "
                "R = [R_wall - G_rec/Q_post]+ instead of the raw wall clock — "
                "StaticEval gained progress_samples (G_rec, one iteration when a "
                "replica keeps all its ownership classes so its ranks recover as "
                "healthy contributors running the live-gradient rerun iteration) "
                "and CandidateEvaluation.recovery_seconds is the clamped equivalent "
                "interruption; faces move only where G_rec = 1 (placement-derived, "
                "never model constants), bounds arithmetic unchanged (the additive "
                "floor stays admissible — see the bounds.py module docstring); "
                "re-pinned 2026-09-08 as a called-out spec change (fold-and-clone "
                "retired): the placement-equivalence fold_context can never collide "
                "within one compile (surviving = active − delta, so distinct deltas "
                "have distinct keys), making the clone path structurally unreachable "
                "— the machinery is deleted and every record certifies by its own "
                "walk. This also REPAIRS served rows the old RecoveryContext clone "
                "grouping served as a foreign argmax (same canonical context, "
                "different physical placement): 3524/8336 certificate rows moved — "
                "3324 stop_bound-only (previously-cloned rows now carry their own "
                "walk's stop bound), 128 decision+utility rows with utility "
                "strictly INCREASED (own-walk argmax dominates the adopted shape; "
                "0 rows decreased), 72 decision-only rows where the true argmax "
                "ties the adopted utility and wins by name. placement/score/"
                "domain/evaluate verified byte-identical by pre/post diff; "
                "do not regenerate to pass; "
                "RE-PIN 2026-09-16 (DCU port, called-out spec change): the "
                "budget/epsilon/certificate machinery is deleted (exact compile "
                "only — no wall-clock budget, no epsilon stop, no gap "
                "certificate), the in-process sparse Delta-Q calibration is "
                "replaced by a FROZEN measurement table loaded from "
                "--recovery-measurement-table, and throughput is uniformly "
                "EFFECTIVE TRAINING SAMPLES per second (q_low_fidelity's "
                "microbatch-slot rate times the microbatch size; retirement "
                "changes how many samples an iteration carries). The "
                "certificate section is replaced by 'decisions' (the full "
                "served row — the exact compile's whole product); the dq axis "
                "becomes meas (a fixture-derived deterministic table). "
                "placement and score were diffed against the last upstream pin "
                "and are BYTE-IDENTICAL (0 diffs) — the placement and scoring "
                "primitives did not drift, and with micro_batch_size = 1 the "
                "unit bridge is the identity; "
                "RE-PIN 2026-09-16b (DCU port, called-out spec change): a "
                "measurement hit serves the MEASURED throughput itself instead "
                "of recomposing it as current-analytical + stored residual — "
                "the analytical model is re-profiled by every run, so the "
                "recomposition let the served 'measurement' drift and exceed "
                "the bound-side measured ceiling. Diff vs the previous pin: "
                "37/83 compile rows moved, ALL on the measfake axis (0 rows "
                "anywhere else); placement and tier_split byte-identical; score "
                "rows moved only on the fake axis, each serving the flat "
                "measured value; the 16 depth-2 argmax flips are the flat "
                "measurement's name tie-break among equally-measured "
                "candidates (the compiled domains stay closed — abort labels "
                "and decision keys outside the fake axis are byte-identical)"
            ),
        },
        "tier_split": {"core": len(CORE_CONFIG_IDS), "extended": len(EXTENDED_CONFIG_IDS)},
        "compile": {},
        "placement": _placement_snapshot(),
        "score": _score_snapshot(),
    }
    for config_id in PINNED_CONFIG_IDS:
        data["compile"][config_id] = _compile_snapshot(config_id, tmp_dir=_scratch_dir())
        print(f"captured {config_id}", file=sys.stderr, flush=True)
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")


_SCRATCH: tempfile.TemporaryDirectory | None = None


def _scratch_dir() -> Path:
    """One process-lifetime scratch directory for the measured tier's table."""

    global _SCRATCH
    if _SCRATCH is None:
        _SCRATCH = tempfile.TemporaryDirectory(prefix="recovery-golden-")
    return Path(_SCRATCH.name)


def _assert_config(config_id: str, golden: dict) -> None:
    actual = _compile_snapshot(config_id, tmp_dir=_scratch_dir())
    expected = golden["compile"][config_id]
    assert actual["domain"] == expected["domain"], f"{config_id}: domain differs"
    for label, value in expected["evaluate"].items():
        assert actual["evaluate"][label] == value, f"{config_id}: evaluate[{label}] differs"
    assert actual["decisions"] == expected["decisions"], f"{config_id}: decisions differ"


def _load_golden() -> dict:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def test_golden_requires_neutral_topology_environment():
    # PhysicalTopology.from_args falls back to the environment when this
    # variable is set; the goldens are captured against the single-node
    # fallback and must not silently drift.
    assert os.environ.get("MEGATRON_RECOVERY_PHYSICAL_TOPOLOGY") is None


def test_golden_placement_is_bit_for_bit_stable():
    golden = _load_golden()
    actual = _placement_snapshot()
    assert actual == golden["placement"]


def test_golden_score_is_bit_for_bit_stable():
    golden = _load_golden()
    actual = _score_snapshot()
    assert actual == golden["score"]


def test_golden_compile_core():
    golden = _load_golden()
    for config_id in CORE_CONFIG_IDS:
        _assert_config(config_id, golden)


def test_golden_compile_extended():
    if os.environ.get("RECOVERY_GOLDEN_GRID") != "extended":
        pytest.skip("extended tier: run with RECOVERY_GOLDEN_GRID=extended (steps 4 and 7)")
    golden = _load_golden()
    for config_id in EXTENDED_CONFIG_IDS:
        _assert_config(config_id, golden)


if __name__ == "__main__":
    if "--generate" in sys.argv:
        generate_golden()
    else:
        print(__doc__)
