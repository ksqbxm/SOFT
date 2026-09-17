# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The precompile store: a compiled decision table served at the next startup.

One JSON file maps an exact profile VERSION KEY to per-source decision rows,
so a startup whose inputs are unchanged replays the compiled table instead of
re-running the deterministic CPU segment. A version key is the canonical,
hash-free tuple of every input that moves the compile product: the primitive
probe tables and constants, the GEMM floor, layer_flops, the fault model, the
model byte budget and microbatch size, the model-dimension filter, the
coverage shape (cardinality, depth, representative count), the measurement
table's FULL CONTENT (every sample, throughput, outcome and its provenance —
not just its schema), and the ``PhysicalTopology`` structure itself
(node/rack membership — two topologies can share probe tables and still place
differently). Exactness is the contract: a hit requires bit-equal inputs, so
a served row is bit-identical to the direct compile's. Measurement drift
therefore misses and recompiles — correctly conservative; synthetic profiles
are deterministic and hit.

Each row carries the FULL decision, not a certificate: the served skeleton's
REALIZED layout (the argmax bound to the surviving ranks' original labels —
the rank binding cannot be re-derived from the shape) with its canonical
name, and the scoring face (utility, q_post, recovery_seconds).
``covered_keys`` are recomputed per entry through ``canonicalize``, so the
store carries only what cannot be recomputed. There is no gap declaration,
no ε and no frozen flag — the exact compile has no relaxation to declare —
which is also why the format version is bumped whenever the row or key
format moves: a store written by an older format is REJECTED by name
(``format`` mismatch) and rewritten, never reinterpreted field by field.
"""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path

from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout
from megatron.core.recovery_decision.engine import OnlineRecoveryEngine
from megatron.core.recovery_decision.measurement import MeasurementTable
from megatron.core.recovery_decision.perf_models import RecoveryProfile
from megatron.core.recovery_decision.physical_topology import LinkClass, PhysicalTopology
from megatron.core.recovery_decision.portfolio import CandidateEvaluation
from megatron.core.recovery_decision.skeleton_library import Skeleton

_LOGGER = logging.getLogger(__name__)

# 4 was the budget/ε certificate format; 5 was the decision-only format
# whose rows rebuilt skeletons from shape profiles (losing the realized
# rank binding); 6 stores the realized layout in every row and keys the
# measurement table by its full content; 7 exists because the ALGORITHM
# moved under an unchanged key face — the certify floor became
# ``recovery_floor_lb`` (max-composition with the measured fixed-recovery
# constant) — and the store keys by INPUT, so it cannot see an algorithm
# change: a pre-7 store would serve decisions compiled under the old
# floor to a build that certifies differently. The bump is deliberate and
# load-bearing: older formats describe rows/keys this code no longer
# defines, and older DECISIONS this code would not re-derive.
FORMAT_VERSION = 7


def version_key(
    *,
    profile: RecoveryProfile,
    fault_model,
    byte_budget,
    layer_flops: float | None,
    model_dims,
    cardinality: int,
    depth: int,
    representatives: int,
    measurement: MeasurementTable,
    topology: PhysicalTopology,
    source_layout: NonuniformParallelLayout,
) -> dict:
    """The exact, json-canonical identity of everything the compile reads."""

    def sorted_items(mapping):
        return [[key, mapping[key]] for key in sorted(mapping, key=repr)]

    return {
        "format": FORMAT_VERSION,
        "compute": sorted_items(profile.compute_seconds_by_tp),
        "collective": sorted_items(profile.collective_seconds_by_tp),
        "p2p": sorted(
            [link.name, profile.p2p_seconds_by_link[link]] for link in LinkClass
        ),
        "bandwidth": sorted(
            [link.name, float(profile.bw_for_link(link))] for link in LinkClass
        ),
        "gemm_floor": sorted_items(profile.gemm_floor_seconds_by_tp),
        "stage_cells": sorted(
            [[tp, link.name, value]
             for (tp, link), value in profile.stage_cell_seconds.items()],
            key=repr,
        ),
        "constants": [
            float(profile.communicator_seconds),
            float(profile.restart_seconds),
            float(profile.warmup_seconds),
            float(profile.recovery_time_lb),
        ],
        "layer_flops": layer_flops,
        "fault_model": [fault_model.k, fault_model.eta],
        "byte_budget": [
            byte_budget.model_bytes,
            byte_budget.optimizer_bytes,
            byte_budget.gradient_bytes,
            byte_budget.num_layers,
            byte_budget.micro_batch_size,
        ],
        "model_dims": (
            None
            if model_dims is None
            else sorted([name, value] for name, value in model_dims.items() if value is not None)
        ),
        "coverage": [cardinality, depth, representatives],
        "measurement": measurement.to_document(),
        "source_layout": source_layout.to_dict(),
        "topology": [
            topology.num_nodes,
            topology.gpus_per_node,
            sorted(topology.rank_to_node.items()),
            sorted(topology.rank_to_local_gpu.items()),
            sorted(topology.node_to_rack.items()),
        ],
    }


def _row_of(evaluation: CandidateEvaluation) -> dict:
    """The decision row of one served choice (its rebuild recipe included).

    The row stores the served skeleton's REALIZED layout — the argmax shape
    bound to the surviving ranks' original labels. The rank binding is
    decision content: a rebuild through the placeholder skeleton (ranks
    ``0..N-1``) would re-include faulted ranks and place a target that does
    not exist. The canonical name rides along so the served candidate keeps
    the exact tie-break identity it was certified under.
    """

    skeleton = evaluation.skeleton
    row = {
        "utility": evaluation.utility,
        "q_post": evaluation.q_post,
        "recovery_seconds": evaluation.recovery_seconds,
        "layout": skeleton.layout.to_dict(),
        "name": skeleton.name,
    }
    if skeleton.is_retire:
        row["kind"] = "retire"
        row["retired_replica_ids"] = list(skeleton.retired_replica_ids)
    else:
        row["kind"] = "reconfigure"
    return row


def _skeleton_of(row: dict) -> Skeleton:
    layout = NonuniformParallelLayout.from_dict(row["layout"], source="precompile store")
    if row["kind"] == "retire":
        return Skeleton(
            layout=layout,
            is_retire=True,
            retired_replica_ids=tuple(row["retired_replica_ids"]),
            name=row["name"],
        )
    return Skeleton(layout=layout, name=row["name"])


class PrecompileStore:
    """One JSON file: ``{"format": .., "version": .., "sources": {..}}``."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def _read(self) -> dict:
        try:
            document = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (json.JSONDecodeError, OSError) as error:
            # A corrupt store is declaratively discarded, never served.
            _LOGGER.warning(
                "recovery precompile store discarded (%s): %s", self.path, error
            )
            return {}
        if not isinstance(document, dict):
            _LOGGER.warning(
                "recovery precompile store discarded (not a mapping): %s", self.path
            )
            return {}
        found = document.get("format")
        if found != FORMAT_VERSION:
            # An older store describes rows this code no longer defines; the
            # refusal is explicit so a stale file is never half-read.
            _LOGGER.warning(
                "recovery precompile store rejected (format %r, this build writes %r): %s",
                found,
                FORMAT_VERSION,
                self.path,
            )
            return {}
        return document

    @staticmethod
    def _matches(document: dict, version: dict) -> bool:
        # JSON round-trips tuples as lists: compare both sides in the
        # loaded (list-only) form, the single normalization point.
        return document.get("version") == json.loads(json.dumps(version))

    def _write(self, document: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=self.path.parent, delete=False
        ) as handle:
            json.dump(document, handle, sort_keys=True)
            temporary = handle.name
        Path(temporary).replace(self.path)

    def lookup(self, version: dict, source_layout) -> dict | None:
        """Every served row of one compile under an equal version key, or None.

        The returned mapping is keyed by ``repr(source layout)`` and holds
        that layout's delta rows — the ROOT source's entry must exist for a
        hit, and it carries the whole reachable set: the chain's landing
        layouts are stored under their own reprs, because a depth ≥ 2
        runtime serves them too. Miss reasons ride the log, not the return:
        a version mismatch is the store's normal cold path, never an error.
        """

        document = self._read()
        if not document:
            return None
        if not self._matches(document, version):
            _LOGGER.info(
                "recovery precompile store miss (version drift): %s", self.path
            )
            return None
        sources = document.get("sources", {})
        rows = sources.get(repr(source_layout))
        if rows is None:
            _LOGGER.info(
                "recovery precompile store miss (source absent): %s", self.path
            )
            return None
        return sources

    def update(self, version: dict, engine: OnlineRecoveryEngine) -> None:
        document = self._read()
        if not self._matches(document, version):
            document = {"format": FORMAT_VERSION, "version": version, "sources": {}}
        sources = {}
        for (source, delta), evaluation in engine.decisions.items():
            entry = sources.setdefault(repr(source), {"layout": source.to_dict(), "rows": {}})
            entry["rows"][",".join(str(rank) for rank in sorted(delta))] = _row_of(evaluation)
        document["sources"] = sources
        self._write(document)


def engine_from_rows(
    rows_by_source: dict,
    *,
    source_layout,
    topology: PhysicalTopology,
) -> OnlineRecoveryEngine:
    """Rebuild the decision store from a hit."""

    from megatron.core.recovery_decision.context import canonicalize

    by_repr = {repr(source_layout): source_layout}
    decisions = {}
    covered_keys = set()
    for layout_repr, entry in rows_by_source.items():
        layout = by_repr.get(layout_repr)
        if layout is None:
            # A chain landing: a REALIZED layout (argmax shape bound to the
            # surviving ranks' original labels) — rebuilt exactly from its
            # stored mapping.
            layout = by_repr[layout_repr] = NonuniformParallelLayout.from_dict(
                entry["layout"], source="precompile store"
            )
        for delta_repr, row in entry["rows"].items():
            delta = frozenset(int(rank) for rank in delta_repr.split(",") if rank != "")
            kappa = canonicalize(layout, delta, topology)
            decisions[(layout, delta)] = CandidateEvaluation(
                _skeleton_of(row),
                row["utility"],
                row["q_post"],
                row["recovery_seconds"],
            )
            covered_keys.add(kappa.recovery_key)
    return OnlineRecoveryEngine(
        topology=topology, decisions=decisions, covered_keys=frozenset(covered_keys)
    )


__all__ = ["FORMAT_VERSION", "PrecompileStore", "engine_from_rows", "version_key"]
