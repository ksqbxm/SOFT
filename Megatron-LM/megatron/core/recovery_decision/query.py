# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Template-directed measurement queries over the lazy coverage records.

The frozen table prices exact ``(template_id, placement_descriptor)``
identities. A candidate the search never materialized (bounds pruned it
under the analytical model) can still carry a MEASURED throughput the
pruning never saw — the bounds are measurement-free, so the coverage
obligation is discharged by LOOKUP: every measured identity a record's
space could realize is either materialized (scored exactly by the normal
path) or covered by an open :class:`tasks.MeasurementQueryTask` whose
bound dominates whatever the measurement could serve.

Two indexes keep that obligation cheap (``query.py`` is the only module
that reasons across records):

* :class:`MeasuredEntryIndex` — the exact ``(template_id, descriptor)``
  key of every MATERIALIZED entry, across records. Round updates
  reverse-lookup through it: a table diff touches exactly the known
  entries, never a re-scan of the spaces.
* :class:`TemplateCoverageIndex` — template compatibility → record
  spaces, as a CONSERVATIVE SUPERSET: a template is compatible when its
  inverted shape matches the space's ``(survivors, layers,
  microbatches)`` and clears the pool's ``MIN_REPLICAS`` floor — dims
  and tp-size filters are deliberately NOT applied here (a pruned
  candidate must stay discoverable). The index is built from the space
  enumeration face only, NEVER back-built from materialized entries, and
  every materialization verifies the template exactly.

The directed materialization (:func:`materialize_template`) enumerates
ALL identities sharing the template on one record — the RECONFIGURE
skeleton of the inverted shape and the record's applicable RETIRE
skeleton (the template does not distinguish them) — places each through
the ORIGINAL placement rules (placeholder ranks ≠ actual placement), and
matches the realized descriptor against the table exactly. One directed
materialization per (record, template) serves every descriptor the table
holds for that template.
"""

from __future__ import annotations

from megatron.core.recovery_decision.context import TemplateID
from megatron.core.recovery_decision.measurement import MeasurementTable
from megatron.core.recovery_decision.shape_rank import shape_of_template
from megatron.core.recovery_decision.shape_space import MIN_REPLICAS, shape_dims_ok
from megatron.core.recovery_decision.skeleton_library import (
    Skeleton,
    reconfigure_skeleton,
    retire_skeleton,
)
from megatron.core.recovery_decision.static_identity import target_class_counts  # noqa: F401


class MeasuredEntryIndex:
    """Exact ``(template_id, descriptor)`` → materialized entries, across records.

    Rebuilt from the build's records and maintained at materialization; the
    reverse lookup a round's table diff walks. ``has_template`` answers the
    per-record question the query opener asks.
    """

    def __init__(self) -> None:
        self._by_identity: dict[tuple, list] = {}
        self._templates_by_record: dict[int, set] = {}

    def add(self, record, key, entry) -> None:
        identity = (entry.static.template_id, entry.static.descriptor)
        self._by_identity.setdefault(identity, []).append((record, key))
        self._templates_by_record.setdefault(id(record), set()).add(key[0])

    def entries_for(self, template_id: TemplateID, descriptor):
        return list(self._by_identity.get((template_id, descriptor), ()))

    def has_template(self, record, template_id: TemplateID) -> bool:
        """Whether ``record`` holds any materialized entry of this template."""

        return template_id in self._templates_by_record.get(id(record), set())

    def build(self, records) -> "MeasuredEntryIndex":
        for record in records:
            for key, entry in record.entries.items():
                self.add(record, key, entry)
        return self


class TemplateCoverageIndex:
    """Template compatibility → record spaces, as a conservative superset.

    ``covers(space, template)`` is pure arithmetic: the inverted shape's
    rank count equals the space's survivors, its layer partition matches,
    the template's microbatches sum to the space's total, and the replica
    count clears ``MIN_REPLICAS``. Deliberately LOOSER than the pool spec's
    dims/tp filters — a template pruned by those filters must still be
    discoverable (the directed materialization verifies exactly). The index
    is never back-built from materialized entries.
    """

    def __init__(self) -> None:
        self._shape_cache: dict[TemplateID, tuple] = {}

    def _inverted(self, template_id: TemplateID):
        cached = self._shape_cache.get(template_id)
        if cached is None:
            cached = self._shape_cache[template_id] = shape_of_template(template_id)
        return cached

    def covers(self, space: tuple[int, int, int], template_id: TemplateID) -> bool:
        survivors, num_layers, total_microbatches = space
        shape, microbatches = self._inverted(template_id)
        if len(shape.profiles) < MIN_REPLICAS:
            return False
        if sum(microbatches) != total_microbatches:
            return False
        if shape.num_ranks != survivors:
            return False
        return all(
            profile.num_layers == num_layers and sum(profile.cut) == num_layers
            for profile in shape.profiles
        )


def template_skeletons(record, template_id: TemplateID, allowed):
    """Every candidate skeleton of ``record`` whose template matches exactly.

    Yields the RECONFIGURE skeleton of the inverted shape (when the shape
    clears the domain checks) and the record's RETIRE skeleton (when its
    template matches). The template check is the EXACT verification the
    coverage index's conservativeness defers to.
    """

    shape, _microbatches = shape_of_template(template_id)
    if shape.num_ranks == len(record.surviving):
        if allowed is None or shape_dims_ok(shape, allowed):
            skeleton = reconfigure_skeleton(shape, record.space[2])
            if skeleton.template_id == template_id:
                yield skeleton
    retire = retire_skeleton(record.source, record.delta)
    if retire is not None and retire.template_id == template_id:
        yield retire


def materialize_template(certifier, record, template_id: TemplateID, *, measurement):
    """One directed materialization: place, match, and price (or close).

    Returns ``(hit, keys)``: ``hit`` is True when at least one identity's
    realized descriptor carries a measured value in the table — the entry is
    materialized and scored exactly (the normal path serves the measured
    throughput, bit-identical to a full injection). A miss closes the
    support branch WITHOUT inserting an entry the search would have
    materialized anyway had its analytical utility mattered (its bound
    could not have certified it below the incumbent). Existing entries are
    reused, never duplicated.
    """

    hits = []
    for skeleton in template_skeletons(record, template_id, certifier.allowed):
        key = (skeleton.template_id, skeleton.is_retire)
        entry = record.entries.get(key)
        if entry is None:
            realized, static = certifier.build.place_and_realize(
                record.source,
                skeleton,
                record.surviving,
                topology=certifier.topology,
                profile=certifier.profile,
                budget=certifier.budget,
            )
            if measurement.measured(static.template_id, static.descriptor) is None:
                continue  # this identity is unmeasured: the branch closes
            entry = certifier.build.materialize(
                record,
                skeleton,
                topology=certifier.topology,
                profile=certifier.profile,
                budget=certifier.budget,
            )
        if measurement.measured(entry.static.template_id, entry.static.descriptor) is not None:
            hits.append(key)
            certifier._score_pending(record)
    return bool(hits), hits


__all__ = [
    "MeasuredEntryIndex",
    "TemplateCoverageIndex",
    "materialize_template",
    "template_skeletons",
]
