# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The session store: resumable compile sessions (checkpoint + incremental log).

A compile with a session store runs inside a session directory with THREE
explicit layers, each with its own format version:

* **Base assets** (``base.json``) — the identity and permanent inputs of
  the session: the full-content base document (the same input face the
  precompile ``version_key`` carries; F6: equality by full content, never
  by hash), the per-space stream checkpoints, and the statics-memo
  provenance. The measurement table's CONTENT is deliberately absent —
  the table is round state, not an asset.
* **Session state** (``session.jsonl``) — the incremental log. Every line
  is one JSON document: the operation trail (node payloads, generation
  results, bound values, stable identities, table versions) between
  commits, and — at each COMMIT — the full session-state snapshot the
  next resume restores. Recovery replays to the LAST commit record
  (explicit commit protocol): a tail truncated by a kill is the normal
  case, and a parse failure ends the replay at the last complete line
  before it.
* **Publication** (``publish.json``) — the last committed publication:
  the base version, the frozen-table digest, the coverage size, the
  certification results, and the log root hash (integrity metadata only —
  never an identity).

Damage semantics are fixed (P3): a missing/corrupt/mismatched-format layer
is not an error but a COLD START — the directory is re-initialized exactly
like ``PrecompileStore._read`` discards a corrupt store. One exception is
HARD: after a restore, a re-generated stream prefix whose SHA-256 differs
from the checkpointed one means the kernel's deterministic replay broke —
a non-determinism defect, and the compile refuses (RuntimeError) instead
of resuming.

Floats ride Python's ``json`` repr round-trip (shortest repr is
bit-exact); documents are written ``sort_keys=True`` through the
``PrecompileStore._write`` temp-file-and-replace idiom. The store is
rank-0-only in distributed compiles; callers without a session run the
identical in-memory path.
"""

from __future__ import annotations

import hashlib
import json
import logging
import tempfile
from pathlib import Path

from megatron.core.recovery_decision.context import RecoveryKey, ResourceClass, TemplateID
from megatron.core.recovery_decision.measurement import (
    _placement_json,
    _placement_of_json,
    _template_id_json,
    _template_id_of_json,
)
from megatron.core.recovery_decision.tasks import HandleInfo, HandleReason, SkipCertificate

_LOGGER = logging.getLogger(__name__)

BASE_FORMAT = 1
STATE_FORMAT = 1
PUBLISH_FORMAT = 1

_COMMIT_KIND = "commit"


def _atomic_write_json(path: Path, document: dict) -> None:
    """The ``PrecompileStore._write`` idiom: temp file in the same directory, replace."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        json.dump(document, handle, sort_keys=True)
        temporary = handle.name
    Path(temporary).replace(path)


def _read_json(path: Path) -> dict | None:
    """Read one JSON document; ``None`` on absence or any damage (cold-start semantics)."""

    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (json.JSONDecodeError, OSError) as error:
        _LOGGER.warning("recovery session layer discarded (%s): %s", path, error)
        return None
    if not isinstance(document, dict):
        _LOGGER.warning("recovery session layer discarded (not a mapping): %s", path)
        return None
    return document


def stream_prefix_sha(rows) -> str:
    """The canonical SHA-256 of an emitted stream prefix.

    Rows are the kernel's ``(position, bound, profiles)`` triples; the bound
    rides its hex bit-exact form and the profiles their canonical repr, so
    the digest is stable across processes and matches the replay byte for
    byte.
    """

    digest = hashlib.sha256()
    for position, bound, profiles in rows:
        canonical = repr(
            (
                position,
                bound.hex(),
                tuple((tuple(sizes), tuple(cut)) for sizes, cut in profiles),
            )
        )
        digest.update(canonical.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


class SessionStore:
    """The three-layer session directory (base assets, log, publication)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._base_path = self.path / "base.json"
        self._log_path = self.path / "session.jsonl"
        self._publish_path = self.path / "publish.json"

    # -- layer 1: base assets -------------------------------------------------

    def initialize(self, base_document: dict) -> None:
        """Cold start: pin the base layer and drop every stale session artifact."""

        self.path.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(self._base_path, base_document)
        self._log_path.write_text("", encoding="utf-8")
        if self._publish_path.exists():
            self._publish_path.unlink()

    def rewrite_base(self, base_document: dict) -> None:
        """Refresh the base-asset layer in place (log and publication untouched)."""

        self.path.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(self._base_path, base_document)

    def load_base(self) -> dict | None:
        """The session's base assets, or ``None`` when absent/corrupt/mismatched."""

        document = _read_json(self._base_path)
        if document is None:
            return None
        if document.get("format") != BASE_FORMAT:
            _LOGGER.warning(
                "recovery session base rejected (format %r, this build writes %r): %s",
                document.get("format"),
                BASE_FORMAT,
                self._base_path,
            )
            return None
        return document

    # -- layer 2: the incremental log ------------------------------------------

    def append_log(self, document: dict) -> None:
        """Append one JSON line (an operation-trail event or a commit record)."""

        self.path.mkdir(parents=True, exist_ok=True)
        with self._log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(document, sort_keys=True) + "\n")

    def replay_log(self) -> list[dict]:
        """Parse every complete line up to and including the LAST commit record.

        The replay never reads past the last commit: anything after it is an
        uncommitted tail by definition. A line that fails to parse — or
        drifts format — ends the replay there (a kill mid-write truncates
        the tail; damage before a commit only loses the commits after it).
        """

        try:
            raw = self._log_path.read_text(encoding="utf-8")
        except OSError:
            return []
        lines: list[dict] = []
        last_commit = -1
        for index, line in enumerate(raw.splitlines()):
            if not line.strip():
                continue
            try:
                document = json.loads(line)
            except json.JSONDecodeError:
                _LOGGER.warning(
                    "recovery session log truncated at line %d (unreadable): %s",
                    index,
                    self._log_path,
                )
                break
            if not isinstance(document, dict) or document.get("format") != STATE_FORMAT:
                _LOGGER.warning(
                    "recovery session log line %d rejected (format drift): %s",
                    index,
                    self._log_path,
                )
                break
            lines.append(document)
            if document.get("kind") == _COMMIT_KIND:
                last_commit = len(lines) - 1
        return lines[: last_commit + 1]

    # -- layer 3: publication ---------------------------------------------------

    def write_publish(self, document: dict) -> None:
        _atomic_write_json(self._publish_path, document)

    def load_publish(self) -> dict | None:
        document = _read_json(self._publish_path)
        if document is None:
            return None
        if document.get("format") != PUBLISH_FORMAT:
            _LOGGER.warning(
                "recovery session publish layer rejected (format %r): %s",
                document.get("format"),
                self._publish_path,
            )
            return None
        return document


# -- snapshot (de)serialization ---------------------------------------------------
#
# The snapshot mirrors the build's logical state: records with their
# permanent entries and round-scoped bookkeeping, the chain frontier, the
# stream checkpoints, the statics memo. Layouts deduplicate into a
# ``repr``-keyed pool so the restored object graph shares objects the way
# the live one does (record sources, chain sets and dict keys re-bind to
# single instances). Every key face gets an explicit codec — the snapshot
# is data, never executable.


def skeleton_document(skeleton) -> dict:
    return {
        "layout": skeleton.layout.to_dict(),
        "is_retire": skeleton.is_retire,
        "retired_replica_ids": list(skeleton.retired_replica_ids),
        "name": skeleton.name,
    }


def skeleton_of(document: dict):
    from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout
    from megatron.core.recovery_decision.skeleton_library import Skeleton

    return Skeleton(
        layout=NonuniformParallelLayout.from_dict(document["layout"], source="recovery session"),
        is_retire=bool(document["is_retire"]),
        retired_replica_ids=tuple(int(rank) for rank in document["retired_replica_ids"]),
        name=str(document["name"]),
    )


def static_document(static) -> dict:
    return {
        "q_low": static.q_low,
        "recovery_seconds": static.recovery_seconds,
        "progress_samples": static.progress_samples,
        "template_id": _template_id_json(static.template_id),
        "descriptor": _placement_json(static.descriptor),
    }


def static_of(document: dict):
    from megatron.core.recovery_decision.portfolio import StaticEval

    return StaticEval(
        q_low=float(document["q_low"]),
        recovery_seconds=float(document["recovery_seconds"]),
        progress_samples=float(document["progress_samples"]),
        template_id=_template_id_of_json(document["template_id"]),
        descriptor=_placement_of_json(document["descriptor"]),
    )


def evaluation_document(evaluation) -> dict:
    return {
        "skeleton": skeleton_document(evaluation.skeleton),
        "utility": evaluation.utility,
        "q_post": evaluation.q_post,
        "recovery_seconds": evaluation.recovery_seconds,
    }


def structural_key_document(key) -> list:
    """The ``(TemplateID, is_retire)`` structural key as JSON."""

    template_id, is_retire = key
    return ["structural", _template_id_json(template_id), bool(is_retire)]


def structural_key_of(document: list):
    return (_template_id_of_json(document[1]), bool(document[2]))


def _resource_class_document(resource_class: ResourceClass) -> list:
    return [
        int(resource_class.num_surviving_ranks),
        list(resource_class.node_occupancy),
        list(resource_class.rack_occupancy),
    ]


def _resource_class_of(document: list) -> ResourceClass:
    return ResourceClass(
        num_surviving_ranks=int(document[0]),
        node_occupancy=tuple(int(value) for value in document[1]),
        rack_occupancy=tuple(int(value) for value in document[2]),
    )


def recovery_key_document(key: RecoveryKey) -> list:
    """The ``(ResourceClass, TemplateID)`` coverage key as JSON."""

    return [
        "recovery",
        _resource_class_document(key.resource_class),
        _template_id_json(key.template_id),
    ]


def recovery_key_of(document: list) -> RecoveryKey:
    return RecoveryKey(
        resource_class=_resource_class_of(document[1]),
        template_id=_template_id_of_json(document[2]),
    )


def key_document(key) -> list:
    """The one dispatch point for every snapshot key face."""

    if isinstance(key, RecoveryKey):
        return recovery_key_document(key)
    if isinstance(key, TemplateID):
        return ["template", _template_id_json(key)]
    if isinstance(key, tuple) and len(key) == 2 and isinstance(key[1], bool):
        return structural_key_document(key)
    if (
        isinstance(key, tuple)
        and len(key) == 2
        and isinstance(key[0], tuple)
        and isinstance(key[1], tuple)
    ):
        # The _StaticsMemo key: (structural key, placement fingerprint).
        return ["memo", structural_key_document(key[0]), [list(part) for part in key[1]]]
    raise TypeError(f"snapshot key face is not serializable: {type(key)!r}")


def key_of(document: list):
    kind = document[0]
    if kind == "recovery":
        return recovery_key_of(document)
    if kind == "template":
        return _template_id_of_json(document[1])
    if kind == "structural":
        return structural_key_of(document)
    if kind == "memo":
        fingerprint = tuple(tuple(int(v) for v in part) for part in document[2])
        return (structural_key_of(document[1]), fingerprint)
    raise ValueError(f"snapshot key face is not restorable: {kind!r}")


def base_assets_document(
    *, identity: dict, build, stream_checkpoints
) -> dict:
    """Layer 1: the session's PERMANENT assets (rewritten atomically at each commit).

    ``identity`` is the full-content compile identity (every input the
    deterministic segment reads EXCEPT the measurement table's content —
    the table is round state). The statics memo and the per-space stream
    checkpoints are permanent, table-independent assets: statics never
    re-derive and stream prefixes only grow, so the latest value is always
    the right one.
    """

    return {
        "format": BASE_FORMAT,
        "identity": identity,
        "memo": [
            {"key": key_document(key), "static": static_document(static)}
            for key, static in build.memo.statics.items()
        ],
        "streams": {
            repr(space_key): {
                "space": list(space_key),
                "emitted_len": checkpoint["emitted_len"],
                "sha256": checkpoint["sha256"],
            }
            for space_key, checkpoint in stream_checkpoints.items()
        },
    }


def session_state_document(*, build, chain, source_layout, table_document=None) -> dict:
    """Layer 2's commit payload: the round-scoped logical state of the session."""

    pool: dict[str, object] = {}

    def bind(layout) -> str:
        key = repr(layout)
        pool.setdefault(key, layout)
        return key

    bind(source_layout)
    records = []
    for record in build.records:
        source_key = bind(record.source)
        best_key = None
        for key, evaluation in record.scored.items():
            if evaluation is record.best:
                best_key = key_document(key)
        records.append(
            {
                "source": source_key,
                "source_layout": record.source.to_dict(),
                "delta": sorted(int(rank) for rank in record.delta),
                "surviving": [int(rank) for rank in record.surviving],
                "entries": [
                    {
                        "key": key_document(key),
                        "candidate": skeleton_document(entry.candidate),
                        "realized": skeleton_document(entry.realized),
                        "static": static_document(entry.static),
                    }
                    for key, entry in record.entries.items()
                ],
                "handled": [
                    {
                        "key": key_document(key),
                        "reason": info.reason.value,
                        "table_version": info.table_version,
                    }
                    for key, info in record.handled.items()
                ],
                "suspended": [
                    {
                        "kind": cert.kind,
                        "key": None if cert.key is None else key_document(cert.key),
                        "position": cert.position,
                        "bound": cert.bound,
                        "table_version": cert.table_version,
                    }
                    for cert in record.suspended
                ],
                "scored": [
                    {"key": key_document(key), "evaluation": evaluation_document(evaluation)}
                    for key, evaluation in record.scored.items()
                ],
                "best": best_key,
                "walk_pos": record.walk_pos,
                "walk_seen": record.walk_seen,
                "distance": record.distance,
            }
        )
    return {
        "format": STATE_FORMAT,
        "table_version": build.table_version,
        "table": table_document,
        "infeasible": [
            [_template_id_json(template_id), _placement_json(placement)]
            for template_id, placement in sorted(
                build.overlay.infeasible, key=lambda item: repr(item)
            )
        ],
        "records": records,
        "covered_keys": sorted(
            json.dumps(key_document(key), sort_keys=True) for key in build.covered_keys
        ),
        "representatives": [
            {"skeleton": skeleton_document(rep.skeleton), "static": static_document(rep.static)}
            for rep in build.representatives
        ],
        "chain": {
            "frontier": [[bind(layout), int(distance)] for layout, distance in chain["frontier"]],
            "frontier_layouts": {
                repr(layout): layout.to_dict() for layout, _distance in chain["frontier"]
            },
            "visited": sorted(repr(layout) for layout in chain["visited"]),
            "visited_layouts": {
                repr(layout): layout.to_dict() for layout in chain["visited"]
            },
            "landings": [bind(layout) for layout in chain.get("landings", [])],
            "landings_layouts": {
                repr(layout): layout.to_dict() for layout in chain.get("landings", [])
            },
            "source": repr(source_layout),
            "source_layout": source_layout.to_dict(),
        },
    }


def restore_session_state(document: dict, *, build):
    """Rebuild the snapshot into a fresh ``CoverageBuild``; return the chain state.

    ``build`` must be a NEW ``CoverageBuild`` (its overlay/table_version are
    overwritten from the snapshot; the memo's identity re-pins at first use).
    The chain document comes back as
    ``{"frontier": [(layout, distance)], "visited": set}`` with layouts
    rehydrated from the snapshot's own layout table.
    """

    from megatron.core.recovery_decision.coverage import RecordBuild, RecordEntry, Representative
    from megatron.core.recovery_decision.portfolio import CandidateEvaluation

    chain_document = document.get("chain", {})
    pool: dict[str, object] = {}
    for face in ("visited_layouts", "frontier_layouts"):
        for key, layout_document in chain_document.get(face, {}).items():
            pool.setdefault(key, _layout_of(layout_document))
    source_key = chain_document.get("source")
    if source_key:
        pool.setdefault(source_key, _layout_of(chain_document["source_layout"]))

    build.overlay = build.overlay.with_verdicts(
        frozenset(
            (_template_id_of_json(template_id), _placement_of_json(placement))
            for template_id, placement in document.get("infeasible", [])
        )
    )
    build.table_version = int(document.get("table_version", 0))

    best_keys: list[list | None] = []
    for raw in document.get("records", []):
        source = pool[raw["source"]] if raw["source"] in pool else _layout_of(raw["source_layout"])
        record = RecordBuild(
            source=source,
            delta=frozenset(int(rank) for rank in raw["delta"]),
            surviving=tuple(int(rank) for rank in raw["surviving"]),
            distance=int(raw.get("distance", 0)),
        )
        for entry_raw in raw["entries"]:
            record.entries[key_of(entry_raw["key"])] = RecordEntry(
                candidate=skeleton_of(entry_raw["candidate"]),
                realized=skeleton_of(entry_raw["realized"]),
                static=static_of(entry_raw["static"]),
            )
        for handled_raw in raw["handled"]:
            record.handled[key_of(handled_raw["key"])] = HandleInfo(
                HandleReason(handled_raw["reason"]), int(handled_raw["table_version"])
            )
        for cert_raw in raw["suspended"]:
            record.suspended.append(
                SkipCertificate(
                    kind=cert_raw["kind"],
                    key=None if cert_raw["key"] is None else key_of(cert_raw["key"]),
                    position=int(cert_raw["position"]),
                    bound=float(cert_raw["bound"]),
                    table_version=int(cert_raw["table_version"]),
                )
            )
        for scored_raw in raw["scored"]:
            record.scored[key_of(scored_raw["key"])] = CandidateEvaluation(
                skeleton_of(scored_raw["evaluation"]["skeleton"]),
                float(scored_raw["evaluation"]["utility"]),
                float(scored_raw["evaluation"]["q_post"]),
                float(scored_raw["evaluation"]["recovery_seconds"]),
            )
        best_keys.append(raw["best"])
        build.records.append(record)
        build.by_space.setdefault(record.space, []).append(record)
    for record, best_key in zip(build.records, best_keys):
        if best_key is not None:
            record.best = record.scored[key_of(best_key)]
    for raw in document.get("representatives", []):
        build.representatives.append(
            Representative(skeleton=skeleton_of(raw["skeleton"]), static=static_of(raw["static"]))
        )
    for raw_key in document.get("covered_keys", []):
        build.covered_keys.add(key_of(json.loads(raw_key)))
    chain = {
        "frontier": [
            (pool[layout_repr], int(distance))
            for layout_repr, distance in chain_document.get("frontier", [])
        ],
        "visited": {pool[layout_repr] for layout_repr in chain_document.get("visited", [])},
        "landings": [
            pool.setdefault(layout_repr, _layout_of(chain_document["landings_layouts"][layout_repr]))
            for layout_repr in chain_document.get("landings", [])
        ],
    }
    return chain


def restore_base_assets(document: dict, *, build):
    """Rehydrate layer 1's permanent assets: the statics memo and stream checkpoints.

    Returns the ``{space_key: {"emitted_len", "sha256"}}`` checkpoint map the
    certifier must verify against a deterministic replay before first stream
    use (the P3 hard-error point).
    """

    for raw in document.get("memo", []):
        build.memo.statics[key_of(raw["key"])] = static_of(raw["static"])
    return {
        tuple(space["space"]): {
            "emitted_len": int(space["emitted_len"]),
            "sha256": space["sha256"],
        }
        for space in document.get("streams", {}).values()
    }


def _layout_of(document: dict):
    from megatron.core.nonuniform_parallel_layout import NonuniformParallelLayout

    return NonuniformParallelLayout.from_dict(document, source="recovery session")


class CompileSession:
    """The compile's session facade: begin (cold or restore), event, commit.

    The commit protocol is explicit: :meth:`commit` appends ONE commit line
    carrying the round-scoped state snapshot, rewrites the base-asset layer
    (memo + stream checkpoints, permanent and monotone) and refreshes the
    publication layer atomically. A kill between commits costs the work
    after the last one; recovery restores the last commit's snapshot and
    the deterministic compile re-derives the rest.
    """

    def __init__(self, store: SessionStore, *, identity: dict) -> None:
        self.store = store
        # JSON round-trips tuples as lists: normalize BOTH sides through the
        # loaded (list-only) form — the same single normalization point the
        # precompile store's full-content comparison uses.
        self.identity = json.loads(json.dumps(identity))
        self.restored: dict | None = None
        self.restored_base: dict | None = None
        self.events_logged = 0

    def begin(self) -> bool:
        """Open the session; ``True`` when a compatible prior session was restored.

        A base layer whose content differs from this compile's identity (or
        that is absent/corrupt/mismatched-format) is a cold start: the
        directory is re-initialized. Otherwise the log replays to the last
        commit and its snapshot plus base assets are held in
        ``restored``/``restored_base``.
        """

        base = self.store.load_base()
        if base is not None and base.get("identity") == self.identity:
            lines = self.store.replay_log()
            for line in reversed(lines):
                if line.get("kind") == _COMMIT_KIND:
                    self.restored = line.get("state")
                    break
            self.restored_base = base
            if self.restored is not None:
                _LOGGER.info(
                    "recovery session restored from %s (commit state, %d log lines)",
                    self.store.path,
                    len(lines),
                )
                return True
            return False
        if base is not None:
            _LOGGER.info(
                "recovery session %s describes a different compile: cold start",
                self.store.path,
            )
        self.store.initialize({"format": BASE_FORMAT, "identity": self.identity})
        return False

    def record_event(self, kind: str, **payload) -> None:
        """Append one operation-trail event (the debugging log face)."""

        self.store.append_log({"format": STATE_FORMAT, "kind": kind, **payload})
        self.events_logged += 1

    def mark_complete(self) -> None:
        """Record the session's completion in the publication layer."""

        publish = self.store.load_publish() or {}
        publish["complete"] = True
        self.store.write_publish(publish)

    def commit(
        self,
        *,
        build,
        chain,
        source_layout,
        stream_checkpoints,
        publish: dict,
        table_document: dict | None = None,
    ) -> None:
        """One commit: trail event + full state, base assets, publication.

        ``table_document`` is the frozen table the state was certified under
        (round state, carried in the commit so the next resume can diff it).
        """

        state = session_state_document(
            build=build,
            chain=chain,
            source_layout=source_layout,
            table_document=table_document,
        )
        self.store.append_log(
            {"format": STATE_FORMAT, "kind": _COMMIT_KIND, "state": state}
        )
        self.store.write_publish(
            {
                "format": PUBLISH_FORMAT,
                "identity": self.identity,
                "log_root": _log_root(self.store),
                "state_summary": {
                    "records": len(state["records"]),
                    "covered_keys": len(state["covered_keys"]),
                    "table_version": state["table_version"],
                },
                **publish,
            }
        )
        self.store.rewrite_base(
            base_assets_document(
                identity=self.identity, build=build, stream_checkpoints=stream_checkpoints
            )
        )


def _log_root(store: SessionStore) -> str:
    """The SHA-256 over the log's bytes — integrity metadata, never an identity."""

    try:
        return hashlib.sha256(store._log_path.read_bytes()).hexdigest()
    except OSError:
        return ""


__all__ = [
    "BASE_FORMAT",
    "PUBLISH_FORMAT",
    "STATE_FORMAT",
    "CompileSession",
    "SessionStore",
    "base_assets_document",
    "restore_base_assets",
    "restore_session_state",
    "session_state_document",
    "stream_prefix_sha",
]
