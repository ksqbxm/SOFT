# Copyright (c) 2026, Hygon Information Technology Co., Ltd.

"""Recovery-engine selection: the stub and the exact planner behind one contract.

Both engines implement the same executor contract (``decide`` /
``validate_recovery_schedule`` / process-local activation) and the executor
consumes none of their internals, so the choice is an explicit switch:

* ``stub`` (the default) — the YAML-driven deterministic engine. It stays the
  default so this change cannot alter existing behaviour, and it stays
  available as the executor's regression baseline;
* ``planner`` — the exact offline compile (``megatron.core.recovery_decision``)
  installed at startup.

Startup does three things for the planner, in order:

1. validate that the CONFIGURED coverage bounds reach the scheduled fault
   chain (``required_coverage_bounds``), because a chain outside the compiled
   domain would abort mid-flight with ``UNSEEN_RECOVERY_CONTEXT``;
2. compile the decision table — on the active group's rank 0, broadcasting
   ``(decisions, covered_keys)`` to every other participant, or raising the
   same error on all of them;
3. replay the scheduled chain against the compiled store
   (``validate_recovery_schedule``) so a misconfigured schedule is named here.

The fault table is read ONLY for fault injection and for that coverage
validation. The planner never reads ``recovery_action`` to pick a strategy:
the action is an output of the search, not an input.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from megatron.core.nonuniform_parallel_recovery_policy import (
    NonuniformParallelPrototypeFaultEvent,
    required_coverage_bounds,
)

_LOGGER = logging.getLogger(__name__)

ENGINE_STUB = "stub"
ENGINE_PLANNER = "planner"

# The active process-local decision entry. Bound once at startup by
# ``install_recovery_engine``; never re-bound mid-run.
_DECIDE: Callable | None = None


def executor_fingerprint() -> str:
    """Content hash of the recovery executor plus the core version.

    The calibration artifact records this so a table measured against one
    executor build is never reused by another. A content hash rather than a
    version string: the executor is a set of files inside the Megatron-LM
    checkout, and the checkout's version does not move when they do.
    """

    import hashlib
    from pathlib import Path

    import megatron.core as core_package
    from megatron.core.package_info import __version__ as core_version

    core_dir = Path(core_package.__file__).parent
    digest = hashlib.sha256()
    for name in sorted(
        path.name for path in core_dir.glob("nonuniform_parallel*.py")
    ):
        digest.update(name.encode("utf-8"))
        digest.update((core_dir / name).read_bytes())
    return f"megatron-core {core_version}+nonuniform-{digest.hexdigest()[:16]}"


def validate_planner_coverage(args: Any, faults) -> None:
    """Fail fast when the configured coverage bounds do not reach the schedule.

    ``depth`` must reach the layout recovered after every prior fault and
    ``cardinality`` must cover the largest single ``kill_ranks`` set. Both are
    caller configuration; neither is inferred, because silently widening them
    would hide the cost the operator is choosing.
    """

    if not faults:
        return
    depth = int(getattr(args, "recovery_coverage_depth", 1))
    cardinality = int(getattr(args, "recovery_coverage_cardinality", 1))
    needed_depth, needed_cardinality = required_coverage_bounds(faults)
    if depth < needed_depth or cardinality < needed_cardinality:
        raise ValueError(
            "the configured recovery coverage does not reach the scheduled fault chain: "
            f"the schedule needs depth>={needed_depth} and cardinality>={needed_cardinality}, "
            f"but --recovery-coverage-depth={depth} and "
            f"--recovery-coverage-cardinality={cardinality}. The uncovered faults would abort "
            "at runtime with UNSEEN_RECOVERY_CONTEXT."
        )


def install_recovery_engine(
    *, args: Any, runtime: Any, forced_decision: Any = None
) -> tuple[Any, Any]:
    """Compile/validate and install the selected engine; return it with its artifacts.

    Returns ``(engine, artifacts)``: the installed engine plus, for the
    planner, the compile by-products (:class:`CompileArtifacts` — populated
    on the rank that ran the recompile, empty elsewhere). The calibration
    job reads the manifest item's analytical baseline from them. The stub
    path returns ``(stub, None)``.

    ``forced_decision`` is the calibration job's test-only fixed entry: a
    :class:`~megatron.core.recovery_decision.calibration.MeasurementItem`-shaped
    triple ``(identity, target_layout, action)`` that pins ONE transition.
    Production never passes it.
    """

    global _DECIDE

    engine_name = str(getattr(args, "recovery_engine", ENGINE_STUB) or ENGINE_STUB)
    faults = _scheduled_faults(args)

    if engine_name == ENGINE_STUB:
        if forced_decision is not None:
            # Defense in depth behind the feature-layer check: the stub has
            # no forced-decision entry, so a calibration job here would
            # silently measure the stub's own transition instead of the
            # pinned one.
            raise ValueError(
                "--recovery-calibration-job requires --recovery-engine=planner "
                "(the stub engine ignores the pinned decision)"
            )
        from megatron.core.nonuniform_parallel_recovery_stub import (
            decide_recovery as stub_decide,
        )
        from megatron.core.nonuniform_parallel_recovery_stub import (
            set_active_recovery_engine as set_stub_engine,
        )
        from megatron.core.nonuniform_parallel_recovery_stub import (
            validate_stub_fault_table,
        )

        stub = validate_stub_fault_table(
            args.nonuniform_parallel_prototype_elastic_config,
            source_layout=runtime.topology.layout,
        )
        set_stub_engine(stub)
        _DECIDE = stub_decide
        _LOGGER.info("recovery engine: stub (YAML-driven, deterministic)")
        return stub, None

    if engine_name != ENGINE_PLANNER:
        raise ValueError(
            f"--recovery-engine must be {ENGINE_STUB} or {ENGINE_PLANNER}, got {engine_name!r}"
        )

    import torch.distributed as dist

    from megatron.core.recovery_decision.calibration import ForcedCandidateEngine, RunFingerprint
    from megatron.core.recovery_decision.compiler import compile_recovery_portfolio
    from megatron.core.recovery_decision.engine import decide_recovery as planner_decide
    from megatron.core.recovery_decision.engine import set_active_recovery_engine
    from megatron.core.recovery_decision.physical_topology import PhysicalTopology

    validate_planner_coverage(args, faults)

    source_layout = runtime.topology.layout
    topology = PhysicalTopology.from_args(args)
    fingerprint = RunFingerprint.from_args(args, topology, executor_version=executor_fingerprint())

    compiled, artifacts = compile_recovery_portfolio(
        args=args,
        runtime=runtime,
        source_layout=source_layout,
        fingerprint=fingerprint,
        return_artifacts=True,
    )

    if faults:
        # The chain must be inside the compiled domain, and every scheduled
        # kill_ranks must exist in the layout recovered after the previous
        # fault. Both fail here, by name, instead of mid-flight.
        compiled.validate_recovery_schedule(source_layout, faults)

    engine = compiled
    if forced_decision is not None:
        identity, target_layout, action = forced_decision
        engine = ForcedCandidateEngine(
            compiled,
            pinned_identity=identity,
            pinned_target=target_layout,
            pinned_action=action,
        )
    set_active_recovery_engine(engine)
    _DECIDE = planner_decide
    _LOGGER.info(
        "recovery engine: planner (exact compile) identities=%d covered_keys=%d rank=%s",
        len(compiled.decisions),
        len(compiled.covered_keys),
        dist.get_rank() if dist.is_initialized() else 0,
    )
    return engine, artifacts


def decide_recovery(source_layout, failed_ranks):
    """Delegate to the installed engine's decision entry."""

    if _DECIDE is None:
        raise RuntimeError(
            "no recovery engine is installed; call install_recovery_engine at startup first"
        )
    return _DECIDE(source_layout, failed_ranks)


def _scheduled_faults(args: Any) -> tuple[NonuniformParallelPrototypeFaultEvent, ...]:
    elastic = getattr(args, "nonuniform_parallel_prototype_elastic", None)
    return tuple(getattr(elastic, "faults", ()) or ())


__all__ = [
    "ENGINE_PLANNER",
    "ENGINE_STUB",
    "decide_recovery",
    "executor_fingerprint",
    "install_recovery_engine",
    "validate_planner_coverage",
]
