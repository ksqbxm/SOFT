"""Extra instrumentation for diagnostic SOFT jobs, using each rank's event clock."""
import functools
import json
import os
import time
from pathlib import Path


class RecoveryDiagnostics:
    def __init__(self, recorder):
        self.recorder = recorder
        self.iteration = None
        self.profiler = None
        self.profile_requested = os.getenv("NU_RECOVERY_KINETO") == "1"

    def span(self, name, operation, *args, **kwargs):
        start = time.perf_counter_ns()
        try:
            return operation(*args, **kwargs)
        finally:
            end = time.perf_counter_ns()
            self.recorder.emit("recovery_diagnostic_span", iteration=self.iteration, name=name,
                               start_ns=start, end_ns=end, pid=os.getpid())

    def install(self, space):
        from megatron.core import nonuniform_parallel as nu
        from megatron.core import \
            nonuniform_parallel_recovery_landing as landing
        from megatron.core import \
            nonuniform_parallel_recovery_transfer as transfer

        def wrap(namespace, key, label):
            operation = namespace[key]

            @functools.wraps(operation)
            def measured(*args, **kwargs):
                return self.span(label, operation, *args, **kwargs)
            namespace[key] = measured

        wrap(vars(transfer), "_planned_recovery_report", "report")
        wrap(vars(transfer), "_validate_target_coverage", "coverage")
        wrap(vars(landing), "connect_recovery_peers", "preconnect")
        wrap(space, "_restore_nonuniform_parallel_data_path_after_recovery_step", "restore_data_path")
        wrap(space, "prepare_recovery_transfer", "prepare_transfer_inclusive")
        wrap(space, "reinitialize_nonuniform_distributed_world", "replace_world")

        # The PG GUID in ProcessGroupNCCL host messages corresponds to the c10d
        # group name. RCCL's native commId is a separate identifier.
        group_iteration = None
        recorded = set()
        reused = set()
        create = nu._create_ordered_groups
        restore = nu.register_retained_recovery_group
        replace = space["reinitialize_nonuniform_distributed_world"]

        def record(group, namespace, members, origin):
            key = (namespace, tuple(members))
            if key in recorded:
                return
            recorded.add(key)
            self.recorder.emit("recovery_group_identity", iteration=group_iteration, namespace=namespace,
                               logical_members=list(members), backend_members=list(nu.nonuniform_parallel_distributed_ranks(members)),
                               pg_name=str(group.group_name), group_rank=nu.dist.get_rank(group),
                               origin=origin, pid=os.getpid())

        @functools.wraps(replace)
        def replacement(members, **kwargs):
            nonlocal group_iteration
            mapping = replace(members, **kwargs)
            group_iteration = self.iteration
            recorded.clear()
            reused.clear()
            if self.recorder.rank in members:
                record(nu.dist.group.WORLD, "WORLD", members, "new")
            return mapping

        @functools.wraps(restore)
        def retained(group, snapshot, mapped):
            result = restore(group, snapshot, mapped)
            if snapshot is not None:
                reused.add(id(group))
            return result

        @functools.wraps(create)
        def ordered(ranks, *, namespace, **kwargs):
            groups = create(ranks, namespace=namespace, **kwargs)
            if group_iteration is not None:
                for members, group in groups.items():
                    if self.recorder.rank in members:
                        record(group, namespace, members, "reused" if id(group) in reused else "new")
            return groups

        space["reinitialize_nonuniform_distributed_world"] = replacement
        nu._create_ordered_groups = ordered
        nu.register_retained_recovery_group = retained

    def start_profile(self):
        if self.profile_requested and self.profiler is None:
            import torch

            self.profiler = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=True,
            )
            self.profiler.start()

    def finish_profile(self):
        if self.profiler is not None:
            path = self.recorder.directory.parent / "profiles"
            path.mkdir(exist_ok=True)
            self.profiler.stop()
            self.profiler.export_chrome_trace(str(path / f"rank-{self.recorder.rank}-step-{self.iteration}.json"))
            self.profiler = None


def install_b7_replay(spec):
    """Pin the archived B2 winner only for the rank-13 memory diagnostic."""
    from megatron.core.nonuniform_parallel_layout import \
        NonuniformParallelLayout
    from megatron.core.nonuniform_parallel_recovery_policy import (
        RecoveryAction, RecoveryDecision)

    from hcu_megatron.features_manager.nonuniform import \
        nonuniform_recovery_engine as engine

    if (spec["mode"], spec["model_name"], spec["world_size"], spec["case_id"], spec["diagnostic"], spec["method"]) != (
        "smoke", "8b", 32, "single_gpu", True, "soft"
    ):
        raise ValueError("B7 replay requires a diagnostic 8b/32 single_gpu smoke run")
    layout = NonuniformParallelLayout.from_dict(json.loads(
        Path(__file__).with_name("b7_rank13_layout.json").read_text(encoding="utf-8")
    ))

    from experiments.e2e_eval.config import MODELS
    from experiments.e2e_eval.config import layout as initial_layout

    expected_source = initial_layout(MODELS["8b"], 32)

    def replay(source, failed, args, param_schema, budget_ms):
        if (failed != {13} or source.to_dict() != expected_source
                or args.micro_batch_size != 1):
            raise ValueError("B7 replay source/fault differs from the archived fixture")
        print(json.dumps(dict(event="diagnostic_layout_pin", target=layout.to_dict())), flush=True)
        return RecoveryDecision(RecoveryAction.RECONFIGURE, source, layout, failed, (), "B7 pinned B2 fixture")

    engine._planner_decision = replay
