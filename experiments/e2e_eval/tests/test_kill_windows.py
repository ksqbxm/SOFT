"""CPU-only checks of the exact communication hooks used by the interrupt experiment."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from kill_windows import _watch


@pytest.fixture
def case():
    work = NS(is_completed=Mock(return_value=False))
    runtime = NS(metadata=NS(tp_group=(8, 9, 10, 11)), tp_group=object(),
                 process_groups=NS(boundary_groups={(32, 36): object()},
                                   sync_interval_groups=((object(),), (object(),))),
                 topology=NS(sync_interval_rank_groups=(((15, 39),), ((14, 38),))))
    dist = NS(all_reduce=Mock(return_value=work), batch_isend_irecv=Mock(return_value=[work]),
              isend=object(), irecv=object())
    return runtime, dist, Mock(), work


def arm(case, domain, target, rank):
    runtime, dist, control, _ = case
    # c10d ranks shrink after the first death, physical IDs stay stable.
    event = dict(index=2, domain=domain, target=target)
    if domain == "dp":
        event["min_nbytes"] = 20 * 1024**2
    return _watch(event, rank, runtime, dist, lambda compact=None: rank if compact is None else compact + 1, control)


@pytest.mark.parametrize("domain,target,peer", [("tp", 9, 10), ("dp", 39, 15)])
def test_async_gradient_group_only(case, domain, target, peer):
    runtime, dist, control, work = case
    tp, dp = runtime.tp_group, runtime.process_groups.sync_interval_groups[0][0]
    chosen, other = (tp, dp) if domain == "tp" else (dp, tp)
    original = dist.all_reduce
    size = 20 * 1024**2 if domain == "dp" else 3
    for rank in (target, peer):
        with arm(case, domain, target, rank):
            dist.all_reduce(NS(nbytes=size), group=chosen)
            dist.all_reduce(NS(nbytes=size), group=other, async_op=True)
            if domain == "dp":
                dist.all_reduce(NS(nbytes=20 * 1024), group=chosen, async_op=True)
                dist.all_reduce(NS(nbytes=size - 1), group=chosen, async_op=True)
            assert dist.all_reduce(NS(nbytes=size), group=chosen, async_op=True) is work
            dist.all_reduce(NS(nbytes=size + 1), group=chosen, async_op=True)
        assert dist.all_reduce is original
    members = [8, 9, 10, 11] if domain == "tp" else [15, 39]
    control.pending.assert_called_once_with(2, members, "all_reduce", 1, size, work=work)
    control.entered.assert_called_once_with(2, members, "all_reduce", 1, size)
    control.submitted.assert_called_once_with(control.entered.return_value, work, coalesced=False)
    control.miss.assert_not_called()
    assert original.call_count == (12 if domain == "dp" else 8)
    work.is_completed.assert_called_once_with()


@pytest.mark.parametrize("large", [False, True])
def test_dp_never_retargets_after_a_miss(case, large):
    runtime, dist, control, work = case
    dp = runtime.process_groups.sync_interval_groups[0][0]
    work.is_completed.return_value = True
    with arm(case, "dp", 39, 39):
        dist.all_reduce(NS(nbytes=20 * 1024), group=dp, async_op=True)
        if large:
            dist.all_reduce(NS(nbytes=680 * 1024**2), group=dp, async_op=True)
            dist.all_reduce(NS(nbytes=340 * 1024**2), group=dp, async_op=True)
    assert work.is_completed.call_count == int(large)
    control.pending.assert_not_called()
    control.miss.assert_called_once()
    assert str((680 if large else 20) * 1024**2) in control.miss.call_args.args[1]


@pytest.mark.parametrize("coalesced", [True, False])
def test_pp_duplex_matches_first_receive_with_correct_sender(case, coalesced):
    runtime, dist, control, work = case
    group = runtime.process_groups.boundary_groups[(32, 36)]
    if not coalesced:
        dist.batch_isend_irecv.return_value = [object(), work]
    for rank, peer in ((32, 36), (36, 32)):
        with arm(case, "pp", 32, rank):
            op = lambda kind, size: NS(peer=peer - 1, op=kind, group=group, tensor=NS(nbytes=size), tag=0)
            offsets = (dist.isend, dist.irecv) if rank == 32 else (dist.irecv, dist.isend)
            dist.batch_isend_irecv([op(offsets[0], 100)])
            dist.batch_isend_irecv([op(offsets[0], 100), op(offsets[1], 20)])
    control.pending.assert_called_once_with(2, [32, 36], "recv_send", 1, 20, work=work)
    control.entered.assert_called_once_with(2, [32, 36], "recv_send", 1, 20)
    control.submitted.assert_called_once_with(control.entered.return_value, work, coalesced=coalesced)


@pytest.mark.parametrize("submitted", [True, False])
def test_no_pending_work_is_miss(case, submitted):
    runtime, dist, control, work = case
    work.is_completed.return_value = True
    with arm(case, "tp", 9, 9):
        if submitted:
            dist.all_reduce(NS(nbytes=123), group=runtime.tp_group, async_op=True)
    control.miss.assert_called_once()
    control.pending.assert_not_called()


def test_wrong_target_and_transport_error_are_not_misses(case):
    runtime, dist, control, _ = case
    with pytest.raises(RuntimeError, match="not eligible"):
        with arm(case, "pp", 34, 34):
            pytest.fail("unexpected launch")
    original = dist.all_reduce
    original.side_effect = RuntimeError("device error")
    with pytest.raises(RuntimeError, match="device error"):
        with arm(case, "tp", 9, 9):
            dist.all_reduce(NS(nbytes=5), group=runtime.tp_group, async_op=True)
    assert dist.all_reduce is original
    control.pending.assert_not_called()
    control.miss.assert_not_called()
