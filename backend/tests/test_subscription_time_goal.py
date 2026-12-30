from experiments.subscription_time_goal import (
    finalization_guidance,
    time_accounting,
    time_goal,
)


def test_goal_early_finish_and_overtime_do_not_become_abort():
    start='2026-10-22T00:00:00+00:00'
    assert time_goal(start)=='2026-10-22T00:30:00+00:00'
    assert finalization_guidance(start,now='2026-10-22T00:24:59+00:00') is None
    assert 'never invent' in finalization_guidance(
        start, now='2026-10-22T00:25:00+00:00'
    )
    for finish, extra in [
        ('2026-10-22T00:29:00+00:00', 0),
        ('2026-10-22T00:42:00+00:00', 720),
    ]:
        receipt=time_accounting(start,finish)
        assert receipt['overtime_seconds']==extra
        assert receipt['target_exceeded']==bool(extra)
        assert receipt['abort_at_target'] is False
