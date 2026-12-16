import pytest

from cogos.workspace import AttentionScheduler, GlobalWorkspace, PeriodicTask


def test_workspace_capacity_evicts_lowest_priority():
    ws = GlobalWorkspace(capacity=3)
    assert ws.write("goal", "g", priority=0.9, now=0)
    assert ws.write("focus", "f", priority=0.8, now=1)
    assert ws.write("body", "b", priority=0.5, now=2)
    # a more important item evicts the weakest resident (body)
    assert ws.write("event", "e", priority=0.7, now=3)
    assert len(ws) == 3
    assert "body" not in ws and "event" in ws
    # an item less important than every resident is rejected, no thrash
    assert not ws.write("noise", "n", priority=0.1, now=4)
    assert ws.stats["rejected"] == 1
    assert ws.focus(now=4).key == "goal"


def test_workspace_ttl_expiry_and_replace():
    ws = GlobalWorkspace(capacity=2)
    ws.write("a", 1, priority=0.5, now=0, ttl=10)
    ws.write("b", 2, priority=0.4, now=0)
    assert ws.read("a", now=5) == 1
    assert ws.read("a", now=10) is None  # expired
    ws.write("a", 3, priority=0.5, now=20, ttl=100)
    assert ws.read("a", now=21) == 3
    assert len(ws) == 2


def test_edf_schedulable_set_has_no_misses():
    tasks = [PeriodicTask("sense", 1, 4), PeriodicTask("think", 2, 8), PeriodicTask("learn", 1, 16)]
    sched = AttentionScheduler(tasks)
    assert sched.utilization == pytest.approx(1 / 4 + 2 / 8 + 1 / 16)
    assert sched.is_schedulable()
    res = sched.simulate(horizon=1600)
    assert res.deadline_misses == 0
    assert res.jobs_completed == res.jobs_released


def test_edf_overloaded_set_misses_deadlines():
    tasks = [PeriodicTask("a", 3, 4), PeriodicTask("b", 3, 4)]
    sched = AttentionScheduler(tasks)
    assert sched.utilization == pytest.approx(1.5)
    assert not sched.is_schedulable()
    res = sched.simulate(horizon=200)
    assert res.deadline_misses > 0


def test_periodic_task_rejects_impossible_demand():
    with pytest.raises(ValueError):
        PeriodicTask("bad", cost=5, period=3)