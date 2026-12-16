"""Global workspace and attention scheduling.

Two ideas from the architecture (§2.2):

1. **Bounded attention.**  The workspace holds at most ``capacity`` (default 7)
   high-value slots.  Writing a new slot when full evicts the lowest-priority
   (then oldest) entry.  Bounded capacity is not a limitation to engineer
   away: it is the serial bottleneck that forces abstraction and makes hard
   real-time guarantees possible.

2. **Schedulability.**  Periodic attention demands (C_i compute per period T_i)
   are schedulable on one workspace under Earliest-Deadline-First iff
   U = sum_i C_i / T_i <= 1.  ``AttentionScheduler`` verifies this and can
   simulate EDF to count deadline misses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class WorkspaceSlot:
    key: str
    content: Any
    priority: float
    created_at: float
    ttl: Optional[float] = None
    hits: int = 0

    def expires_at(self) -> Optional[float]:
        if self.ttl is None:
            return None
        return self.created_at + self.ttl

    def is_expired(self, now: float) -> bool:
        exp = self.expires_at()
        return exp is not None and now >= exp


class GlobalWorkspace:
    """A <= capacity slot blackboard with priority eviction and TTL expiry.

    Slot categories suggested by the architecture: current goal, subtask,
    attention focus, recent event, body state, pending confirmation, expectation.
    Keys are free-form strings; callers are encouraged to use those seven.
    """

    def __init__(self, capacity: int = 7) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self._slots: Dict[str, WorkspaceSlot] = {}
        self.stats = {"writes": 0, "evictions": 0, "rejected": 0, "expiries": 0}

    # ---------------------------------------------------------------- internal
    def _purge(self, now: float) -> None:
        dead = [k for k, s in self._slots.items() if s.is_expired(now)]
        for k in dead:
            del self._slots[k]
            self.stats["expiries"] += 1

    def _evict_candidate(self, protect: str) -> Optional[WorkspaceSlot]:
        victims = [s for k, s in self._slots.items() if k != protect]
        if not victims:
            return None
        # Lowest priority first; among equals, oldest first.
        return min(victims, key=lambda s: (s.priority, s.created_at))

    # ------------------------------------------------------------------- API
    def write(
        self,
        key: str,
        content: Any,
        priority: float = 0.5,
        now: float = 0.0,
        ttl: Optional[float] = None,
    ) -> bool:
        """Write/replace a slot.  Returns False if it could not be retained.

        When the workspace is full, the lowest-priority existing slot is
        evicted.  If the incoming slot itself has lower priority than every
        resident slot, it is rejected (write returns False) instead of
        thrashing the focus.
        """
        self.stats["writes"] += 1
        self._purge(now)

        if key in self._slots:
            slot = self._slots[key]
            slot.content = content
            slot.priority = float(priority)
            slot.created_at = float(now)
            slot.ttl = ttl
            return True

        if len(self._slots) >= self.capacity:
            victim = self._evict_candidate(key)
            assert victim is not None
            if victim.priority >= priority:
                # Incoming item is the least important thing in the room.
                self.stats["rejected"] += 1
                return False
            del self._slots[victim.key]
            self.stats["evictions"] += 1

        self._slots[key] = WorkspaceSlot(
            key=key, content=content, priority=float(priority), created_at=float(now), ttl=ttl
        )
        return True

    def read(self, key: str, now: Optional[float] = None) -> Any:
        slot = self._slots.get(key)
        if slot is None:
            return None
        if now is not None and slot.is_expired(now):
            del self._slots[key]
            self.stats["expiries"] += 1
            return None
        slot.hits += 1
        return slot.content

    def remove(self, key: str) -> bool:
        return self._slots.pop(key, None) is not None

    def snapshot(self, now: Optional[float] = None) -> List[WorkspaceSlot]:
        """Return live slots, highest priority first (the current broadcast)."""
        if now is not None:
            self._purge(now)
        return sorted(self._slots.values(), key=lambda s: (-s.priority, s.created_at))

    def focus(self, now: Optional[float] = None) -> Optional[WorkspaceSlot]:
        """The one thing currently "in attention" (highest priority slot)."""
        snap = self.snapshot(now)
        return snap[0] if snap else None

    def __len__(self) -> int:
        return len(self._slots)

    def __contains__(self, key: str) -> bool:
        return key in self._slots


@dataclass
class PeriodicTask:
    """A periodic attention demand: ``cost`` units every ``period`` ticks."""

    name: str
    cost: int
    period: int

    def __post_init__(self) -> None:
        if self.cost <= 0 or self.period <= 0:
            raise ValueError("cost and period must be positive")
        if self.cost > self.period:
            raise ValueError("a task with cost > period is never schedulable")


@dataclass
class EdfResult:
    schedulable: bool
    utilization: float
    horizon: int
    jobs_released: int
    jobs_completed: int
    deadline_misses: int
    miss_names: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schedulable": self.schedulable,
            "utilization": self.utilization,
            "horizon": self.horizon,
            "jobs_released": self.jobs_released,
            "jobs_completed": self.jobs_completed,
            "deadline_misses": self.deadline_misses,
            "miss_names": self.miss_names,
        }


class AttentionScheduler:
    """EDF schedulability test and tick-level simulation for attention tasks."""

    def __init__(self, tasks: List[PeriodicTask]) -> None:
        self.tasks = list(tasks)
        names = [t.name for t in self.tasks]
        if len(names) != len(set(names)):
            raise ValueError("task names must be unique")

    @property
    def utilization(self) -> float:
        return sum(t.cost / t.period for t in self.tasks)

    def is_schedulable(self) -> bool:
        """Sufficient (and for EDF on a single processor, necessary) condition U <= 1."""
        return self.utilization <= 1.0 + 1e-12

    def simulate(self, horizon: int) -> EdfResult:
        """Preemptive EDF simulation on one processor over ``horizon`` ticks."""
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        # job = [release, deadline, remaining, name]
        jobs: List[List[Any]] = []
        released = 0
        completed = 0
        misses = 0
        miss_names: List[str] = []
        missed_ids = set()

        for t in range(horizon):
            # Release new jobs at tick t.
            for task in self.tasks:
                if t % task.period == 0:
                    jobs.append([t, t + task.period, task.cost, task.name])
                    released += 1

            # Any unfinished job whose deadline has arrived is a miss.
            for idx, job in enumerate(jobs):
                if idx not in missed_ids and job[2] > 0 and t >= job[1]:
                    misses += 1
                    missed_ids.add(idx)
                    if len(miss_names) < 10:
                        miss_names.append(f"{job[3]}@deadline{job[1]}")

            pending = [(j[1], i) for i, j in enumerate(jobs) if j[2] > 0 and i not in missed_ids]
            if not pending:
                continue
            # Earliest deadline first (tie: release order / index).
            _, chosen = min(pending)
            jobs[chosen][2] -= 1
            if jobs[chosen][2] == 0:
                completed += 1

        return EdfResult(
            schedulable=self.is_schedulable(),
            utilization=self.utilization,
            horizon=horizon,
            jobs_released=released,
            jobs_completed=completed,
            deadline_misses=misses,
            miss_names=miss_names,
        )