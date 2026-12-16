"""Cognitive kernel: ties the runtime, skill plane and ledger together.

Responsibilities are deliberately thin and explicit:

* S0  ``SafetyEnvelope``  -- hard-wired veto; cannot be learned or overridden by a model
* S2  ``decide``          -- route a task to a skill under risk / deadline constraints
* GW  ``workspace``       -- bounded attention blackboard; events and goals write slots
* GOV ``admit_skill``     -- a candidate becomes a skill only through the gate + ledger
* INT ``InterruptStack``  -- goals can be suspended by higher-priority events and resumed

Units: ``CognitiveKernel.clock`` is kept in **seconds** (the ledger timestamp
unit), while skill TTLs are expressed in **days**; use :meth:`day` for anything
that crosses into :class:`SkillRegistry` health bookkeeping.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set

from .events import EventPacket
from .gate import GateDecision, GateProposal, RegistrationGate
from .ledger import Ledger
from .router import Candidate, RouterPolicy, RoutingDecision, route
from .skill import SkillArtifact, SkillRegistry
from .workspace import GlobalWorkspace


@dataclass
class SafetyEnvelope:
    """S0 reflex: hard limits no learned component can talk its way past."""

    max_risk: float = 0.8
    max_irreversible_risk: float = 0.1
    forbidden_skills: Set[str] = field(default_factory=set)

    def veto(self, decision: RoutingDecision) -> Optional[str]:
        if decision.action != "execute" or decision.candidate is None:
            return None
        c = decision.candidate
        if c.skill in self.forbidden_skills:
            return f"skill {c.skill!r} is forbidden by S0"
        if c.risk > self.max_risk:
            return f"risk {c.risk:.3f} exceeds S0 ceiling {self.max_risk:.3f}"
        if c.irreversible and c.risk > self.max_irreversible_risk:
            return f"irreversible action risk {c.risk:.3f} exceeds {self.max_irreversible_risk:.3f}"
        return None


@dataclass
class GoalFrame:
    goal: str
    created_at: float
    reason: str = "user"


class InterruptStack:
    """Suspend / preempt / resume goals (intent maintenance across interruptions)."""

    def __init__(self) -> None:
        self.current: Optional[GoalFrame] = None
        self.suspended: List[GoalFrame] = []

    def raise_goal(self, goal: str, ts: float, reason: str = "user", preempt: bool = True) -> Optional[GoalFrame]:
        """Make ``goal`` current.  The previous goal is suspended, never lost."""
        previous = self.current
        if previous is not None:
            if not preempt:
                return previous
            self.suspended.append(previous)
        self.current = GoalFrame(goal=goal, created_at=ts, reason=reason)
        return previous

    def finish(self) -> Optional[GoalFrame]:
        """Mark the current goal complete and return it (does not auto-resume)."""
        done, self.current = self.current, None
        return done

    def resume(self) -> Optional[GoalFrame]:
        """Pop the most recently suspended goal back into ``current``."""
        if not self.suspended:
            return None
        self.current = self.suspended.pop()
        return self.current

    def depth(self) -> int:
        return len(self.suspended)


class CognitiveKernel:
    def __init__(
        self,
        registry: Optional[SkillRegistry] = None,
        workspace: Optional[GlobalWorkspace] = None,
        policy: Optional[RouterPolicy] = None,
        gate: Optional[RegistrationGate] = None,
        ledger: Optional[Ledger] = None,
        safety: Optional[SafetyEnvelope] = None,
        workspace_capacity: int = 7,
    ) -> None:
        self.registry = registry or SkillRegistry()
        self.workspace = workspace or GlobalWorkspace(capacity=workspace_capacity)
        self.policy = policy or RouterPolicy()
        self.gate = gate or RegistrationGate()
        self.ledger = ledger or Ledger()
        self.safety = safety or SafetyEnvelope()
        self.goals = InterruptStack()
        self.clock: float = 0.0
        self.failures: List[Dict[str, Any]] = []

    # ------------------------------------------------------------- helpers
    def emit(self, kind: str, payload: Dict[str, Any]) -> None:
        self.ledger.append(kind, payload, ts=self.clock)

    SECONDS_PER_DAY = 86400.0

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("time cannot move backwards")
        self.clock += float(seconds)

    def day(self) -> float:
        """Current kernel time expressed in days (for TTL / health bookkeeping)."""
        return self.clock / self.SECONDS_PER_DAY

    # ------------------------------------------------------------ perception
    def ingest_event(self, packet: EventPacket, ttl: float = 60.0) -> bool:
        """Write an event to the workspace with priority rising with surprise."""
        priority = min(1.0, 0.2 + packet.surprise / 25.0)
        kept = self.workspace.write(
            "recent_event", packet.to_dict(), priority=priority, now=self.clock, ttl=ttl
        )
        if kept:
            self.emit("event", {"source": packet.source, "kind": packet.kind, "surprise": packet.surprise})
        return kept

    # ---------------------------------------------------------------- goals
    def raise_goal(self, goal: str, reason: str = "user") -> Optional[GoalFrame]:
        previous = self.goals.raise_goal(goal, self.clock, reason=reason)
        self.workspace.write("current_goal", goal, priority=0.9, now=self.clock)
        if previous is not None:
            self.workspace.write("suspended_goal", previous.goal, priority=0.6, now=self.clock)
        self.emit("goal_raised", {"goal": goal, "reason": reason, "suspended": previous.goal if previous else None})
        return previous

    def resume_goal(self) -> Optional[str]:
        frame = self.goals.resume()
        if frame is None:
            return None
        self.workspace.write("current_goal", frame.goal, priority=0.9, now=self.clock)
        self.emit("goal_resumed", {"goal": frame.goal})
        return frame.goal

    # ------------------------------------------------------------- thinking
    def decide(
        self, candidates: Sequence[Candidate], deadline_ms: Optional[float] = None
    ) -> RoutingDecision:
        """Route + S0 veto (with fallback to the next-best skill).  Always ledgered."""
        remaining = list(candidates)
        vetoed: List[Dict[str, str]] = []
        decision = route(remaining, self.policy, deadline_ms=deadline_ms)
        while decision.action == "execute" and decision.skill is not None:
            veto = self.safety.veto(decision)
            if veto is None:
                break
            vetoed.append({"skill": decision.skill, "reason": f"s0_veto: {veto}"})
            self.emit("s0_veto", {"skill": decision.skill, "reason": veto})
            remaining = [c for c in remaining if c.skill != decision.skill]
            decision = route(remaining, self.policy, deadline_ms=deadline_ms)
        if vetoed:
            decision.rejected = decision.rejected + vetoed
            decision.reason = decision.reason if decision.action == "abstain" else decision.reason + " (after S0 veto)"

        if decision.action == "execute" and decision.skill is not None:
            self.workspace.write("subtask", decision.skill, priority=0.7, now=self.clock)
        else:
            # Metacognition: an abstention is surfaced as a pending confirmation slot.
            self.workspace.write(
                "pending_confirmation", {"reason": decision.reason, "candidates": [c.skill for c in candidates]},
                priority=0.85, now=self.clock,
            )
        self.emit("route", decision.to_dict())
        return decision

    def record_outcome(self, skill: str, success: bool, detail: Optional[str] = None) -> None:
        self.registry.record_call(skill, success)
        self.emit("outcome", {"skill": skill, "success": bool(success), "detail": detail})
        if not success:
            self.failures.append({"skill": skill, "detail": detail})

    # ----------------------------------------------------------- governance
    def admit_skill(self, artifact: SkillArtifact, proposal: GateProposal) -> GateDecision:
        """Gate the candidate; register only on approval; log everything."""
        if proposal.artifact_hash != artifact.content_hash():
            raise ValueError("proposal was built for a different artifact content hash")
        decision = self.gate.evaluate(proposal, now=self.clock)
        self.emit("gate_decision", decision.to_dict())
        if decision.approved:
            # Expired artifacts must not be (re)admitted at the time of the decision.
            self.registry.register(artifact, decision, day=self.day())
            self.emit("skill_registered", {
                "name": artifact.name, "version": artifact.version,
                "content_hash": artifact.content_hash(),
            })
        return decision

    def rollback_skill(self, name: str, reason: str = "regression") -> bool:
        ok = self.registry.retire(name, reason=reason, day=self.day())
        if ok:
            self.emit("rollback", {"name": name, "reason": reason})
        return ok