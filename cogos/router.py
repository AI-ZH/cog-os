"""Risk- and deadline-constrained skill routing.

Routing is the model-level analogue of a Mixture-of-Experts gate:

    i* = argmax_{i in S}  p_i * V - lambda_c * C_i - lambda_r * Risk_i * V
         subject to       latency_i <= T_remaining
                          Risk_i    <= r_max       (stricter for irreversible skills)

If no feasible candidate exists, or the best calibrated success probability is
below the abstention threshold, the router returns ``abstain`` -- the agent
says "I don't know / I need help" instead of executing something unsafe.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class Candidate:
    skill: str
    p_success: float          # calibrated Pr(success | state, skill)
    value: float = 1.0        # task value V gained on success
    latency_ms: float = 0.0
    cost: float = 0.0         # compute / money / energy units
    risk: float = 0.0         # 0..1 expected harm if wrong / misused
    irreversible: bool = False
    version: str = ""

    def __post_init__(self) -> None:
        if not (0.0 <= self.p_success <= 1.0):
            raise ValueError(f"p_success must be in [0,1], got {self.p_success}")
        if not (0.0 <= self.risk <= 1.0):
            raise ValueError(f"risk must be in [0,1], got {self.risk}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RouterPolicy:
    lambda_cost: float = 0.2
    lambda_risk: float = 1.0
    risk_limit: float = 0.10
    irreversible_risk_limit: float = 0.02
    abstain_below: float = 0.30

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RoutingDecision:
    action: str                 # "execute" | "abstain"
    skill: Optional[str]
    candidate: Optional[Candidate]
    score: Optional[float]
    reason: str
    feasible_count: int
    rejected: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "skill": self.skill,
            "candidate": self.candidate.to_dict() if self.candidate else None,
            "score": self.score,
            "reason": self.reason,
            "feasible_count": self.feasible_count,
            "rejected": self.rejected,
        }


def utility(c: Candidate, policy: RouterPolicy) -> float:
    return (
        c.p_success * c.value
        - policy.lambda_cost * c.cost
        - policy.lambda_risk * c.risk * c.value
    )


def _feasibility(c: Candidate, policy: RouterPolicy, deadline_ms: Optional[float]) -> Optional[str]:
    """Return ``None`` if feasible, else the rejection reason."""
    if deadline_ms is not None and c.latency_ms > deadline_ms:
        return f"latency {c.latency_ms:.1f}ms > deadline {deadline_ms:.1f}ms"
    limit = policy.irreversible_risk_limit if c.irreversible else policy.risk_limit
    if c.risk > limit:
        return f"risk {c.risk:.3f} > limit {limit:.3f}" + (" (irreversible)" if c.irreversible else "")
    return None


def route(
    candidates: Sequence[Candidate],
    policy: Optional[RouterPolicy] = None,
    deadline_ms: Optional[float] = None,
) -> RoutingDecision:
    """Pick the feasible candidate with maximum constrained utility."""
    policy = policy or RouterPolicy()
    feasible: List[Candidate] = []
    rejected: List[Dict[str, str]] = []
    for c in candidates:
        why = _feasibility(c, policy, deadline_ms)
        if why is None:
            feasible.append(c)
        else:
            rejected.append({"skill": c.skill, "reason": why})

    if not feasible:
        return RoutingDecision(
            action="abstain", skill=None, candidate=None, score=None,
            reason="no_feasible_candidate" if candidates else "no_candidates",
            feasible_count=0, rejected=rejected,
        )

    best = max(feasible, key=lambda c: (utility(c, policy), c.p_success))
    if best.p_success < policy.abstain_below:
        return RoutingDecision(
            action="abstain", skill=None, candidate=best, score=utility(best, policy),
            reason="low_confidence", feasible_count=len(feasible), rejected=rejected,
        )
    return RoutingDecision(
        action="execute", skill=best.skill, candidate=best, score=utility(best, policy),
        reason="max_constrained_utility", feasible_count=len(feasible), rejected=rejected,
    )


# ---------------------------------------------------------------------------
# Baselines used by experiments/exp_router.py (deliberately myopic)
# ---------------------------------------------------------------------------
def route_greedy_confidence(
    candidates: Sequence[Candidate],
    policy: Optional[RouterPolicy] = None,
    deadline_ms: Optional[float] = None,
) -> RoutingDecision:
    """Pick argmax p_success; ignores cost, risk classes and deadlines."""
    policy = policy or RouterPolicy()
    if not candidates:
        return RoutingDecision("abstain", None, None, None, "no_candidates", 0)
    best = max(candidates, key=lambda c: c.p_success)
    if best.p_success < policy.abstain_below:
        return RoutingDecision("abstain", None, best, None, "low_confidence", len(candidates))
    return RoutingDecision("execute", best.skill, best, best.p_success, "greedy_confidence", len(candidates))


def route_greedy_expected_value(
    candidates: Sequence[Candidate],
    policy: Optional[RouterPolicy] = None,
    deadline_ms: Optional[float] = None,
) -> RoutingDecision:
    """Pick argmax p*V; ignores cost, risk classes and deadlines."""
    policy = policy or RouterPolicy()
    if not candidates:
        return RoutingDecision("abstain", None, None, None, "no_candidates", 0)
    best = max(candidates, key=lambda c: c.p_success * c.value)
    if best.p_success < policy.abstain_below:
        return RoutingDecision("abstain", None, best, None, "low_confidence", len(candidates))
    return RoutingDecision("execute", best.skill, best, best.p_success * best.value, "greedy_expected_value", len(candidates))