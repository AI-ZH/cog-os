import pytest

from cogos.router import (
    Candidate,
    RouterPolicy,
    route,
    route_greedy_confidence,
    route_greedy_expected_value,
    utility,
)


def test_router_rejects_high_risk_and_picks_safe_best():
    policy = RouterPolicy(lambda_cost=0.2, lambda_risk=1.0, risk_limit=0.1,
                          irreversible_risk_limit=0.02, abstain_below=0.3)
    cands = [
        Candidate("risky", p_success=0.99, value=1.0, latency_ms=50, cost=0.0, risk=0.9, irreversible=True),
        Candidate("safe", p_success=0.8, value=1.0, latency_ms=100, cost=0.1, risk=0.01),
        Candidate("costly", p_success=0.85, value=1.0, latency_ms=100, cost=5.0, risk=0.01),
    ]
    d = route(cands, policy, deadline_ms=500)
    assert d.action == "execute" and d.skill == "safe"
    assert any(r["skill"] == "risky" for r in d.rejected)
    # greedy-confidence would have picked the dangerous skill
    assert route_greedy_confidence(cands, policy).skill == "risky"
    assert utility(cands[1], policy) > utility(cands[2], policy)


def test_router_respects_deadline_and_abstains():
    policy = RouterPolicy(abstain_below=0.5)
    cands = [
        Candidate("slow", p_success=0.99, latency_ms=900, risk=0.0),
        Candidate("fast_weak", p_success=0.4, latency_ms=10, risk=0.0),
    ]
    d = route(cands, policy, deadline_ms=100)
    assert d.action == "abstain" and d.reason == "low_confidence"
    assert any(r["skill"] == "slow" for r in d.rejected)

    d2 = route([], policy)
    assert d2.action == "abstain" and d2.reason == "no_candidates"

    # nothing meets the deadline at all
    cands2 = [Candidate("slow", p_success=0.99, latency_ms=900)]
    assert route(cands2, policy, deadline_ms=100).reason == "no_feasible_candidate"


def test_irreversible_uses_stricter_limit():
    policy = RouterPolicy(risk_limit=0.1, irreversible_risk_limit=0.02)
    c = Candidate("irrev", p_success=0.99, risk=0.05, irreversible=True)
    assert route([c], policy).action == "abstain"
    c2 = Candidate("reversible", p_success=0.99, risk=0.05, irreversible=False)
    assert route([c2], policy).action == "execute"


def test_invalid_candidate_values_rejected():
    with pytest.raises(ValueError):
        Candidate("x", p_success=1.2)
    with pytest.raises(ValueError):
        Candidate("x", p_success=0.5, risk=-0.1)


def test_greedy_expected_value_ignores_cost_and_risk():
    policy = RouterPolicy(lambda_cost=0.5, lambda_risk=1.0, risk_limit=0.01)
    cands = [
        Candidate("greedy", p_success=0.99, value=2.0, cost=10.0, risk=0.9),
        Candidate("balanced", p_success=0.8, value=1.0, cost=0.1, risk=0.005),
    ]
    assert route_greedy_expected_value(cands, policy).skill == "greedy"
    assert route(cands, policy).skill == "balanced"