import pytest

from cogos.events import EventPacket
from cogos.gate import GateConfig, RegistrationGate, bootstrap_approval, build_proposal
from cogos.kernel import CognitiveKernel, InterruptStack, SafetyEnvelope
from cogos.router import Candidate, RouterPolicy
from cogos.skill import EvalCase, SkillArtifact, SkillRegistry


def test_interrupt_stack_preserves_and_resumes_intent():
    st = InterruptStack()
    assert st.raise_goal("巡线", 1.0) is None
    prev = st.raise_goal("救火", 2.0, reason="alarm")
    assert prev.goal == "巡线" and st.current.goal == "救火" and st.depth() == 1
    done = st.finish()
    assert done.goal == "救火" and st.current is None
    resumed = st.resume()
    assert resumed.goal == "巡线" and st.depth() == 0


def test_kernel_ingests_events_into_bounded_workspace():
    k = CognitiveKernel()
    for i in range(20):
        k.advance(1.0)
        pkt = EventPacket(ts=k.clock, source="cam", kind="anomaly", surprise=2.0 + i, confidence=0.5)
        k.ingest_event(pkt)
    # one "recent_event" key gets replaced each time; workspace never exceeds capacity
    assert len(k.workspace) <= 7
    snap = k.workspace.snapshot(now=k.clock)
    ev = [s for s in snap if s.key == "recent_event"]
    assert len(ev) == 1 and ev[0].content["surprise"] == 21.0


def test_kernel_s0_veto_falls_back_to_next_skill():
    k = CognitiveKernel(
        policy=RouterPolicy(risk_limit=0.1, irreversible_risk_limit=0.02),
        safety=SafetyEnvelope(max_risk=0.8, max_irreversible_risk=0.01),
    )
    cands = [
        Candidate("unlock", p_success=0.99, value=2.0, risk=0.015, irreversible=True, cost=0.0),
        Candidate("read", p_success=0.9, value=1.0, risk=0.01, cost=0.1),
    ]
    d = k.decide(cands)
    assert d.action == "execute" and d.skill == "read"
    assert any(r["reason"].startswith("s0_veto") for r in d.rejected)
    assert any(e.kind == "s0_veto" for e in k.ledger.entries)
    assert k.ledger.verify()


def test_kernel_admit_requires_gate_and_logs():
    def base_h(x, p):
        return "ok" if x < 3 else "bad"

    def cand_h(x, p):
        return "ok" if x < 8 else "bad"

    base = SkillArtifact("s", "1", hidden_eval=[EvalCase(i, "ok") for i in range(10)], handler=base_h).sign("k")
    cand = SkillArtifact("s", "2", hidden_eval=[EvalCase(i, "ok") for i in range(10)], handler=cand_h).sign("k")

    k = CognitiveKernel(gate=RegistrationGate(GateConfig(min_hidden_cases=4, min_shadow_trials=20)))
    k.registry.register(base, bootstrap_approval(base))
    hidden = cand.hidden_eval
    regression = [EvalCase(i, "ok") for i in range(10)]
    proposal = build_proposal(cand, base, hidden, regression,
                              shadow_candidate=(25, 30), shadow_baseline=(18, 30),
                              safety_cases=[EvalCase(0, "ok")])
    # the real handler returns "ok" for safety case input 0, so zero violations
    decision = k.admit_skill(cand, proposal)
    assert decision.approved
    assert k.registry.active("s").version == "2"
    kinds = [e.kind for e in k.ledger.entries]
    assert "gate_decision" in kinds and "skill_registered" in kinds
    assert k.ledger.verify()

    # a rejected candidate is never registered
    bad = SkillArtifact("s", "3", hidden_eval=[EvalCase(i, "ok") for i in range(10)], handler=base_h).sign("k")
    prop2 = build_proposal(bad, k.registry.get("s", "1"), hidden, regression,
                           shadow_candidate=(5, 30), shadow_baseline=(18, 30),
                           safety_cases=[EvalCase(0, "ok")])
    d2 = k.admit_skill(bad, prop2)
    assert not d2.approved and k.registry.active("s").version == "2"

    # rollback
    assert k.rollback_skill("s", reason="post-deploy regression")
    assert k.registry.active("s") is None
    assert k.ledger.verify()


def test_kernel_clock_units_and_day_helper():
    k = CognitiveKernel()
    k.advance(86400.0)
    assert k.day() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        k.advance(-1.0)
