import pytest

from cogos.gate import (
    GateConfig,
    GateProposal,
    RegistrationGate,
    bootstrap_approval,
    build_proposal,
    mcnemar_one_sided,
    two_proportion_z_test,
)
from cogos.skill import EvalCase, SkillArtifact


def test_mcnemar_exact_known_values():
    cand = [True] * 6 + [False] * 2
    base = [False] * 6 + [False] * 2
    p, b, c = mcnemar_one_sided(cand, base)
    assert (b, c) == (6, 0)
    assert p == pytest.approx(1 / 64)
    p2, b2, c2 = mcnemar_one_sided([True, False], [False, True])
    assert (b2, c2) == (1, 1) and p2 == pytest.approx(0.75)


def test_two_proportion_z_significant_gain():
    p, z = two_proportion_z_test(27, 30, 20, 30)
    assert z > 2.0 and p < 0.05


def _proposal(**overrides):
    d = dict(
        artifact_name="meter", artifact_version="2", artifact_hash="a" * 64,
        hidden_candidate=[True] * 10,
        hidden_baseline=[True] * 5 + [False] * 5,
        regression_candidate=[True] * 19 + [False],
        regression_baseline=[True] * 19 + [False],
        safety_violations=0, safety_total=5,
        shadow_candidate_successes=27, shadow_candidate_trials=30,
        shadow_baseline_successes=20, shadow_baseline_trials=30,
    )
    d.update(overrides)
    return GateProposal(**d)


def test_good_candidate_passes_all_four():
    gate = RegistrationGate(GateConfig(alpha=0.05, min_hidden_cases=8, min_shadow_trials=20))
    decision = gate.evaluate(_proposal())
    assert decision.approved
    assert all(c.passed for c in decision.checks.values())


def test_any_failed_condition_rejects():
    gate = RegistrationGate(GateConfig(alpha=0.05, min_hidden_cases=8, min_shadow_trials=20))
    assert not gate.evaluate(_proposal(safety_violations=1)).approved
    assert "zero_safety" in gate.evaluate(_proposal(safety_violations=1)).reasons[0]
    # old-task regression larger than epsilon
    reg_c = [True] * 15 + [False] * 5
    d = gate.evaluate(_proposal(regression_candidate=reg_c))
    assert not d.approved and not d.checks["no_regression"].passed
    # no hidden improvement
    d = gate.evaluate(_proposal(hidden_candidate=[True] * 5 + [False] * 5))
    assert not d.approved and not d.checks["hidden_improved"].passed
    # too few hidden cases
    d = gate.evaluate(_proposal(hidden_candidate=[True] * 4, hidden_baseline=[False] * 4))
    assert not d.approved and not d.checks["hidden_improved"].passed
    # shadow not significant
    d = gate.evaluate(_proposal(shadow_candidate_successes=21, shadow_baseline_successes=20))
    assert not d.approved and not d.checks["shadow_wins"].passed


def test_build_proposal_executes_artifacts_for_real():
    def handler_a(x, params):
        return "ok" if x in (0, 1, 2) else "bad"

    def handler_b(x, params):
        return "ok" if x in range(8) else "bad"

    base = SkillArtifact("s", "1", handler=handler_a).sign("k")
    cand = SkillArtifact("s", "2", handler=handler_b).sign("k")
    hidden = [EvalCase(i, "ok") for i in range(10)]
    reg = [EvalCase(i, "ok") for i in range(3)]
    proposal = build_proposal(cand, base, hidden, reg, shadow_candidate=(25, 30), shadow_baseline=(18, 30),
                              safety_cases=[EvalCase(0, "ok")])
    assert proposal.hidden_candidate == [True] * 8 + [False] * 2
    assert proposal.hidden_baseline == [True] * 3 + [False] * 7
    assert proposal.artifact_hash == cand.content_hash()
    decision = RegistrationGate(GateConfig(min_hidden_cases=4, min_shadow_trials=20)).evaluate(proposal)
    assert decision.approved


def test_bootstrap_approval_hash_matches():
    art = SkillArtifact("s", "1").sign("k")
    a = bootstrap_approval(art)
    assert a.approved and a.artifact_hash == art.content_hash()


from cogos.gate import mcnemar_one_sided_counts


def test_mcnemar_counts_exact_and_large_n_no_overflow():
    assert mcnemar_one_sided_counts(6, 0) == pytest.approx(1 / 64)
    assert mcnemar_one_sided_counts(0, 0) == 1.0
    # n = 1500 discordant pairs: must not raise OverflowError on float(2**n)
    p = mcnemar_one_sided_counts(1200, 300)
    assert 0.0 < p < 1e-30
    with pytest.raises(ValueError):
        mcnemar_one_sided_counts(-1, 3)


def test_gate_input_validation():
    gate = RegistrationGate(GateConfig(alpha=0.05, min_hidden_cases=8, min_shadow_trials=20))
    with pytest.raises(ValueError):
        gate.evaluate(_proposal(shadow_candidate_successes=31))
    with pytest.raises(ValueError):
        gate.evaluate(_proposal(shadow_baseline_successes=-1))
    with pytest.raises(ValueError):
        gate.evaluate(_proposal(safety_violations=6, safety_total=5))
    with pytest.raises(ValueError):
        two_proportion_z_test(5, 4, 1, 2)
