import random

import numpy as np
import pytest

from cogos.curriculum import (
    LearningOption,
    attribute_failures,
    options_from_failures,
    plan_budget,
    total_gain,
)
from cogos.dream import DreamGateConfig, LinearWorldModelEnsemble, gate_rollouts


def test_dream_gate_requires_low_uncertainty_and_high_verifier_score():
    cfg = DreamGateConfig(eps_var=0.05, eps_verifier=0.6)
    assert cfg.accept(0.01, 0.9)
    assert not cfg.accept(0.2, 0.9)     # world model disagrees: don't trust the dream
    assert not cfg.accept(0.01, 0.4)    # verifier unconvinced
    assert gate_rollouts([0.01, 0.2, 0.01], [0.9, 0.9, 0.1], cfg) == [True, False, False]


def test_world_model_ensemble_std_is_small_on_learned_dynamics():
    rng = np.random.default_rng(0)
    n = 300
    S = rng.normal(size=(n, 2))
    A = rng.normal(size=(n, 1))
    S_next = S @ np.array([[0.9, 0.1], [-0.1, 0.9]]) + A * np.array([[1.0, 0.0]]) + rng.normal(0, 0.01, size=(n, 2))
    ens = LinearWorldModelEnsemble(2, 1, n_models=5, lam=1e-2, seed=0).fit(S, A, S_next)
    mean, std = ens.predict(S[0], A[0])
    assert mean.shape == (2,)
    assert np.linalg.norm(mean - S_next[0]) < 0.1
    assert std < 0.1
    # far outside the training distribution the ensemble should disagree more
    _, std_far = ens.predict(np.array([50.0, 50.0]), np.array([50.0]))
    assert std_far > std


def test_curriculum_marginal_rule_beats_uniform_and_random():
    opts = [
        LearningOption("fast_cheap", potential=0.5, tau=5.0, cost_per_sample=1.0),
        LearningOption("slow_expensive", potential=0.9, tau=400.0, cost_per_sample=4.0),
        LearningOption("medium", potential=0.4, tau=30.0, cost_per_sample=2.0),
    ]
    budget = 200
    marginal = plan_budget(opts, budget, rule="marginal")
    uniform = plan_budget(opts, budget, rule="uniform")
    rand = plan_budget(opts, budget, rule="random", seed=3)
    g_m, g_u, g_r = total_gain(opts, marginal), total_gain(opts, uniform), total_gain(opts, rand)
    assert g_m >= g_u and g_m >= g_r
    # the marginal rule stops pouring samples into a saturated skill (tau=5) ...
    assert marginal["fast_cheap"] < uniform["fast_cheap"]
    # ... yet still saturates it, and spends the savings on the others
    assert opts[0].gain(marginal["fast_cheap"]) > 0.45
    assert g_m > g_u


def test_curriculum_respects_risk_and_budget():
    opts = [
        LearningOption("risky", potential=10.0, tau=1.0, cost_per_sample=1.0, risk=0.9),
        LearningOption("safe", potential=0.5, tau=10.0, cost_per_sample=1.0, risk=0.01),
    ]
    alloc = plan_budget(opts, budget=50, max_risk=0.1, rule="marginal")
    assert alloc.get("risky", 0) == 0 and alloc["safe"] == 50


def test_failure_attribution_and_option_creation():
    failures = [
        {"primitive": "grasp"}, {"primitive": "grasp"}, {"primitive": "grasp"},
        {"primitive": "navigate"}, {"primitive": "navigate"}, {"primitive": "speak"},
    ]
    attributed = attribute_failures(failures, top=2)
    assert attributed == [("grasp", 3), ("navigate", 2)]
    opts = options_from_failures(attributed, tau=10.0)
    assert len(opts) == 2 and opts[0].skill == "grasp"
    assert pytest.approx(sum(o.potential for o in opts)) == 1.0


def test_optimal_allocation_dominates_greedy_and_is_feasible():
    from cogos.curriculum import optimal_allocation

    opts = [
        LearningOption("fast_cheap", potential=0.5, tau=5.0, cost_per_sample=1.0),
        LearningOption("slow_expensive", potential=0.9, tau=400.0, cost_per_sample=4.0),
        LearningOption("medium", potential=0.4, tau=30.0, cost_per_sample=2.0),
    ]
    budget = 60
    greedy_alloc = plan_budget(opts, budget, rule="marginal")
    greedy_gain = total_gain(opts, greedy_alloc)
    opt_gain, opt_alloc = optimal_allocation(opts, budget)
    assert opt_gain >= greedy_gain - 1e-9
    costs = {o.skill: o.cost_per_sample for o in opts}
    used = sum(costs[k] * n for k, n in opt_alloc.items())
    assert used <= budget + 1e-9
    assert opt_gain == pytest.approx(total_gain(opts, opt_alloc))
