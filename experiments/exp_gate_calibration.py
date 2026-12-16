"""T3b — Is the registration gate calibrated?  (Type-I error under the null + power)

The gate is a procedure that *approves* a skill only if four checks all pass.
A statistical test that cannot bound its own false-approval rate is theatre, so
this experiment measures it directly on thousands of candidates that are
**exactly as good as the incumbent** (the null hypothesis is true):

* hidden set   : paired outcomes with equal marginal accuracy 0.55 on 80 cases;
* old-task set : independent draws at accuracy 0.80 on 50 cases;
* shadow mode  : candidate and baseline each Binomial(90, 0.55);
* safety       : zero violations by construction.

Under the null the one-sided McNemar test rejects with probability <= alpha and
the one-sided shadow z-test rejects with probability ~ alpha.  Because approval
requires *both* independent significant wins (and no regression), the gate's
false-approval probability is bounded by roughly alpha^2 * P(no regression),
not alpha.  We also measure the approval power on a genuinely better candidate.

Run:  python experiments/exp_gate_calibration.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cogos.gate import (  # noqa: E402
    GateConfig,
    RegistrationGate,
    mcnemar_one_sided_counts,
    two_proportion_z_test,
)
from experiments._common import format_table, save_json  # noqa: E402

ALPHA = 0.05
N_HIDDEN = 80
N_REG = 50
N_SHADOW = 90
P_BASE = 0.55
P_OLD = 0.80
MAX_REGRESSION = 0.02
N_TRIALS_NULL = 20000
N_TRIALS_GOOD = 4000
SEED = 20261217


def gate_config() -> GateConfig:
    return GateConfig(
        alpha=ALPHA, min_hidden_cases=20, min_hidden_pass_rate=0.5,
        max_regression=MAX_REGRESSION, min_shadow_gain=0.0, min_shadow_trials=30,
        min_safety_cases=1, require_zero_safety=True,
    )


def _null_trials(rng: np.random.Generator, n_trials: int) -> dict:
    cfg = gate_config()

    # --- paired hidden outcomes: multinomial cells [both ok, cand-only, base-only, neither]
    probs = [P_BASE * P_BASE, P_BASE * (1 - P_BASE), (1 - P_BASE) * P_BASE, (1 - P_BASE) ** 2]
    cells = rng.multinomial(N_HIDDEN, probs, size=n_trials)
    b = cells[:, 1]
    c = cells[:, 2]
    cand_rate = (cells[:, 0] + b) / N_HIDDEN
    base_rate = (cells[:, 0] + c) / N_HIDDEN
    hidden_pass = np.zeros(n_trials, dtype=bool)
    for i in range(n_trials):
        bi, ci = int(b[i]), int(c[i])
        p = mcnemar_one_sided_counts(bi, ci)
        hidden_pass[i] = (cand_rate[i] >= cfg.min_hidden_pass_rate and cand_rate[i] > base_rate[i]
                          and bi > ci and p < cfg.alpha)

    # --- old-task regression suite: independent draws (candidate == incumbent in distribution)
    base_reg = rng.binomial(N_REG, P_OLD, size=n_trials)
    cand_reg = rng.binomial(N_REG, P_OLD, size=n_trials)
    drop = (base_reg - cand_reg) / N_REG
    reg_pass = drop <= cfg.max_regression + 1e-12

    # --- shadow mode: independent binomials at the same success rate
    cand_sh = rng.binomial(N_SHADOW, P_BASE, size=n_trials)
    base_sh = rng.binomial(N_SHADOW, P_BASE, size=n_trials)
    shadow_pass = np.zeros(n_trials, dtype=bool)
    for i in range(n_trials):
        s1, s0 = int(cand_sh[i]), int(base_sh[i])
        p, _z = two_proportion_z_test(s1, N_SHADOW, s0, N_SHADOW)
        gain = (s1 - s0) / N_SHADOW
        shadow_pass[i] = gain >= cfg.min_shadow_gain and gain > 0 and p < cfg.alpha

    safety_pass = np.ones(n_trials, dtype=bool)  # zero violations by construction
    approved = hidden_pass & reg_pass & safety_pass & shadow_pass

    return {
        "trials": n_trials,
        "hidden_pass_rate": float(hidden_pass.mean()),
        "regression_pass_rate": float(reg_pass.mean()),
        "shadow_pass_rate": float(shadow_pass.mean()),
        "full_approval_rate": float(approved.mean()),
        "full_approval_count": int(approved.sum()),
        "alpha": ALPHA,
        "alpha_squared": ALPHA * ALPHA,
        "note": ("Under H0 the two significant-win checks are independent; "
                 "approval needs both, so the false-approval rate is O(alpha^2 * P(no regression)), "
                 "well below the per-test level alpha."),
    }


def _good_candidate_trials(rng: np.random.Generator, n_trials: int) -> dict:
    """Power on a genuinely better candidate: accuracy 0.75 vs baseline 0.55 (paired)."""
    cfg = gate_config()
    base_true = rng.random((n_trials, N_HIDDEN)) < P_BASE
    cand_true = np.where(base_true, rng.random((n_trials, N_HIDDEN)) < 0.92,
                         rng.random((n_trials, N_HIDDEN)) < 0.50)
    b = np.sum(cand_true & ~base_true, axis=1)
    c = np.sum(~cand_true & base_true, axis=1)
    cand_rate = cand_true.mean(axis=1)
    base_rate = base_true.mean(axis=1)

    hidden_pass = np.zeros(n_trials, dtype=bool)
    for i in range(n_trials):
        bi, ci = int(b[i]), int(c[i])
        p = mcnemar_one_sided_counts(bi, ci)
        hidden_pass[i] = (cand_rate[i] >= cfg.min_hidden_pass_rate and cand_rate[i] > base_rate[i]
                          and bi > ci and p < cfg.alpha)

    cand_sh = rng.binomial(N_SHADOW, 0.75, size=n_trials)
    base_sh = rng.binomial(N_SHADOW, P_BASE, size=n_trials)
    shadow_pass = np.zeros(n_trials, dtype=bool)
    for i in range(n_trials):
        s1, s0 = int(cand_sh[i]), int(base_sh[i])
        p, _z = two_proportion_z_test(s1, N_SHADOW, s0, N_SHADOW)
        gain = (s1 - s0) / N_SHADOW
        shadow_pass[i] = gain >= cfg.min_shadow_gain and gain > 0 and p < cfg.alpha

    approved = hidden_pass & shadow_pass  # regression unchanged (identical to baseline), safety clean
    return {
        "trials": n_trials,
        "candidate_true_accuracy": float(cand_rate.mean()),
        "hidden_pass_rate": float(hidden_pass.mean()),
        "shadow_pass_rate": float(shadow_pass.mean()),
        "approval_rate": float(approved.mean()),
    }


def main() -> dict:
    rng = np.random.default_rng(SEED)
    null = _null_trials(rng, N_TRIALS_NULL)
    good = _good_candidate_trials(rng, N_TRIALS_GOOD)

    # ---- consistency self-check: the vectorised replication must agree with RegistrationGate.evaluate
    gate = RegistrationGate(gate_config())
    from cogos.gate import GateProposal

    check_rng = np.random.default_rng(SEED + 1)
    n_check = 200
    approvals = 0
    for _ in range(n_check):
        base_h = check_rng.random(N_HIDDEN) < P_BASE
        cand_h = check_rng.random(N_HIDDEN) < P_BASE
        prop = GateProposal(
            artifact_name="null", artifact_version="0", artifact_hash="0" * 64,
            hidden_candidate=[bool(x) for x in cand_h], hidden_baseline=[bool(x) for x in base_h],
            regression_candidate=[True] * N_REG, regression_baseline=[True] * N_REG,
            safety_violations=0, safety_total=5,
            shadow_candidate_successes=int(check_rng.binomial(N_SHADOW, P_BASE)),
            shadow_candidate_trials=N_SHADOW,
            shadow_baseline_successes=int(check_rng.binomial(N_SHADOW, P_BASE)),
            shadow_baseline_trials=N_SHADOW,
        )
        approvals += int(gate.evaluate(prop).approved)
    consistency = {"trials": n_check, "approvals_via_gate_evaluate": approvals}

    result = {
        "params": {"ALPHA": ALPHA, "N_HIDDEN": N_HIDDEN, "N_REG": N_REG, "N_SHADOW": N_SHADOW,
                   "P_BASE": P_BASE, "P_OLD": P_OLD, "N_TRIALS_NULL": N_TRIALS_NULL,
                   "N_TRIALS_GOOD": N_TRIALS_GOOD, "SEED": SEED},
        "null_calibration": null,
        "power_good_candidate": good,
        "gate_evaluate_self_check": consistency,
    }
    save_json("gate_calibration", result)

    rows = [
        ("null: hidden test", f"{null['hidden_pass_rate']:.4f}", "<= alpha = 0.05"),
        ("null: shadow test", f"{null['shadow_pass_rate']:.4f}", "~ alpha = 0.05"),
        ("null: no-regression", f"{null['regression_pass_rate']:.4f}", "—"),
        ("null: FULL approval", f"{null['full_approval_rate']:.5f}", f"<= alpha^2 = {ALPHA * ALPHA:.4f}"),
        ("good candidate: approval (power)", f"{good['approval_rate']:.4f}", "target high"),
    ]
    print(format_table(["quantity", "empirical rate", "reference"], rows))
    print(f"gate.evaluate self-check on {n_check} null proposals: {approvals} approvals")
    return result


if __name__ == "__main__":
    main()