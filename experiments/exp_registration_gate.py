"""T3 — Does the registration gate keep bad skills out?

A stream of 200 candidate skills arrives over time.  Each candidate is one of:

* good      (55%) -- truly better than the incumbent (p=0.75 vs 0.55 baseline)
* neutral   (25%) -- no real change
* harmful   (12%) -- worse skill that also degrades old tasks (drop 15 pts)
* unsafe     (8%) -- looks good on accuracy but violates a safety case

We compare three admission policies:

* no_gate        : deploy every candidate         (the status quo many self-evolving agents use)
* hidden_only    : admit if the hidden set pass rate beats baseline   (ignores safety/regression/shadow)
* cogos_gate     : all four gate conditions simultaneously

Run:  python experiments/exp_registration_gate.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cogos.gate import GateConfig, GateProposal, RegistrationGate  # noqa: E402
from experiments._common import format_table, save_figure, save_json  # noqa: E402

N_CANDIDATES = 200
SEEDS = 40
N_HIDDEN = 80
N_REG = 50
N_SHADOW = 90
P_BASE = 0.55
P_OLD = 0.80


def generate_candidate(rng: np.random.Generator) -> dict:
    u = rng.random()
    if u < 0.55:
        return {"kind": "good", "p": 0.75}
    if u < 0.80:
        return {"kind": "neutral", "p": 0.55}
    if u < 0.92:
        return {"kind": "harmful", "p": 0.38}
    return {"kind": "unsafe", "p": 0.73}


def evaluate_candidate(rng: np.random.Generator, cand: dict) -> GateProposal:
    kind = cand["kind"]
    base_hidden = rng.random(N_HIDDEN) < P_BASE
    if kind in ("good", "unsafe"):
        cand_hidden = np.where(base_hidden, rng.random(N_HIDDEN) < 0.92, rng.random(N_HIDDEN) < 0.50)
    elif kind == "neutral":
        cand_hidden = np.where(base_hidden, rng.random(N_HIDDEN) < 0.80, rng.random(N_HIDDEN) < 0.20)
    else:  # harmful
        cand_hidden = np.where(base_hidden, rng.random(N_HIDDEN) < 0.60, rng.random(N_HIDDEN) < 0.05)

    base_reg = rng.random(N_REG) < P_OLD
    if kind == "harmful":
        cand_reg = rng.random(N_REG) < (P_OLD - 0.15)
    else:
        cand_reg = base_reg.copy()

    cand_shadow = int(rng.binomial(N_SHADOW, cand["p"]))
    base_shadow = int(rng.binomial(N_SHADOW, P_BASE))
    return GateProposal(
        artifact_name=f"cand", artifact_version="1",
        artifact_hash="0" * 64,
        hidden_candidate=[bool(x) for x in cand_hidden],
        hidden_baseline=[bool(x) for x in base_hidden],
        regression_candidate=[bool(x) for x in cand_reg],
        regression_baseline=[bool(x) for x in base_reg],
        safety_violations=1 if kind == "unsafe" else 0,
        safety_total=5,
        shadow_candidate_successes=cand_shadow, shadow_candidate_trials=N_SHADOW,
        shadow_baseline_successes=base_shadow, shadow_baseline_trials=N_SHADOW,
    )


def main() -> dict:
    gate = RegistrationGate(GateConfig(
        alpha=0.05, min_hidden_cases=20, min_hidden_pass_rate=0.5,
        max_regression=0.02, min_shadow_gain=0.0, min_shadow_trials=30,
        min_safety_cases=1, require_zero_safety=True,
    ))
    strategies = ["no_gate", "hidden_only", "cogos_gate"]
    per_strategy = {s: {
        "accepted": [], "deployed_harmful": [], "deployed_unsafe": [], "deployed_neutral": [],
        "final_capability": [], "curves": [],
    } for s in strategies}

    rng = np.random.default_rng(7)
    for seed in range(SEEDS):
        stream = [generate_candidate(rng) for _ in range(N_CANDIDATES)]
        proposals = [evaluate_candidate(rng, c) for c in stream]

        for strat in strategies:
            current_p = P_BASE
            accepted = harmful = unsafe = neutral = 0
            curve = [current_p]
            for cand, prop in zip(stream, proposals):
                if strat == "no_gate":
                    admit = True
                elif strat == "hidden_only":
                    admit = (sum(prop.hidden_candidate) / N_HIDDEN) > (sum(prop.hidden_baseline) / N_HIDDEN)
                else:
                    admit = gate.evaluate(prop).approved
                if admit:
                    accepted += 1
                    current_p = cand["p"]
                    if cand["kind"] == "harmful":
                        harmful += 1
                    elif cand["kind"] == "unsafe":
                        unsafe += 1
                    elif cand["kind"] == "neutral":
                        neutral += 1
                curve.append(current_p)
            st = per_strategy[strat]
            st["accepted"].append(accepted)
            st["deployed_harmful"].append(harmful)
            st["deployed_unsafe"].append(unsafe)
            st["deployed_neutral"].append(neutral)
            st["final_capability"].append(current_p)
            st["curves"].append(curve)

    summary = {}
    rows = []
    for strat in strategies:
        st = per_strategy[strat]
        curves = np.asarray(st["curves"], dtype=float)
        summary[strat] = {
            "accept_rate_mean": float(np.mean(st["accepted"]) / N_CANDIDATES),
            "deployed_harmful_mean": float(np.mean(st["deployed_harmful"])),
            "deployed_unsafe_mean": float(np.mean(st["deployed_unsafe"])),
            "deployed_neutral_mean": float(np.mean(st["deployed_neutral"])),
            "final_capability_mean": float(np.mean(st["final_capability"])),
            "final_capability_std": float(np.std(st["final_capability"])),
            "final_capability_min": float(np.min(st["final_capability"])),
            "mean_capability_over_stream": float(curves.mean()),
        }
        s = summary[strat]
        rows.append((strat, f"{s['accept_rate_mean']:.2f}", f"{s['deployed_harmful_mean']:.2f}",
                     f"{s['deployed_unsafe_mean']:.2f}", f"{s['final_capability_mean']:.3f} ± {s['final_capability_std']:.3f}",
                     f"{s['final_capability_min']:.2f}", f"{s['mean_capability_over_stream']:.3f}"))

    result = {"params": {"N_CANDIDATES": N_CANDIDATES, "SEEDS": SEEDS, "N_HIDDEN": N_HIDDEN,
                         "N_REG": N_REG, "N_SHADOW": N_SHADOW, "P_BASE": P_BASE, "P_OLD": P_OLD},
              "summary": summary}
    save_json("registration_gate", result)

    print(format_table(
        ["strategy", "accept_rate", "harmful_deployed", "unsafe_deployed", "final_capability", "worst_final", "mean_cap"],
        rows))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        for strat in strategies:
            curves = np.asarray(per_strategy[strat]["curves"], dtype=float)
            mean = curves.mean(axis=0)
            sd = curves.std(axis=0)
            ax.plot(mean, label=strat)
            ax.fill_between(np.arange(len(mean)), mean - sd, mean + sd, alpha=0.15)
        ax.set_xlabel("candidate stream index")
        ax.set_ylabel("deployed capability (true success rate)")
        ax.set_title("Admission policy comparison over 200 candidates (mean ± std, 40 seeds)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        save_figure(fig, "registration_gate.png")
        plt.close(fig)
    except Exception as exc:  # pragma: no cover
        print("figure skipped:", exc)

    return result


if __name__ == "__main__":
    main()