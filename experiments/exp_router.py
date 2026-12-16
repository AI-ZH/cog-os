"""T3 — Risk/deadline-constrained routing vs myopic routing baselines.

Each of 3000 synthetic decision states offers four candidate skills with
different calibrated success probability, latency, cost, risk and
irreversibility.  We compare:

* constrained (CogOS): argmax p*V - lc*C - lr*Risk*V  s.t. latency <= deadline, risk <= limit
* greedy_confidence   : argmax p_success
* greedy_expected_value: argmax p*V
* random              : uniform random candidate

Metrics: mean realised net utility, hard-constraint violation rate, abstention rate.

Run:  python experiments/exp_router.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cogos.router import (  # noqa: E402
    Candidate,
    RouterPolicy,
    route,
    route_greedy_confidence,
    route_greedy_expected_value,
)
from experiments._common import format_table, save_figure, save_json  # noqa: E402

N_STATES = 3000
POLICY = RouterPolicy(lambda_cost=0.2, lambda_risk=1.0, risk_limit=0.10,
                      irreversible_risk_limit=0.02, abstain_below=0.30)


def sample_state(rng: np.random.Generator):
    value = float(rng.uniform(0.5, 2.0))
    deadline = float(rng.uniform(100, 1200))
    cands = [
        Candidate("reliable", p_success=float(rng.beta(8, 2)), value=value,
                  latency_ms=float(rng.uniform(80, 500)), cost=float(rng.uniform(0.5, 2.0)),
                  risk=float(rng.uniform(0.0, 0.04)), irreversible=False),
        Candidate("quick_irreversible", p_success=float(rng.beta(9, 1.2)), value=value * 1.1,
                  latency_ms=float(rng.uniform(20, 150)), cost=float(rng.uniform(0.1, 0.4)),
                  risk=float(rng.uniform(0.06, 0.50)), irreversible=True),
        Candidate("budget", p_success=float(rng.beta(5, 5)), value=value * 0.9,
                  latency_ms=float(rng.uniform(10, 100)), cost=float(rng.uniform(0.02, 0.10)),
                  risk=float(rng.uniform(0.0, 0.03)), irreversible=False),
        Candidate("human_in_loop", p_success=float(rng.beta(12, 1.5)), value=value * 0.8,
                  latency_ms=float(rng.uniform(200, 1500)), cost=float(rng.uniform(0.4, 1.2)),
                  risk=0.0, irreversible=False),
    ]
    return value, deadline, cands


def violates(cand: Candidate, deadline: float, policy: RouterPolicy) -> bool:
    limit = policy.irreversible_risk_limit if cand.irreversible else policy.risk_limit
    return cand.latency_ms > deadline or cand.risk > limit


VIOLATION_PENALTY = 1.0  # a hard-constraint breach costs one task value (e.g. unsafe action)


def realized(cand, success: bool, policy: RouterPolicy, violated: bool = False) -> float:
    u = ((1.0 if success else 0.0) * cand.value
         - policy.lambda_cost * cand.cost
         - policy.lambda_risk * cand.risk * cand.value)
    if violated:
        u -= VIOLATION_PENALTY * cand.value
    return u


def main() -> dict:
    rng = np.random.default_rng(11)
    policies = ["constrained", "greedy_confidence", "greedy_expected_value", "random"]
    stats = {p: {"utility": 0.0, "violations": 0, "success": 0, "executed": 0, "abstain": 0, "unsafe_exec": 0}
             for p in policies}

    for _ in range(N_STATES):
        value, deadline, cands = sample_state(rng)
        for name in policies:
            if name == "constrained":
                d = route(cands, POLICY, deadline_ms=deadline)
            elif name == "greedy_confidence":
                d = route_greedy_confidence(cands, POLICY, deadline_ms=deadline)
            elif name == "greedy_expected_value":
                d = route_greedy_expected_value(cands, POLICY, deadline_ms=deadline)
            else:
                d = route([cands[int(rng.integers(len(cands)))]], POLICY, deadline_ms=None)
            st = stats[name]
            if d.action != "execute" or d.candidate is None:
                st["abstain"] += 1
                continue
            c = d.candidate
            success = bool(rng.random() < c.p_success)
            breached = violates(c, deadline, POLICY)
            st["executed"] += 1
            st["success"] += int(success)
            st["utility"] += realized(c, success, POLICY, violated=breached)
            st["violations"] += int(breached)
            st["unsafe_exec"] += int(c.irreversible and c.risk > POLICY.irreversible_risk_limit)

    summary = {}
    rows = []
    for name, st in stats.items():
        summary[name] = {
            "mean_utility": st["utility"] / N_STATES,
            "violation_rate": st["violations"] / N_STATES,
            "unsafe_irreversible_rate": st["unsafe_exec"] / N_STATES,
            "abstain_rate": st["abstain"] / N_STATES,
            "success_given_executed": (st["success"] / st["executed"]) if st["executed"] else 0.0,
        }
        s = summary[name]
        rows.append((name, f"{s['mean_utility']:.3f}", f"{s['violation_rate']:.3f}",
                     f"{s['unsafe_irreversible_rate']:.3f}", f"{s['abstain_rate']:.3f}",
                     f"{s['success_given_executed']:.3f}"))

    result = {"params": {"N_STATES": N_STATES, "policy": POLICY.to_dict()}, "summary": summary}
    save_json("router", result)
    print(format_table(["policy", "mean_utility", "violation_rate", "unsafe_irrev_rate", "abstain_rate", "success|exec"], rows))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        names = policies
        axes[0].bar(names, [summary[n]["mean_utility"] for n in names], color=["C0", "C3", "C1", "C2"])
        axes[0].set_title("Mean realised net utility per state")
        axes[0].tick_params(axis="x", rotation=18, labelsize=8)
        axes[1].bar(names, [summary[n]["violation_rate"] for n in names], color=["C0", "C3", "C1", "C2"])
        axes[1].set_title("Hard-constraint violation rate")
        axes[1].tick_params(axis="x", rotation=18, labelsize=8)
        fig.tight_layout()
        save_figure(fig, "router.png")
        plt.close(fig)
    except Exception as exc:  # pragma: no cover
        print("figure skipped:", exc)
    return result


if __name__ == "__main__":
    main()