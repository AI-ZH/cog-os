"""T7 — Autonomous curriculum: marginal-gain-per-cost budget allocation.

Six candidate learning options with different saturating learning curves
(gain G, horizon tau, per-sample cost, risk).  We allocate a fixed learning
budget with four rules and measure the total success-rate gain achieved:

* marginal : argmax  E[Delta SR | next sample] / cost   s.t. risk <= r_max   (CogOS)
* progress : argmax  marginal gain, ignoring cost
* uniform  : equal split across admissible skills
* random   : random admissible choice (averaged over 25 seeds)

Run:  python experiments/exp_curriculum.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cogos.curriculum import LearningOption, optimal_allocation, plan_budget, total_gain  # noqa: E402
from experiments._common import format_table, save_figure, save_json  # noqa: E402

OPTIONS = [
    LearningOption("visual_ocr", potential=0.55, tau=12.0, cost_per_sample=1.0, risk=0.01),
    LearningOption("speech_asr", potential=0.45, tau=25.0, cost_per_sample=1.5, risk=0.01),
    LearningOption("grasp_tuning", potential=0.70, tau=10.0, cost_per_sample=3.0, risk=0.03),
    LearningOption("translation", potential=0.35, tau=60.0, cost_per_sample=1.2, risk=0.01),
    LearningOption("video_gen", potential=0.80, tau=90.0, cost_per_sample=6.0, risk=0.05),
    LearningOption("steam_valve", potential=0.95, tau=8.0, cost_per_sample=1.0, risk=0.60),  # inadmissible
]
BUDGETS = [40, 80, 160, 320]
MAX_RISK = 0.10
RULES = ["marginal", "progress", "uniform", "random"]


def main() -> dict:
    results = {}
    rows = []
    for budget in BUDGETS:
        per_rule = {}
        for rule in RULES:
            if rule == "random":
                gains = [total_gain(OPTIONS, plan_budget(OPTIONS, budget, max_risk=MAX_RISK,
                                                         rule="random", seed=s)) for s in range(25)]
                per_rule[rule] = {"mean": float(np.mean(gains)), "std": float(np.std(gains))}
            else:
                alloc = plan_budget(OPTIONS, budget, max_risk=MAX_RISK, rule=rule)
                per_rule[rule] = {"mean": total_gain(OPTIONS, alloc), "std": 0.0, "allocation": alloc}
        opt_gain, opt_alloc = optimal_allocation(OPTIONS, budget, max_risk=MAX_RISK)
        per_rule["optimal_exact"] = {"mean": opt_gain, "allocation": opt_alloc}
        per_rule["marginal_gap_to_optimal"] = opt_gain - per_rule["marginal"]["mean"]
        results[str(budget)] = per_rule
        rows.append((budget,
                     f"{per_rule['marginal']['mean']:.3f}",
                     f"{per_rule['progress']['mean']:.3f}",
                     f"{per_rule['uniform']['mean']:.3f}",
                     f"{per_rule['random']['mean']:.3f} ± {per_rule['random']['std']:.3f}",
                     f"{opt_gain:.3f}",
                     f"{per_rule['marginal_gap_to_optimal']:.4f}"))

    # verify the risky skill never gets budget under the constraint
    alloc = plan_budget(OPTIONS, 320, max_risk=MAX_RISK, rule="marginal")
    risky_alloc = alloc.get("steam_valve", 0)

    result = {"params": {"BUDGETS": BUDGETS, "MAX_RISK": MAX_RISK},
              "options": [o.__dict__ for o in OPTIONS],
              "results_by_budget": results, "risky_skill_samples": risky_alloc,
              "example_allocation_budget_320": alloc}
    save_json("curriculum", result)
    print(format_table(["budget", "marginal (ours)", "progress", "uniform", "random", "optimal_exact", "ours-gap"], rows))
    print("risky skill allocated samples under r_max=0.10:", risky_alloc)
    print("marginal allocation @320:", alloc)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.8, 4.0))
        for rule in RULES:
            ax.plot(BUDGETS, [results[str(b)][rule]["mean"] for b in BUDGETS], marker="o", label=rule)
        ax.set_xlabel("learning budget (cost units)")
        ax.set_ylabel("total success-rate gain")
        ax.set_title("Curriculum allocation: gain per budget")
        ax.legend(fontsize=8)
        fig.tight_layout()
        save_figure(fig, "curriculum.png")
        plt.close(fig)
    except Exception as exc:  # pragma: no cover
        print("figure skipped:", exc)
    return result


if __name__ == "__main__":
    main()