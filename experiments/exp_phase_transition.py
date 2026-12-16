"""T1 — Phase transition of verifier-gated offline self-evolution.

Stochastic process (filter-then-imitate, the "net drift" model discussed in the
original conversation):

    q_{t+1} = clip( q_t + eta * (2 * P_hat_t - 1), 0, 1 )

where q_t is the current quality (Pr(a fresh candidate is correct)), M
candidates are sampled per round, a k-judge verifier ensemble filters them,
and P_hat_t is the empirical precision of the accepted pool.

Theory (cogos/verifier.py):
    P_k(q) = q a^k / (q a^k + (1-q) b^k)
    q*_k   = b^k / (a^k + b^k)          (unstable fixed point / separatrix)

Run:  python experiments/exp_phase_transition.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cogos.verifier import error_given_accepted, precision_curve, threshold_quality  # noqa: E402
from experiments._common import format_table, save_figure, save_json  # noqa: E402

A, B = 0.9, 0.3
ETA = 0.05
M = 64
ROUNDS = 300
SEEDS = 40


def simulate(q0: float, a: float, b: float, k: int, eta: float, rounds: int, m: int, rng: np.random.Generator,
             policy: str = "unanimous") -> np.ndarray:
    """Return the quality trajectory of one run."""
    q = float(q0)
    traj = [q]
    for _ in range(rounds):
        correct = rng.random(m) < q
        accept_p = np.where(correct, a, b)[:, None]
        votes = rng.random((m, k)) < accept_p
        if policy == "unanimous":
            accepted = votes.all(axis=1)
        else:
            accepted = votes.sum(axis=1) >= (k // 2 + 1)
        n_acc = int(accepted.sum())
        phat = 0.5 if n_acc == 0 else float(correct[accepted].mean())
        q = float(min(1.0, max(0.0, q + eta * (2.0 * phat - 1.0))))
        traj.append(q)
    return np.asarray(traj)


def empirical_precision(q: float, a: float, b: float, k: int, rng: np.random.Generator, m: int = 40000) -> float:
    correct = rng.random(m) < q
    votes = rng.random((m, k)) < np.where(correct, a, b)[:, None]
    accepted = votes.all(axis=1)
    if accepted.sum() == 0:
        return float("nan")
    return float(correct[accepted].mean())


def run() -> dict:
    rng = np.random.default_rng(20261216)
    k_list = [1, 2, 3]
    thresholds = {k: threshold_quality(A, B, k=k) for k in k_list}

    # ---- 1. Phase diagram: final quality vs initial quality, for k = 1,2,3 ----
    q_grid = [0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.40, 0.50, 0.65]
    grid = []
    for k in k_list:
        rows = []
        for q0 in q_grid:
            finals = []
            for _ in range(SEEDS):
                traj = simulate(q0, A, B, k, ETA, ROUNDS, M, rng)
                finals.append(float(traj[-1]))
            finals_arr = np.asarray(finals)
            grew = float(np.mean(finals_arr > 0.5))
            pred_grow = q0 > thresholds[k]
            rows.append({
                "q0": q0,
                "final_mean": float(finals_arr.mean()),
                "final_std": float(finals_arr.std()),
                "grew_rate": grew,
                "theory_says_grow": bool(pred_grow),
                "matches_theory": bool((grew > 0.5) == pred_grow) if abs(q0 - thresholds[k]) > 0.03 else None,
            })
        grid.append({"k": k, "threshold": thresholds[k], "rows": rows})

    # classification accuracy over a fine grid (excluding a narrow band around q*)
    classification = {}
    for k in k_list:
        ok = total = 0
        for q0 in np.linspace(0.02, 0.7, 24):
            if abs(q0 - thresholds[k]) < 0.03:
                continue
            finals = [simulate(q0, A, B, k, ETA, ROUNDS, M, rng)[-1] for _ in range(12)]
            observed_grow = float(np.mean(np.asarray(finals) > 0.5)) > 0.5
            total += 1
            ok += int(observed_grow == (q0 > thresholds[k]))
        classification[k] = {"matched": ok, "total": total}

    # ---- 2. Theory curve vs Monte-Carlo precision + formula correction ----
    qs = [0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8]
    precision_check = []
    for q in qs:
        row = {"q": q}
        for k in k_list:
            row[f"theory_k{k}"] = precision_curve(q, A, B, k=k)
            row[f"mc_k{k}"] = empirical_precision(q, A, B, k, rng)
            # the original conversation's expression (true-accept term left un-powered):
            #   (1-q) b^k / [q (1-beta) + (1-q) b^k], with 1-beta = a
            row[f"chat_formula_error_k{k}"] = (1 - q) * B**k / (q * A + (1 - q) * B**k)
            row[f"correct_error_k{k}"] = error_given_accepted(q, A, B, k=k)
        precision_check.append(row)

    # ---- 3. No-verifier baseline: a = b  =>  threshold degenerates to 1/2 ----
    no_verifier = {}
    for q0 in [0.3, 0.7]:
        finals = [float(simulate(q0, 0.8, 0.8, 1, ETA, ROUNDS, M, rng)[-1]) for _ in range(SEEDS)]
        no_verifier[str(q0)] = {"final_mean": float(np.mean(finals)), "grew_rate": float(np.mean(np.asarray(finals) > 0.5))}

    # ---- 4. Ensemble with majority policy (for contrast) ----
    majority_thresholds = {k: threshold_quality(A, B, k=k, policy="majority") for k in k_list}

    # ---- figure ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        ax = axes[0]
        for i, item in enumerate(grid):
            xs = [r["q0"] for r in item["rows"]]
            ys = [r["final_mean"] for r in item["rows"]]
            es = [r["final_std"] for r in item["rows"]]
            ax.errorbar(xs, ys, yerr=es, marker="o", ms=3.5, capsize=2, label=f"k={item['k']}")
            ax.axvline(item["threshold"], ls="--", lw=1, alpha=0.5, color=f"C{i}")
        ax.plot([0, 0.7], [0, 0.7], color="gray", lw=0.8, ls=":")
        ax.set_xlabel("initial quality q0")
        ax.set_ylabel("final quality after 300 rounds")
        ax.set_title("Filter-then-imitate phase diagram (a=0.9, b=0.3)")
        ax.legend(fontsize=8)
        ax.set_xlim(0, 0.7)

        ax = axes[1]
        q_line = np.linspace(0.01, 0.99, 100)
        ax.plot(q_line, [precision_curve(q, A, B, k=1) for q in q_line], label="theory k=1")
        ax.plot(q_line, [precision_curve(q, A, B, k=2) for q in q_line], label="theory k=2")
        ax.plot(q_line, [precision_curve(q, A, B, k=3) for q in q_line], label="theory k=3")
        ax.scatter(qs, [r["mc_k1"] for r in precision_check], s=22, marker="x", color="C0", label="MC k=1")
        ax.scatter(qs, [r["mc_k2"] for r in precision_check], s=22, marker="x", color="C1", label="MC k=2")
        ax.scatter(qs, [r["mc_k3"] for r in precision_check], s=22, marker="x", color="C2", label="MC k=3")
        ax.axhline(0.5, color="gray", lw=0.8, ls=":")
        ax.set_xlabel("prior quality q")
        ax.set_ylabel("precision P(accepted pool)")
        ax.set_title("Ensemble precision: theory vs Monte Carlo")
        ax.legend(fontsize=7)
        fig.tight_layout()
        from experiments._common import save_figure
        save_figure(fig, "phase_transition.png")
        plt.close(fig)
    except Exception as exc:  # pragma: no cover
        print("figure skipped:", exc)

    result = {
        "params": {"a": A, "b": B, "eta": ETA, "M": M, "rounds": ROUNDS, "seeds": SEEDS},
        "thresholds_unanimous": thresholds,
        "thresholds_majority": majority_thresholds,
        "grid": grid,
        "classification": classification,
        "precision_check": precision_check,
        "no_verifier": no_verifier,
    }
    save_json("phase_transition", result)

    print("Threshold q*_k (unanimous):", {k: round(v, 4) for k, v in thresholds.items()})
    print("Threshold q*_k (majority) :", {k: round(v, 4) for k, v in majority_thresholds.items()})
    for item in grid:
        print(f"\n-- k={item['k']}  predicted q*={item['threshold']:.4f} --")
        rows = [(r["q0"], f"{r['final_mean']:.3f}", f"{r['final_std']:.3f}", f"{r['grew_rate']:.2f}",
                 r["theory_says_grow"], r["matches_theory"]) for r in item["rows"]]
        print(format_table(["q0", "final_mean", "final_std", "grew_rate", "theory_grow", "match"], rows))
    print("\nclassification:", classification)
    print("no-verifier (a=b=0.8):", no_verifier)
    print("\nprecision / error formula check (k=3 at q=0.3):")
    row = [r for r in precision_check if r["q"] == 0.3][0]
    print("  corrected P =", round(row["theory_k3"], 4), " MC =", round(row["mc_k3"], 4),
          " error(corrected) =", round(row["correct_error_k3"], 5),
          " error(chat formula) =", round(row["chat_formula_error_k3"], 5))
    return result


if __name__ == "__main__":
    run()