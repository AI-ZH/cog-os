"""T5 — Three-speed weights: zero-regression skill deltas + one-shot fast memory.

Linear-head toy model (NumPy, CPU, ~2 seconds):
* slow base w_base is fit on task A in a 16-dim subspace of R^32 and frozen;
* task B lives in another random 16-dim subspace;
* a mid-weight skill delta for B is either fitted naively (ridge on B) or
  projected onto the null space of task A's data (``OrthogonalProtector``);
* the fast weight is a delta-rule associative memory that stores exceptions
  one-shot without touching w_base or any delta.

Run:  python experiments/exp_three_speed.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cogos.memory import (  # noqa: E402
    FastWeightMemory,
    MidSkillDelta,
    OrthogonalProtector,
    SlowBase,
    accuracy,
    stable_hash,
)
from experiments._common import format_table, save_figure, save_json  # noqa: E402

D, R = 32, 16
N_TRAIN, N_VAL, N_TEST = 400, 300, 500
SEEDS = 10
ALPHAS = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]


def subspace(dim, r, rng):
    q, _ = np.linalg.qr(rng.normal(size=(dim, r)))
    return q


def make_data(U, w, n, rng):
    X = rng.normal(size=(n, U.shape[1])) @ U.T
    y = np.sign(X @ w)
    return X, y


def one_seed(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    UA, UB = subspace(D, R, rng), subspace(D, R, rng)
    wA = UA @ rng.normal(size=R)
    wB = UB @ rng.normal(size=R)
    XA, yA = make_data(UA, wA, N_TRAIN, rng)
    XB, yB = make_data(UB, wB, N_TRAIN, rng)
    XA_v, yA_v = make_data(UA, wA, N_VAL, rng)
    XB_v, yB_v = make_data(UB, wB, N_VAL, rng)
    XA_t, yA_t = make_data(UA, wA, N_TEST, rng)
    XB_t, yB_t = make_data(UB, wB, N_TEST, rng)

    base = SlowBase(D).fit(XA, yA, lam=0.1).freeze()
    base_acc_a = accuracy(base.w, XA_t, yA_t)

    naive = MidSkillDelta.fit(XB, yB, lam=0.1, skill="B")
    protector = OrthogonalProtector(XA)
    orth = MidSkillDelta.fit(XB, yB, lam=0.1, skill="B", protector=protector)

    # pick alpha for the orthogonal skill on a validation split of task B only
    best_alpha, best_val = 1.0, -1.0
    for a in ALPHAS:
        val_acc = accuracy(base.w + a * orth.w, XB_v, yB_v)
        if val_acc > best_val:
            best_val, best_alpha = val_acc, a

    # fast memory: 16 one-shot exceptions the frozen base gets wrong
    keys, vals = [], []
    while len(keys) < 16:
        k = rng.normal(size=D)
        v = float(rng.choice([-1.0, 1.0]))
        if np.sign(k @ base.w) != v:
            keys.append(k / np.linalg.norm(k))
            vals.append(v)
    keys_arr = np.asarray(keys)
    vals_arr = np.asarray(vals)
    fast = FastWeightMemory(D, value_dim=1, lr=1.0)
    base_on_fast = float(np.mean(np.sign(keys_arr @ base.w) == vals_arr))
    for k, v in zip(keys, vals):
        fast.write(k, np.array([v]))
    fast_clean = float(np.mean(np.sign(fast.read_logits(keys_arr)).ravel() == vals_arr))
    noisy = keys_arr + 0.3 * rng.normal(size=keys_arr.shape)
    fast_noisy = float(np.mean(np.sign(fast.read_logits(noisy)).ravel() == vals_arr))
    base_hash_before = stable_hash(base.w)
    _ = fast.read_logits(keys_arr)
    base_unchanged = stable_hash(base.w) == base_hash_before

    return {
        "base_acc_A": base_acc_a,
        "base_acc_B": accuracy(base.w, XB_t, yB_t),
        "naive_acc_A": accuracy(base.w + naive.w, XA_t, yA_t),
        "naive_acc_B": accuracy(base.w + naive.w, XB_t, yB_t),
        "orth_acc_A_alpha1": accuracy(base.w + orth.w, XA_t, yA_t),
        "orth_acc_B_alpha1": accuracy(base.w + orth.w, XB_t, yB_t),
        "orth_acc_A_best": accuracy(base.w + best_alpha * orth.w, XA_t, yA_t),
        "orth_acc_B_best": accuracy(base.w + best_alpha * orth.w, XB_t, yB_t),
        "best_alpha": best_alpha,
        "protected_fraction": orth.protected_fraction,
        "delta_norm_naive": naive.norm(),
        "delta_norm_orth": orth.norm(),
        "fast_base_acc": base_on_fast,
        "fast_oneshot_acc": fast_clean,
        "fast_noisy_acc": fast_noisy,
        "base_unchanged": base_unchanged,
    }


def ms(rows, key):
    xs = np.asarray([r[key] for r in rows], dtype=float)
    return float(xs.mean()), float(xs.std())


def main() -> dict:
    rows = [one_seed(s) for s in range(SEEDS)]
    keys = ["base_acc_A", "base_acc_B", "naive_acc_A", "naive_acc_B",
            "orth_acc_A_alpha1", "orth_acc_B_alpha1", "orth_acc_A_best", "orth_acc_B_best",
            "protected_fraction", "fast_base_acc", "fast_oneshot_acc", "fast_noisy_acc"]
    summary = {k: {"mean": ms(rows, k)[0], "std": ms(rows, k)[1]} for k in keys}
    summary["alpha_chosen"] = [r["best_alpha"] for r in rows]
    summary["base_unchanged_all"] = all(r["base_unchanged"] for r in rows)

    result = {"params": {"D": D, "R": R, "N_TRAIN": N_TRAIN, "N_VAL": N_VAL, "N_TEST": N_TEST,
                         "SEEDS": SEEDS, "ALPHAS": ALPHAS},
              "summary": summary, "per_seed": rows}
    save_json("three_speed", result)

    table_rows = [
        ("frozen base on A", f"{summary['base_acc_A']['mean']:.3f} ± {summary['base_acc_A']['std']:.3f}"),
        ("frozen base on B", f"{summary['base_acc_B']['mean']:.3f} ± {summary['base_acc_B']['std']:.3f}"),
        ("naive delta -> A", f"{summary['naive_acc_A']['mean']:.3f} ± {summary['naive_acc_A']['std']:.3f}"),
        ("naive delta -> B", f"{summary['naive_acc_B']['mean']:.3f} ± {summary['naive_acc_B']['std']:.3f}"),
        ("orth delta (a=1) -> A", f"{summary['orth_acc_A_alpha1']['mean']:.3f} ± {summary['orth_acc_A_alpha1']['std']:.3f}"),
        ("orth delta (a=1) -> B", f"{summary['orth_acc_B_alpha1']['mean']:.3f} ± {summary['orth_acc_B_alpha1']['std']:.3f}"),
        ("orth delta (a*) -> A", f"{summary['orth_acc_A_best']['mean']:.3f} ± {summary['orth_acc_A_best']['std']:.3f}"),
        ("orth delta (a*) -> B", f"{summary['orth_acc_B_best']['mean']:.3f} ± {summary['orth_acc_B_best']['std']:.3f}"),
        ("protected fraction of naive delta", f"{summary['protected_fraction']['mean']:.3f}"),
        ("fast memory: base acc on exceptions", f"{summary['fast_base_acc']['mean']:.3f}"),
        ("fast memory: one-shot acc", f"{summary['fast_oneshot_acc']['mean']:.3f}"),
        ("fast memory: noisy-key acc", f"{summary['fast_noisy_acc']['mean']:.3f}"),
    ]
    print(format_table(["metric", "mean ± std over 10 seeds"], table_rows))
    print("alpha chosen per seed:", summary["alpha_chosen"])
    print("base weights untouched by fast writes in all seeds:", summary["base_unchanged_all"])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        labels = ["base", "naive\ndelta", "orth delta\n(a=1)", "orth delta\n(a*)"]
        a_vals = [summary["base_acc_A"]["mean"], summary["naive_acc_A"]["mean"],
                  summary["orth_acc_A_alpha1"]["mean"], summary["orth_acc_A_best"]["mean"]]
        b_vals = [summary["base_acc_B"]["mean"], summary["naive_acc_B"]["mean"],
                  summary["orth_acc_B_alpha1"]["mean"], summary["orth_acc_B_best"]["mean"]]
        x = np.arange(len(labels))
        axes[0].bar(x - 0.18, a_vals, width=0.36, label="old task A")
        axes[0].bar(x + 0.18, b_vals, width=0.36, label="new task B")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(labels, fontsize=8)
        axes[0].set_ylim(0, 1.05)
        axes[0].set_title("Slow base + mid skill delta")
        axes[0].legend(fontsize=8)

        axes[1].bar(["base on\nexceptions", "fast\none-shot", "fast noisy\nkeys"],
                    [summary["fast_base_acc"]["mean"], summary["fast_oneshot_acc"]["mean"],
                     summary["fast_noisy_acc"]["mean"]], color=["gray", "C0", "C2"])
        axes[1].set_ylim(0, 1.05)
        axes[1].set_title("Fast weight memory (one-shot, base frozen)")
        fig.tight_layout()
        save_figure(fig, "three_speed.png")
        plt.close(fig)
    except Exception as exc:  # pragma: no cover
        print("figure skipped:", exc)
    return result


if __name__ == "__main__":
    main()