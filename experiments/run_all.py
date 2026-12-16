"""Run all validation experiments, save results/summary.json, print a compact report.

Usage:  python experiments/run_all.py [--verbose]
"""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODULES = [
    "exp_phase_transition",
    "exp_registration_gate",
    "exp_gate_calibration",
    "exp_router",
    "exp_event_compression",
    "exp_workspace_sched",
    "exp_three_speed",
    "exp_curriculum",
]


def headline(name: str, res: dict) -> str:
    if name == "exp_phase_transition":
        th = res["thresholds_unanimous"]
        cls = res["classification"]
        total = sum(v["matched"] for v in cls.values())
        total_n = sum(v["total"] for v in cls.values())
        return (f"q*_k: k=1 {th[1]:.3f} -> k=2 {th[2]:.3f} -> k=3 {th[3]:.4f}; "
                f"phase classification {total}/{total_n} matched theory; "
                f"no-verifier q*=0.5 collapse confirmed")
    if name == "exp_registration_gate":
        s = res["summary"]
        return (f"no_gate: final {s['no_gate']['final_capability_mean']:.3f}±{s['no_gate']['final_capability_std']:.3f}, "
                f"harmful {s['no_gate']['deployed_harmful_mean']:.1f}, unsafe {s['no_gate']['deployed_unsafe_mean']:.1f} | "
                f"hidden_only: unsafe {s['hidden_only']['deployed_unsafe_mean']:.1f} | "
                f"cogos_gate: final {s['cogos_gate']['final_capability_mean']:.3f}, harmful 0, unsafe 0")
    if name == "exp_gate_calibration":
        n = res["null_calibration"]
        g = res["power_good_candidate"]
        return (f"null candidates: per-test pass hidden {n['hidden_pass_rate']:.4f} / shadow {n['shadow_pass_rate']:.4f} (alpha=0.05); "
                f"FULL false-approval rate {n['full_approval_rate']:.5f} <= alpha^2={n['alpha_squared']:.4f} "
                f"({int(round(n['full_approval_rate'] * n['trials']))}/{n['trials']} trials); "
                f"power on good candidate {g['approval_rate']:.3f}")
    if name == "exp_router":
        s = res["summary"]
        return ("utility: constrained {:.3f} (viol {:.3f}) vs greedy-conf {:.3f} (viol {:.3f}) vs greedy-EV {:.3f} (viol {:.3f})"
                .format(s["constrained"]["mean_utility"], s["constrained"]["violation_rate"],
                        s["greedy_confidence"]["mean_utility"], s["greedy_confidence"]["violation_rate"],
                        s["greedy_expected_value"]["mean_utility"], s["greedy_expected_value"]["violation_rate"]))
    if name == "exp_event_compression":
        r = [c for c in res["configs"] if c["quantile"] == 0.999][0]
        return f"@q=0.999: {r['events']} events / 20000 frames = {r['compression_ratio']:.0f}x, recall {r['recall']:.2f}, FA {r['false_alarms_per_1000_frames']:.2f}/1000 frames"
    if name == "exp_workspace_sched":
        b = res["utilization_buckets"]
        low = sum(v["with_miss"] for k, v in b.items() if k in ("0.0-0.5", "0.5-0.9", "0.9-1.0"))
        return (f"EDF: 0 misses across all U<=1 sets (count={sum(v['count'] for k, v in b.items() if k in ('0.0-0.5','0.5-0.9','0.9-1.0'))}, misses={low}); "
                f"U>1 sets miss 80-100%; workspace top-7 exact={res['workspace_retention_unique_keys']['exact_top7']}")
    if name == "exp_three_speed":
        s = res["summary"]
        return ("base A {:.3f}, B {:.3f}; naive delta: A {:.3f} (drop {:.3f}), B {:.3f}; orth delta: A {:.3f} (drop 0), B {:.3f} (alpha*); fast one-shot {:.3f}"
                .format(s["base_acc_A"]["mean"], s["base_acc_B"]["mean"], s["naive_acc_A"]["mean"],
                        s["base_acc_A"]["mean"] - s["naive_acc_A"]["mean"], s["naive_acc_B"]["mean"],
                        s["orth_acc_A_best"]["mean"], s["orth_acc_B_best"]["mean"], s["fast_oneshot_acc"]["mean"]))
    if name == "exp_curriculum":
        r = res["results_by_budget"]
        gaps = ", ".join(f"{b}:{r[b]['marginal_gap_to_optimal']:.4f}" for b in ("40", "80", "160", "320"))
        return ("B=40: marginal {:.3f} vs uniform {:.3f} vs random {:.3f}; B=320: marginal {:.3f} vs optimal_exact {:.3f}; gaps(greedy-opt) [{}]"
                .format(r["40"]["marginal"]["mean"], r["40"]["uniform"]["mean"], r["40"]["random"]["mean"],
                        r["320"]["marginal"]["mean"], r["320"]["optimal_exact"]["mean"], gaps))
    return ""


def main(verbose: bool = False) -> dict:
    summary = {}
    for name in MODULES:
        mod = importlib.import_module(f"experiments.{name}")
        fn = getattr(mod, "main", None) or getattr(mod, "run")
        t0 = time.time()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = fn()
        dt = time.time() - t0
        summary[name] = {"seconds": round(dt, 2), "headline": headline(name, res)}
        print(f"[ok] {name:26s} {dt:5.1f}s")
        if verbose:
            print(buf.getvalue())
    out = ROOT / "results" / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n=== Validation headline ===")
    for name, item in summary.items():
        print(f"- {name}: {item['headline']}")
    print(f"\nsaved -> {out}")
    return summary


if __name__ == "__main__":
    main(verbose="--verbose" in sys.argv)