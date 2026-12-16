"""T6 — Attention schedulability: EDF utilization bound and workspace eviction.

Part A: sample 300 random periodic attention task sets (2-5 tasks, periods in
{4,8,16,32}) and simulate preemptive EDF for 400 ticks.  Verify the classical
condition: U = sum C_i/T_i <= 1  =>  zero deadline misses.

Part B: stream 2000 random priority writes into a capacity-7 global workspace
and check that the surviving slots are the highest-priority items.

Run:  python experiments/exp_workspace_sched.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cogos.workspace import AttentionScheduler, GlobalWorkspace, PeriodicTask  # noqa: E402
from experiments._common import format_table, save_json  # noqa: E402

N_SETS = 300
HORIZON = 400
BUCKETS = [(0.0, 0.5), (0.5, 0.9), (0.9, 1.0), (1.0, 1.3), (1.3, 99.0)]


def workspace_retention(repeat_keys: bool, seed: int = 9, n: int = 2000) -> dict:
    ws = GlobalWorkspace(capacity=7)
    written = {}
    rng = np.random.default_rng(seed)
    for step in range(n):
        key = f"k{int(rng.integers(0, 200))}" if repeat_keys else f"k{step}"
        prio = float(np.round(rng.random(), 4))
        ok = ws.write(key, {"step": step}, priority=prio, now=float(step))
        if ok:
            written[key] = prio
    order = sorted(written.items(), key=lambda kv: (-kv[1],))
    expected = set(k for k, _ in order[:7])
    actual = set(s.key for s in ws.snapshot())
    return {"exact_top7": expected == actual, "overlap": len(expected & actual),
            "stats": dict(ws.stats)}


def main() -> dict:
    rng = np.random.default_rng(5)
    buckets = {f"{lo:.1f}-{hi:.1f}": {"count": 0, "with_miss": 0, "misses": []} for lo, hi in BUCKETS}

    for _ in range(N_SETS):
        n_tasks = int(rng.integers(2, 6))
        tasks = []
        for i in range(n_tasks):
            period = int(rng.choice([4, 8, 16, 32]))
            max_cost = max(1, period // 2)
            cost = int(rng.integers(1, max_cost + 1))
            if rng.random() < 0.15:
                cost = min(period, cost * 2)  # occasionally heavy demand -> overload
            tasks.append(PeriodicTask(f"t{i}", cost, period))
        sched = AttentionScheduler(tasks)
        res = sched.simulate(horizon=HORIZON)
        util = sched.utilization
        for lo, hi in BUCKETS:
            if lo <= util < hi or (hi == 99.0 and util >= lo):
                key = f"{lo:.1f}-{hi:.1f}"
                b = buckets[key]
                b["count"] += 1
                b["with_miss"] += int(res.deadline_misses > 0)
                b["misses"].append(res.deadline_misses)
                break

    summary = {}
    rows = []
    for lo, hi in BUCKETS:
        key = f"{lo:.1f}-{hi:.1f}"
        b = buckets[key]
        cnt = b["count"]
        miss_frac = b["with_miss"] / cnt if cnt else 0.0
        mean_miss = float(np.mean(b["misses"])) if b["misses"] else 0.0
        summary[key] = {"count": cnt, "with_miss": b["with_miss"], "miss_fraction": miss_frac,
                        "mean_misses": mean_miss}
        rows.append((key, cnt, f"{miss_frac:.2f}", f"{mean_miss:.1f}"))

    # Part B: workspace retention
    unique_case = workspace_retention(repeat_keys=False)
    repeat_case = workspace_retention(repeat_keys=True)

    result = {"params": {"N_SETS": N_SETS, "HORIZON": HORIZON},
              "utilization_buckets": summary,
              "workspace_retention_unique_keys": unique_case,
              "workspace_retention_repeated_keys": repeat_case}
    save_json("workspace_sched", result)

    print("EDF vs utilization (periodic task sets):")
    print(format_table(["U bucket", "sets", "frac_with_miss", "mean_misses"], rows))
    print("U<=1 sets with any deadline miss:",
          sum(buckets[f"{lo:.1f}-{hi:.1f}"]["with_miss"] for lo, hi in BUCKETS if hi <= 1.0))
    print("workspace exact top-7 (unique keys):", unique_case["exact_top7"])
    print("workspace top-7 overlap (repeated-key stream):", repeat_case["overlap"], "/ 7")
    return result


if __name__ == "__main__":
    main()