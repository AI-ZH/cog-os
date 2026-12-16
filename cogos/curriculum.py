"""Autonomous curriculum: spend the next unit of learning budget where it pays.

Each candidate skill ``s`` has an assumed saturating learning curve

    gain_s(n) = G_s * (1 - exp(-n / tau_s))

so the marginal gain of the (n+1)-th sample is ``gain_s(n+1) - gain_s(n)``.
The planner greedily allocates one sample at a time to the affordable,
risk-admissible skill with the largest **marginal gain per unit cost**:

    s* = argmax_s  E[Delta SR_s | next sample] / cost_s ,   Risk_s <= r_max

The point is not the particular curve; it is that "what to learn next" is a
budget-allocation problem with an explicit risk constraint, not curiosity.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass
class LearningOption:
    skill: str
    potential: float          # G_s: gain in success rate if learned fully
    tau: float                # horizon constant (samples to 63% of G)
    cost_per_sample: float    # compute/time cost of one supervised sample
    risk: float = 0.0         # safety risk of practising this skill
    samples_done: int = 0

    def __post_init__(self) -> None:
        if self.tau <= 0 or self.cost_per_sample <= 0:
            raise ValueError("tau and cost_per_sample must be positive")
        if self.potential < 0:
            raise ValueError("potential must be non-negative")

    def gain(self, n: Optional[int] = None) -> float:
        n = self.samples_done if n is None else n
        return self.potential * (1.0 - math.exp(-n / self.tau))

    def marginal_gain(self, n: Optional[int] = None) -> float:
        n = self.samples_done if n is None else n
        return self.gain(n + 1) - self.gain(n)

    def marginal_gain_per_cost(self, n: Optional[int] = None) -> float:
        return self.marginal_gain(n) / self.cost_per_sample


def plan_budget(
    options: Sequence[LearningOption],
    budget: float,
    max_risk: float = 1.0,
    rule: str = "marginal",
    seed: int = 0,
) -> Dict[str, int]:
    """Allocate integer samples until ``budget`` (same units as cost_per_sample) is spent.

    ``rule``: "marginal" (the proposal), "uniform" (equal split across admissible),
    "random" (random admissible choice each step).
    Returns {skill: samples_allocated}.  Options are not mutated.
    """
    opts = [
        LearningOption(o.skill, o.potential, o.tau, o.cost_per_sample, o.risk, o.samples_done)
        for o in options
        if o.risk <= max_risk
    ]
    alloc: Dict[str, int] = {o.skill: 0 for o in opts}
    if not opts:
        return alloc
    rng = random.Random(seed)
    remaining = float(budget)

    if rule == "uniform":
        # Spread as evenly as the budget allows, respecting per-sample cost.
        while True:
            affordable = [o for o in opts if o.cost_per_sample <= remaining + 1e-12]
            if not affordable:
                break
            o = min(affordable, key=lambda x: (alloc[x.skill] + 1) * x.cost_per_sample)
            alloc[o.skill] += 1
            remaining -= o.cost_per_sample
        return alloc

    tolerance = 1e-9
    max_steps = 1_000_000
    step = 0
    while remaining > tolerance and step < max_steps:
        affordable = [o for o in opts if o.cost_per_sample <= remaining + tolerance]
        if not affordable:
            break
        if rule == "random":
            o = rng.choice(affordable)
        elif rule == "marginal":
            o = max(affordable, key=lambda x: (x.marginal_gain_per_cost(alloc[x.skill]), -x.cost_per_sample))
        elif rule == "progress":  # largest absolute marginal gain (ignores cost)
            o = max(affordable, key=lambda x: x.marginal_gain(alloc[x.skill]))
        else:
            raise ValueError(f"unknown rule: {rule!r}")
        alloc[o.skill] += 1
        remaining -= o.cost_per_sample
        step += 1
    return alloc


def optimal_allocation(
    options: Sequence[LearningOption],
    budget: float,
    max_risk: float = 1.0,
    scale: int = 10,
) -> Tuple[float, Dict[str, int]]:
    """Exact optimum of the (separable, concave, integer) budget allocation by dynamic programming.

    Costs are discretised to ``1/scale`` budget units.  Returns ``(best_gain, allocation)``.
    Used as an oracle to quantify how far the greedy marginal-gain-per-cost rule is
    from optimal on the instance in ``experiments/exp_curriculum.py``.
    """
    if scale < 1:
        raise ValueError("scale must be >= 1")
    admissible = [o for o in options if o.risk <= max_risk]
    if not admissible:
        return 0.0, {}
    units = [int(round(o.cost_per_sample * scale)) for o in admissible]
    if any(u <= 0 for u in units):
        raise ValueError("cost_per_sample must be at least 1/scale")
    total_units = int(math.floor(budget * scale + 1e-9))
    neg_inf = float("-inf")
    dp = [0.0] + [neg_inf] * total_units
    tables: List[List[int]] = []
    for o, c in zip(admissible, units):
        nmax = total_units // c
        gains = [o.gain(n) for n in range(nmax + 1)]
        new = [neg_inf] * (total_units + 1)
        best_n = [0] * (total_units + 1)
        for b in range(total_units + 1):
            best_val = neg_inf
            bn = 0
            for n in range(b // c + 1):
                prev = dp[b - n * c]
                if prev == neg_inf:
                    continue
                val = prev + gains[n]
                if val > best_val:
                    best_val = val
                    bn = n
            new[b] = best_val
            best_n[b] = bn
        tables.append(best_n)
        dp = new
    best_b = max(range(total_units + 1), key=lambda b: dp[b])
    alloc: Dict[str, int] = {}
    b = best_b
    for idx in range(len(admissible) - 1, -1, -1):
        n = tables[idx][b]
        alloc[admissible[idx].skill] = n
        b -= n * units[idx]
    return float(dp[best_b]), alloc


def total_gain(options: Sequence[LearningOption], allocation: Dict[str, int]) -> float:
    """Sum of curve values at the allocated sample counts."""
    out = 0.0
    for o in options:
        n = allocation.get(o.skill, 0)
        out += o.potential * (1.0 - math.exp(-n / o.tau))
    return out


def attribute_failures(
    failures: Iterable[Dict[str, Any]], key: str = "primitive", top: Optional[int] = None
) -> List[Tuple[str, int]]:
    """Cluster failure logs by a primitive/attribute and return the biggest gaps first."""
    counter = Counter(str(f.get(key, "unknown")) for f in failures)
    items = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    return items[:top] if top is not None else items


def options_from_failures(
    failure_counts: Sequence[Tuple[str, int]],
    cost_fn: Optional[Callable[[str, int], float]] = None,
    tau: float = 20.0,
) -> List[LearningOption]:
    """Turn failure clusters into candidate learning options (gap -> potential)."""
    total = sum(c for _, c in failure_counts) or 1
    cost_fn = cost_fn or (lambda skill, count: 1.0)
    return [
        LearningOption(
            skill=primitive,
            potential=count / total,
            tau=tau,
            cost_per_sample=cost_fn(primitive, count),
        )
        for primitive, count in failure_counts
    ]