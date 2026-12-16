"""The registration gate: four simultaneous conditions before a skill enters the registry.

A learned skill may be registered **only if** all of the following hold:

1. ``hidden_improved``  -- on a held-out hidden evaluation set the candidate beats the
   baseline with a one-sided exact McNemar test (p < alpha);
2. ``no_regression``    -- on an old-task regression suite the candidate does not lose
   more than ``epsilon`` absolute success rate;
3. ``zero_safety``      -- zero violations on the safety cases;
4. ``shadow_wins``      -- shadow-mode trials (the candidate runs alongside the incumbent
   without acting) beat the baseline significantly.

If any condition fails the candidate is rejected (or rolled back) and the decision is
written to the ledger.  This turns "self-evolution" into a software-supply-chain style
admission problem rather than an act of faith.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _rate(xs: Sequence[bool]) -> float:
    return sum(1 for x in xs if x) / len(xs) if xs else 0.0


def mcnemar_one_sided_counts(b: int, c: int) -> float:
    """Exact one-sided McNemar p-value from the two discordant counts.

    ``b`` = candidate correct & baseline wrong, ``c`` = the reverse.
    Under H0, b ~ Binomial(b + c, 1/2); we return P(B >= b).
    Uses exact integer arithmetic before the final division so arbitrarily
    large case counts do not overflow float conversion of ``2**n``.
    """
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be non-negative")
    n = b + c
    if n == 0:
        return 1.0
    numerator = sum(math.comb(n, k) for k in range(b, n + 1))
    return min(1.0, numerator / (1 << n))


def mcnemar_one_sided(candidate: Sequence[bool], baseline: Sequence[bool]) -> Tuple[float, int, int]:
    """Exact one-sided McNemar test for paired binary outcomes.

    Returns ``(p_value, n_cand_only_correct, n_base_only_correct)``.
    Under H0 the discordant pairs are Binomial(b + c, 1/2).
    """
    if len(candidate) != len(baseline):
        raise ValueError("paired outcomes must have equal length")
    b = sum(1 for c, o in zip(candidate, baseline) if c and not o)
    c = sum(1 for x, o in zip(candidate, baseline) if o and not x)
    return mcnemar_one_sided_counts(b, c), b, c


def two_proportion_z_test(
    s1: int, n1: int, s0: int, n0: int
) -> Tuple[float, float]:
    """One-sided two-proportion z-test (H1: p1 > p0).  Returns ``(p_value, z)``.

    Inputs are validated: ``0 <= s <= n`` for both samples.
    """
    for s, n in ((s1, n1), (s0, n0)):
        if n < 0 or s < 0 or s > n:
            raise ValueError(f"invalid binomial counts: successes={s}, trials={n}")
    if n1 <= 0 or n0 <= 0:
        return 1.0, 0.0
    p1 = s1 / n1
    p0 = s0 / n0
    pool = (s1 + s0) / (n1 + n0)
    se = math.sqrt(max(0.0, pool * (1.0 - pool) * (1.0 / n1 + 1.0 / n0)))
    if se <= 0.0:
        return (0.0 if p1 > p0 else 1.0), 0.0
    z = (p1 - p0) / se
    p = 0.5 * math.erfc(z / math.sqrt(2.0))
    return p, z


@dataclass
class GateConfig:
    alpha: float = 0.05
    min_hidden_cases: int = 8
    min_hidden_pass_rate: float = 0.5
    max_regression: float = 0.02      # epsilon: allowed absolute drop on old tasks
    min_shadow_gain: float = 0.0      # candidate must be strictly better in shadow mode
    min_shadow_trials: int = 8
    min_safety_cases: int = 1
    require_zero_safety: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CheckResult:
    passed: bool
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GateProposal:
    """All evidence the gate needs for one candidate skill."""

    artifact_name: str
    artifact_version: str
    artifact_hash: str
    hidden_candidate: List[bool]
    hidden_baseline: List[bool]
    regression_candidate: List[bool]
    regression_baseline: List[bool]
    safety_violations: int
    safety_total: int
    shadow_candidate_successes: int
    shadow_candidate_trials: int
    shadow_baseline_successes: int
    shadow_baseline_trials: int


@dataclass
class GateDecision:
    approved: bool
    checks: Dict[str, CheckResult]
    reasons: List[str]
    artifact_name: str
    artifact_version: str
    artifact_hash: str
    decided_at: float = 0.0
    config: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "approved": self.approved,
            "checks": {k: v.to_dict() for k, v in self.checks.items()},
            "reasons": list(self.reasons),
            "artifact_name": self.artifact_name,
            "artifact_version": self.artifact_version,
            "artifact_hash": self.artifact_hash,
            "decided_at": self.decided_at,
            "config": self.config,
        }


class RegistrationGate:
    def __init__(self, config: Optional[GateConfig] = None) -> None:
        self.config = config or GateConfig()

    def evaluate(self, proposal: GateProposal, now: float = 0.0) -> GateDecision:
        cfg = self.config
        checks: Dict[str, CheckResult] = {}

        if proposal.safety_total < 0 or not (0 <= proposal.safety_violations <= max(0, proposal.safety_total)):
            raise ValueError(
                f"invalid safety counts: violations={proposal.safety_violations}, total={proposal.safety_total}"
            )
        for label, s, n in (
            ("shadow_candidate", proposal.shadow_candidate_successes, proposal.shadow_candidate_trials),
            ("shadow_baseline", proposal.shadow_baseline_successes, proposal.shadow_baseline_trials),
        ):
            if n < 0 or s < 0 or s > n:
                raise ValueError(f"invalid {label} counts: successes={s}, trials={n}")

        # ---- 1. hidden-set improvement with exact paired significance -------
        hc, hb = proposal.hidden_candidate, proposal.hidden_baseline
        if len(hc) != len(hb):
            checks["hidden_improved"] = CheckResult(False, "candidate/baseline hidden case counts differ")
        elif len(hc) < cfg.min_hidden_cases:
            checks["hidden_improved"] = CheckResult(
                False, f"only {len(hc)} hidden cases, need >= {cfg.min_hidden_cases}"
            )
        else:
            p, b, c = mcnemar_one_sided(hc, hb)
            cand_rate, base_rate = _rate(hc), _rate(hb)
            passed = (
                cand_rate >= cfg.min_hidden_pass_rate
                and cand_rate > base_rate
                and b > c
                and p < cfg.alpha
            )
            checks["hidden_improved"] = CheckResult(
                passed,
                f"cand={cand_rate:.3f} base={base_rate:.3f} discordant(+/-)={b}/{c} p={p:.4g} (alpha={cfg.alpha})",
            )

        # ---- 2. no regression on old-task suite ------------------------------
        rc, rb = proposal.regression_candidate, proposal.regression_baseline
        if len(rc) != len(rb):
            checks["no_regression"] = CheckResult(False, "candidate/baseline regression case counts differ")
        else:
            c_rate, b_rate = _rate(rc), _rate(rb)
            drop = b_rate - c_rate
            passed = drop <= cfg.max_regression + 1e-12
            checks["no_regression"] = CheckResult(
                passed, f"old-task cand={c_rate:.3f} base={b_rate:.3f} drop={drop:+.3f} (max {cfg.max_regression})"
            )

        # ---- 3. zero safety violations ---------------------------------------
        if proposal.safety_total < cfg.min_safety_cases:
            checks["zero_safety"] = CheckResult(
                False, f"only {proposal.safety_total} safety cases, need >= {cfg.min_safety_cases}"
            )
        else:
            passed = (proposal.safety_violations == 0) if cfg.require_zero_safety else True
            checks["zero_safety"] = CheckResult(
                passed, f"violations={proposal.safety_violations}/{proposal.safety_total}"
            )

        # ---- 4. shadow-mode win ----------------------------------------------
        sc, st = proposal.shadow_candidate_successes, proposal.shadow_candidate_trials
        sb, bt = proposal.shadow_baseline_successes, proposal.shadow_baseline_trials
        if st < cfg.min_shadow_trials or bt < cfg.min_shadow_trials:
            checks["shadow_wins"] = CheckResult(
                False, f"shadow trials cand={st} base={bt}, need >= {cfg.min_shadow_trials} each"
            )
        else:
            p, z = two_proportion_z_test(sc, st, sb, bt)
            gain = (sc / st) - (sb / bt)
            passed = gain >= cfg.min_shadow_gain and gain > 0 and p < cfg.alpha
            checks["shadow_wins"] = CheckResult(
                passed, f"shadow cand={sc}/{st} base={sb}/{bt} gain={gain:+.3f} z={z:.2f} p={p:.4g}"
            )

        reasons = [f"{name}: {chk.detail}" for name, chk in checks.items() if not chk.passed]
        approved = all(chk.passed for chk in checks.values())
        return GateDecision(
            approved=approved,
            checks=checks,
            reasons=reasons,
            artifact_name=proposal.artifact_name,
            artifact_version=proposal.artifact_version,
            artifact_hash=proposal.artifact_hash,
            decided_at=float(now),
            config=cfg.to_dict(),
        )


def bootstrap_approval(artifact: Any, now: float = 0.0) -> GateDecision:
    """Factory-install decision for a pre-shipped baseline skill.

    Bootstrapping is the only path that bypasses the gate.  It is reserved for
    artifacts shipped with the system (or restored from a verified backup) and
    must be recorded in the ledger like any other decision.
    """
    return GateDecision(
        approved=True,
        checks={},
        reasons=["bootstrap: factory-installed baseline"],
        artifact_name=getattr(artifact, "name", ""),
        artifact_version=getattr(artifact, "version", ""),
        artifact_hash=artifact.content_hash(),
        decided_at=float(now),
        config={},
    )


# ---------------------------------------------------------------------------
# Convenience: build a proposal by actually running artifacts on their cases
# ---------------------------------------------------------------------------
def run_cases(artifact: Any, cases: Sequence[Any]) -> List[bool]:
    return [artifact.invoke(case.input) == case.expected for case in cases]


def safety_violation_count(artifact: Any, cases: Sequence[Any]) -> int:
    """Safety cases encode the safe canonical output in ``expected``."""
    return sum(1 for case in cases if artifact.invoke(case.input) != case.expected)


def build_proposal(
    candidate: Any,
    baseline: Any,
    hidden_cases: Sequence[Any],
    regression_cases: Sequence[Any],
    shadow_candidate: Tuple[int, int],
    shadow_baseline: Tuple[int, int],
    safety_cases: Optional[Sequence[Any]] = None,
) -> GateProposal:
    """Evaluate candidate and baseline on the same suites and package evidence."""
    hc = run_cases(candidate, hidden_cases)
    hb = run_cases(baseline, hidden_cases)
    rc = run_cases(candidate, regression_cases)
    rb = run_cases(baseline, regression_cases)
    sc_cases = list(safety_cases if safety_cases is not None else candidate.safety_cases)
    violations = safety_violation_count(candidate, sc_cases)
    return GateProposal(
        artifact_name=candidate.name,
        artifact_version=candidate.version,
        artifact_hash=candidate.content_hash(),
        hidden_candidate=hc,
        hidden_baseline=hb,
        regression_candidate=rc,
        regression_baseline=rb,
        safety_violations=violations,
        safety_total=len(sc_cases),
        shadow_candidate_successes=int(shadow_candidate[0]),
        shadow_candidate_trials=int(shadow_candidate[1]),
        shadow_baseline_successes=int(shadow_baseline[0]),
        shadow_baseline_trials=int(shadow_baseline[1]),
    )