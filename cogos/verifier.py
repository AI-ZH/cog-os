"""Verification math: ensemble precision, the phase-transition threshold,
confidence calibration and conformal prediction.

Central object (Proposition T1 in docs/propositions.md)
-------------------------------------------------------
A verifier for a binary "is this candidate correct?" judgment is described by

* ``a`` = Pr(accept | correct)      (true-accept rate, 1 - beta)
* ``b`` = Pr(accept | wrong)        (false-accept rate, alpha)

With unanimity over ``k`` independent verifiers, a candidate is accepted iff
every verifier accepts, so ``a_k = a**k`` and ``b_k = b**k``.  If the model's
current quality (prior probability that a fresh candidate is correct) is
``q``, the precision of the accepted pool is

    P_k(q) = q * a_k / (q * a_k + (1 - q) * b_k)

and the unstable fixed point ("separatrix") of the filter-then-imitate
recursion is

    q*_k = b_k / (a_k + b_k) = b**k / (a**k + b**k),

which decays exponentially in k whenever b < a.  At q = q*_k the accepted
pool is exactly 50% wrong: P_k(q*_k) = 1/2.

Note: the original Feb-2026 discussion wrote the k-ensemble error probability
as ``(1-pi) alpha^k / [pi (1-beta) + (1-pi) alpha^k]`` -- the denominator's
true-accept term was left un-powered.  The corrected unanimous formula is
implemented here and verified numerically in ``experiments/exp_phase_transition.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Ensemble precision & threshold
# ---------------------------------------------------------------------------
def _majority_accept(a: float, k: int) -> float:
    """Pr(at least ceil((k+1)/2) of k independent judges accept | single-judge prob a)."""
    need = k // 2 + 1
    return sum(math.comb(k, j) * (a**j) * ((1.0 - a) ** (k - j)) for j in range(need, k + 1))


def accept_rates(a: float, b: float, k: int = 1, policy: str = "unanimous") -> Tuple[float, float]:
    """Effective (accept|correct, accept|wrong) rates of a k-judge ensemble."""
    if k < 1:
        raise ValueError("k must be >= 1")
    if policy == "unanimous":
        return a**k, b**k
    if policy == "majority":
        return _majority_accept(a, k), _majority_accept(b, k)
    raise ValueError("policy must be 'unanimous' or 'majority'")


def precision_curve(q: float, a: float, b: float, k: int = 1, policy: str = "unanimous") -> float:
    """Pr(candidate correct | accepted) for prior quality q."""
    ak, bk = accept_rates(a, b, k=k, policy=policy)
    den = q * ak + (1.0 - q) * bk
    if den <= 0.0:
        return 0.0  # nobody accepts; define precision as 0 with no evidence
    return (q * ak) / den


def threshold_quality(a: float, b: float, k: int = 1, policy: str = "unanimous") -> float:
    """Quality q* at which accepted-pool precision equals 1/2.

    For unanimity this is closed form: b^k / (a^k + b^k).
    For majority it is solved by bisection on P_k(q) = 1/2.
    """
    if policy == "unanimous":
        ak, bk = a**k, b**k
        return bk / (ak + bk) if (ak + bk) > 0 else 0.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if precision_curve(mid, a, b, k, policy) < 0.5:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def error_given_accepted(pi: float, a: float, b: float, k: int = 1, policy: str = "unanimous") -> float:
    """Pr(candidate wrong | accepted).  pi is the prior correctness rate."""
    ak, bk = accept_rates(a, b, k=k, policy=policy)
    den = pi * ak + (1.0 - pi) * bk
    if den <= 0.0:
        return 0.0
    return ((1.0 - pi) * bk) / den


# ---------------------------------------------------------------------------
# Runtime ensemble verifier
# ---------------------------------------------------------------------------
Judge = Callable[[object, object], bool]


@dataclass
class EnsembleVerdict:
    accepted: bool
    votes: List[bool]

    @property
    def agreement(self) -> float:
        """Fraction of judges that agree with the ensemble decision (1.0 = unanimous)."""
        if not self.votes:
            return 0.0
        yes = sum(self.votes) / len(self.votes)
        return yes if self.accepted else 1.0 - yes


class EnsembleVerifier:
    """Run k independent judges on a (task, candidate) pair and combine votes.

    ``unanimous`` maximises precision (fewer wrong accepts -> lower threshold
    q*) at the cost of recall; ``majority`` is cheaper on recall.  The gate
    and the dream foundry use ``unanimous`` by default because a wrong accept
    poisons self-training.
    """

    def __init__(self, judges: Sequence[Judge], policy: str = "unanimous") -> None:
        if not judges:
            raise ValueError("need at least one judge")
        if policy not in ("unanimous", "majority"):
            raise ValueError("policy must be 'unanimous' or 'majority'")
        self.judges = list(judges)
        self.policy = policy
        self.k = len(self.judges)
        self.history: List[Dict[str, object]] = []

    def accept(self, task: object, candidate: object, record: bool = False) -> EnsembleVerdict:
        votes = [bool(j(task, candidate)) for j in self.judges]
        n_yes = sum(votes)
        if self.policy == "unanimous":
            accepted = n_yes == self.k
        else:
            accepted = n_yes > self.k // 2
        verdict = EnsembleVerdict(accepted=accepted, votes=votes)
        if record:
            self.history.append({"votes": votes, "accepted": accepted})
        return verdict

    def empirical_precision(self) -> Optional[float]:
        """Precision estimated from recorded history (requires truth labels added by caller)."""
        accepted = [h for h in self.history if h["accepted"]]
        if not accepted:
            return None
        labeled = [h for h in accepted if "correct" in h]
        if not labeled:
            return None
        return sum(1 for h in labeled if h["correct"]) / len(labeled)


# ---------------------------------------------------------------------------
# Calibration & abstention ("metacognition")
# ---------------------------------------------------------------------------
def brier_score(confidences: Sequence[float], correct: Sequence[bool]) -> float:
    if len(confidences) != len(correct) or not confidences:
        raise ValueError("confidences and correct must be non-empty and aligned")
    return sum((c - (1.0 if y else 0.0)) ** 2 for c, y in zip(confidences, correct)) / len(confidences)


def expected_calibration_error(
    confidences: Sequence[float], correct: Sequence[bool], n_bins: int = 10
) -> float:
    """Standard ECE: weighted mean |accuracy - confidence| across confidence bins."""
    if len(confidences) != len(correct) or not confidences:
        raise ValueError("confidences and correct must be non-empty and aligned")
    bins: List[List[int]] = [[] for _ in range(n_bins)]
    for i, c in enumerate(confidences):
        idx = min(n_bins - 1, max(0, int(c * n_bins)))
        bins[idx].append(i)
    n = len(confidences)
    ece = 0.0
    for idxs in bins:
        if not idxs:
            continue
        acc = sum(1.0 for i in idxs if correct[i]) / len(idxs)
        conf = sum(confidences[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(acc - conf)
    return ece


class ConfidenceCalibrator:
    """Histogram (reliability-binning) calibrator mapping raw scores to accuracies.

    ``fit`` on (score, correct) pairs; ``transform`` maps a raw score to the
    empirical accuracy of its bin (linear interpolation between bin centres is
    not needed for the reference implementation -- bins are enough).
    """

    def __init__(self, n_bins: int = 10) -> None:
        if n_bins < 1:
            raise ValueError("n_bins must be >= 1")
        self.n_bins = n_bins
        self.bin_acc: List[float] = [0.5] * n_bins
        self.bin_count: List[int] = [0] * n_bins
        self.global_acc: float = 0.5
        self._fitted = False

    def _bin(self, score: float) -> int:
        return min(self.n_bins - 1, max(0, int(score * self.n_bins)))

    def fit(self, scores: Sequence[float], correct: Sequence[bool]) -> "ConfidenceCalibrator":
        if len(scores) != len(correct) or not scores:
            raise ValueError("scores and correct must be non-empty and aligned")
        sums = [0.0] * self.n_bins
        counts = [0] * self.n_bins
        for s, y in zip(scores, correct):
            b = self._bin(s)
            sums[b] += 1.0 if y else 0.0
            counts[b] += 1
        self.global_acc = sum(1.0 for y in correct if y) / len(correct)
        self.bin_count = counts
        for b in range(self.n_bins):
            # Beta(1,1) smoothing toward the global accuracy for tiny bins.
            self.bin_acc[b] = (sums[b] + 2.0 * self.global_acc) / (counts[b] + 2.0)
        self._fitted = True
        return self

    def transform(self, score: float) -> float:
        if not self._fitted:
            return min(1.0, max(0.0, score))
        return self.bin_acc[self._bin(score)]


# ---------------------------------------------------------------------------
# Split conformal prediction ("stamp every skill output")
# ---------------------------------------------------------------------------
class SplitConformal:
    """Distribution-free prediction sets with coverage >= 1 - alpha.

    Nonconformity score for label y given probability vector p is ``1 - p[y]``.
    The calibrated threshold is the ceil((n+1)(1-alpha))-th smallest score.
    """

    def __init__(self, alpha: float = 0.1) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = float(alpha)
        self.qhat: Optional[float] = None

    def calibrate(self, probs: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
        if len(probs) != len(labels) or not probs:
            raise ValueError("probs and labels must be non-empty and aligned")
        scores = sorted(1.0 - float(p[label]) for p, label in zip(probs, labels))
        n = len(scores)
        # Split-conformal quantile: the ceil((n+1)(1-alpha))-th smallest score.
        # If that rank exceeds n (i.e. alpha < 1/(n+1)), the only valid threshold
        # is +inf, which yields the full label set and the trivial coverage 1.
        rank = math.ceil((n + 1) * (1.0 - self.alpha))
        if rank > n:
            self.qhat = float("inf")
            return self.qhat
        self.qhat = scores[max(0, rank - 1)]
        return self.qhat

    def prediction_set(self, probs: Sequence[float]) -> List[int]:
        if self.qhat is None:
            raise RuntimeError("calibrate() must be called before prediction_set()")
        return [i for i, p in enumerate(probs) if 1.0 - float(p) <= self.qhat + 1e-12]

    def is_empty(self, probs: Sequence[float]) -> bool:
        """An empty set is the conformal way of saying 'I don't know'."""
        return len(self.prediction_set(probs)) == 0


def conformal_coverage(
    probs_calib: Sequence[Sequence[float]],
    labels_calib: Sequence[int],
    probs_test: Sequence[Sequence[float]],
    labels_test: Sequence[int],
    alpha: float = 0.1,
) -> float:
    """Empirical coverage of split conformal on a held-out set."""
    cal = SplitConformal(alpha=alpha)
    cal.calibrate(probs_calib, labels_calib)
    hits = sum(1 for p, y in zip(probs_test, labels_test) if y in cal.prediction_set(p))
    return hits / max(1, len(labels_test))