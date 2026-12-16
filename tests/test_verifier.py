import math
import random

import pytest

from cogos.verifier import (
    ConfidenceCalibrator,
    EnsembleVerifier,
    SplitConformal,
    accept_rates,
    brier_score,
    conformal_coverage,
    error_given_accepted,
    expected_calibration_error,
    precision_curve,
    threshold_quality,
)


def test_precision_curve_and_threshold():
    a, b = 0.9, 0.3
    qs = threshold_quality(a, b, k=1)
    assert qs == pytest.approx(b / (a + b))
    assert precision_curve(qs, a, b) == pytest.approx(0.5)
    assert precision_curve(0.9, a, b) > 0.5
    assert precision_curve(0.05, a, b) < 0.5
    # precision is increasing in q
    assert precision_curve(0.5, a, b) > precision_curve(0.2, a, b)


def test_ensemble_pushes_threshold_down_exponentially():
    a, b = 0.9, 0.3
    thresholds = [threshold_quality(a, b, k=k) for k in range(1, 4)]
    assert thresholds[0] == pytest.approx(0.25)
    assert thresholds[1] == pytest.approx(0.09 / (0.81 + 0.09))
    assert thresholds[2] == pytest.approx(0.027 / (0.729 + 0.027))
    assert thresholds[0] > thresholds[1] > thresholds[2]
    # each added independent judge shrinks the threshold by more than half here (b/a = 1/3)
    assert thresholds[1] < 0.5 * thresholds[0]
    assert thresholds[2] < 0.5 * thresholds[1]


def test_error_given_accepted_matches_precision():
    for pi in [0.1, 0.4, 0.8]:
        assert error_given_accepted(pi, 0.9, 0.2) == pytest.approx(1 - precision_curve(pi, 0.9, 0.2))


def test_ensemble_verifier_unanimous_vs_majority():
    judges = [lambda t, c: c != "bad"] * 3
    unanimous = EnsembleVerifier(judges, policy="unanimous")
    assert unanimous.accept(None, "good").accepted
    majority = EnsembleVerifier([lambda t, c: True, lambda t, c: True, lambda t, c: False], policy="majority")
    assert majority.accept(None, "x").accepted
    assert majority.k == 3
    with pytest.raises(ValueError):
        EnsembleVerifier([])


def test_calibration_reduces_ece_on_miscalibrated_scores():
    rng = random.Random(0)
    overconfident = [min(1.0, rng.uniform(0.55, 1.0)) for _ in range(400)]
    correct = [rng.random() < (0.5 + 0.35 * s) for s in overconfident]  # confidence exceeds accuracy
    cal = ConfidenceCalibrator(n_bins=10).fit(overconfident[:200], correct[:200])
    raw_ece = expected_calibration_error(overconfident[200:], correct[200:])
    cal_scores = [cal.transform(s) for s in overconfident[200:]]
    cal_ece = expected_calibration_error(cal_scores, correct[200:])
    assert cal_ece < raw_ece
    assert brier_score(cal_scores, correct[200:]) <= brier_score(overconfident[200:], correct[200:]) + 0.05


def test_conformal_coverage_on_synthetic_multiclass():
    rng = random.Random(42)
    k = 4
    data = []
    for _ in range(2000):
        logits = [rng.gauss(0, 1) for _ in range(k)]
        label = rng.randrange(k)
        logits[label] += 0.8  # weak signal
        m = max(logits)
        exps = [math.exp(l - m) for l in logits]
        z = sum(exps)
        probs = [e / z for e in exps]
        data.append((probs, label))
    calib, test = data[:1000], data[1000:]
    cov = conformal_coverage(
        [p for p, _ in calib], [y for _, y in calib],
        [p for p, _ in test], [y for _, y in test], alpha=0.1,
    )
    assert cov >= 0.86  # target >= 0.90 up to finite-sample fluctuation
    sc = SplitConformal(alpha=0.1).calibrate([p for p, _ in calib], [y for _, y in calib])
    assert sc is not None


def test_split_conformal_small_calibration_returns_infinite_quantile():
    # ceil((n+1)(1-alpha)) > n  =>  the only valid threshold is +inf (full label set).
    cal = SplitConformal(alpha=0.01)
    qhat = cal.calibrate([[0.7, 0.3], [0.6, 0.4]], [0, 1])
    assert math.isinf(qhat)
    assert cal.prediction_set([0.5, 0.5]) == [0, 1]
    # normal regime: finite quantile
    cal2 = SplitConformal(alpha=0.1)
    q2 = cal2.calibrate([[0.9, 0.1]] * 50, [0] * 50)
    assert math.isfinite(q2)
