import numpy as np
import pytest

from cogos.memory import (
    FastWeightMemory,
    MidSkillDelta,
    OrthogonalProtector,
    SlowBase,
    ThreeSpeedModel,
    accuracy,
    fit_ridge_classifier,
    stable_hash,
)


def _subspace(dim, r, rng):
    q, _ = np.linalg.qr(rng.normal(size=(dim, r)))
    return q


def _make_data(U, w, n, rng):
    X = rng.normal(size=(n, U.shape[1])) @ U.T
    y = np.sign(X @ w)
    return X, y


def test_frozen_base_refuses_refit():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 4))
    y = np.sign(X @ np.ones(4))
    base = SlowBase(4).fit(X, y, lam=0.1)
    base.freeze()
    with pytest.raises(RuntimeError):
        base.fit(X, y)


def test_orthogonal_skill_delta_has_zero_old_task_regression():
    rng = np.random.default_rng(0)
    d, r, n = 32, 16, 400
    UA, UB = _subspace(d, r, rng), _subspace(d, r, rng)
    wA, wB = UA @ rng.normal(size=r), UB @ rng.normal(size=r)
    XA, yA = _make_data(UA, wA, n, rng)
    XB, yB = _make_data(UB, wB, n, rng)
    XA_t, yA_t = _make_data(UA, wA, 500, rng)
    XB_t, yB_t = _make_data(UB, wB, 500, rng)

    base = SlowBase(d).fit(XA, yA, lam=0.1).freeze()
    base_acc_a = accuracy(base.w, XA_t, yA_t)
    assert base_acc_a > 0.85

    naive = MidSkillDelta.fit(XB, yB, lam=0.1, skill="B")
    assert accuracy(base.w + naive.w, XA_t, yA_t) < base_acc_a - 0.05  # forgetting is real

    protector = OrthogonalProtector(XA)
    orth = MidSkillDelta.fit(XB, yB, lam=0.1, skill="B", protector=protector)
    assert accuracy(base.w + orth.w, XA_t, yA_t) == pytest.approx(base_acc_a)  # zero drop
    # the protected fraction of the naive update was actually removed
    assert orth.protected_fraction == pytest.approx(protector.protected_fraction(
        fit_ridge_classifier(XB, yB, lam=0.1)))
    # ...while the new task still improves over the frozen base
    assert accuracy(base.w + orth.w, XB_t, yB_t) > accuracy(base.w, XB_t, yB_t)
    # protected outputs are bit-identical
    assert np.allclose(XA_t @ (base.w + orth.w), XA_t @ base.w)


def test_three_speed_effective_weight_and_fast_memory():
    rng = np.random.default_rng(1)
    d = 16
    base = SlowBase(d).fit(rng.normal(size=(100, d)), rng.choice([-1.0, 1.0], size=100), lam=0.5).freeze()
    fast = FastWeightMemory(d, lr=1.0)
    model = ThreeSpeedModel(base, fast)
    h0 = model.effective_head_hash(include_fast=False)

    # 8 one-shot keys the base classifies wrongly
    keys, vals = [], []
    while len(keys) < 8:
        k = rng.normal(size=d)
        v = float(rng.choice([-1.0, 1.0]))
        if np.sign(k @ base.w) != v:
            keys.append(k / np.linalg.norm(k))
            vals.append(v)
    keys_arr = np.array(keys)
    assert model.accuracy(keys_arr, np.array(vals), include_fast=False) == 0.0
    for k, v in zip(keys, vals):
        fast.write(k, np.array([v]))
    assert model.accuracy(keys_arr, np.array(vals)) == 1.0
    # slow base untouched by fast writes
    assert model.effective_head_hash(include_fast=False) == h0
    fast.clear()
    assert model.accuracy(keys_arr, np.array(vals)) == 0.0


def test_stable_hash_changes_with_weights():
    a = np.zeros(4)
    b = np.zeros(4)
    b[0] = 1.0
    assert stable_hash(a) == stable_hash(np.zeros(4))
    assert stable_hash(a) != stable_hash(b)


def test_three_speed_rejects_multi_value_fast_memory():
    rng = np.random.default_rng(0)
    base = SlowBase(4).fit(rng.normal(size=(20, 4)), rng.choice([-1.0, 1.0], size=20), lam=0.5).freeze()
    with pytest.raises(ValueError):
        ThreeSpeedModel(base, FastWeightMemory(4, value_dim=2))
