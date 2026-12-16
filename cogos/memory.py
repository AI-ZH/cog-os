"""Three-speed weights: fast / mid / slow memory carriers (requires NumPy).

    theta_eff(t) = theta_base + sum_i alpha_i * delta_i + W_fast(x_1..t)

* **slow**  -- a frozen linear head ``w_base`` learned once (the "cortex");
* **mid**   -- low-rank skill deltas (``MidSkillDelta``), hot-pluggable,
               versioned, and projected onto the null space of protected old
               tasks so that adding a new skill cannot move old-task outputs;
* **fast**  -- a test-time-updated associative memory (delta rule, one-shot,
               session-scoped, vanishes on power-off).

The experiment in ``experiments/exp_three_speed.py`` measures old-task
regression of naive sequential fit versus orthogonal skill deltas, and
one-shot adaptation via the fast memory.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _as_2d(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    return X.reshape(1, -1) if X.ndim == 1 else X


def fit_ridge_classifier(X: np.ndarray, y: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """Minimum-norm ridge solution for y in {-1, +1}: w = X^T (X X^T + lam I)^-1 y."""
    X = _as_2d(X)
    y = np.asarray(y, dtype=np.float64)
    n = X.shape[0]
    A = X @ X.T + lam * np.eye(n)
    alpha = np.linalg.solve(A, y)
    return X.T @ alpha


def accuracy(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    X = _as_2d(X)
    pred = np.sign(X @ np.asarray(w).reshape(-1))
    return float(np.mean(pred == np.asarray(y)))


def stable_hash(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float64).tobytes()).hexdigest()


@dataclass
class SlowBase:
    """Frozen linear head.  Once ``freeze()`` is called it refuses to change."""

    dim: int
    w: Optional[np.ndarray] = None
    frozen: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray, lam: float = 1.0) -> "SlowBase":
        if self.frozen:
            raise RuntimeError("slow base is frozen and cannot be refit online")
        self.w = fit_ridge_classifier(X, y, lam=lam)
        return self

    def freeze(self) -> "SlowBase":
        if self.w is None:
            raise RuntimeError("fit the base before freezing it")
        self.frozen = True
        return self

    def logits(self, X: np.ndarray) -> np.ndarray:
        if self.w is None:
            raise RuntimeError("slow base is not fitted")
        return _as_2d(X) @ self.w


class OrthogonalProtector:
    """Keeps a subspace spanned by protected-task data; new deltas must be orthogonal to it."""

    def __init__(self, protected_X: np.ndarray, energy: float = 1.0) -> None:
        X = _as_2d(protected_X)
        _, s, Vt = np.linalg.svd(X, full_matrices=False)
        keep = s > (s[0] * 1e-9 if len(s) else 0.0)
        B = Vt[keep].T  # row-space basis of protected data, shape (dim, r)
        if 0.0 < energy < 1.0 and B.shape[1] > 0:
            # Keep the smallest r whose captured variance reaches ``energy``.
            var = s[keep] ** 2
            cum = np.cumsum(var) / np.sum(var)
            r = int(np.searchsorted(cum, energy) + 1)
            B = B[:, :r]
        self.basis = B
        self.dim = X.shape[1]

    def project_out(self, v: np.ndarray) -> np.ndarray:
        """Remove every component of v lying in the protected subspace."""
        v = np.asarray(v, dtype=np.float64).reshape(-1)
        if self.basis.shape[1] == 0:
            return v.copy()
        return v - self.basis @ (self.basis.T @ v)

    def protected_fraction(self, v: np.ndarray) -> float:
        v = np.asarray(v, dtype=np.float64).reshape(-1)
        n = np.linalg.norm(v)
        if n == 0 or self.basis.shape[1] == 0:
            return 0.0
        proj = self.basis @ (self.basis.T @ v)
        return float(np.linalg.norm(proj) / n)


@dataclass
class MidSkillDelta:
    """A skill delta for the linear head.  Optionally restricted to a safe subspace."""

    w: np.ndarray
    skill: str = ""
    version: str = "0.1.0"
    alpha: float = 1.0
    protected_fraction: float = 0.0
    metadata: Dict[str, object] = field(default_factory=dict)

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        lam: float = 1.0,
        skill: str = "",
        protector: Optional[OrthogonalProtector] = None,
        version: str = "0.1.0",
    ) -> "MidSkillDelta":
        raw = fit_ridge_classifier(X, y, lam=lam)
        frac = 0.0
        if protector is not None:
            frac = protector.protected_fraction(raw)
            raw = protector.project_out(raw)
        return cls(w=raw, skill=skill, version=version, protected_fraction=frac)

    def logits(self, X: np.ndarray) -> np.ndarray:
        return _as_2d(X) @ self.w

    def norm(self) -> float:
        return float(np.linalg.norm(self.w))


class FastWeightMemory:
    """Delta-rule associative memory W <- W + lr * (v - W k) k^T / ||k||^2.

    Session-scoped: nothing here changes the slow base or the mid deltas, and
    the whole matrix can be discarded at power-off.
    """

    def __init__(self, dim: int, value_dim: int = 1, lr: float = 1.0, decay: float = 1.0) -> None:
        self.dim = dim
        self.value_dim = value_dim
        self.lr = float(lr)
        self.decay = float(decay)
        self.W = np.zeros((value_dim, dim), dtype=np.float64)
        self.writes = 0

    def write(self, key: np.ndarray, value: np.ndarray) -> None:
        k = np.asarray(key, dtype=np.float64).reshape(-1)
        v = np.asarray(value, dtype=np.float64).reshape(self.value_dim)
        n2 = float(k @ k)
        if n2 <= 1e-12:
            raise ValueError("zero key")
        if self.decay != 1.0:
            self.W *= self.decay
        pred = self.W @ k
        self.W += self.lr * np.outer(v - pred, k) / n2
        self.writes += 1

    def read(self, query: np.ndarray) -> np.ndarray:
        q = np.asarray(query, dtype=np.float64).reshape(-1)
        return self.W @ q

    def read_logits(self, X: np.ndarray) -> np.ndarray:
        return _as_2d(X) @ self.W.T

    def clear(self) -> None:
        self.W[:] = 0.0
        self.writes = 0


class ThreeSpeedModel:
    """Effective weight = frozen base + registered mid deltas + fast memory."""

    def __init__(self, base: SlowBase, fast: FastWeightMemory) -> None:
        if fast.value_dim != 1:
            raise ValueError("ThreeSpeedModel supports scalar (value_dim=1) projections only")
        self.base = base
        self.fast = fast
        self.deltas: List[MidSkillDelta] = []

    def register_delta(self, delta: MidSkillDelta) -> None:
        self.deltas.append(delta)

    def logits(self, X: np.ndarray, include_fast: bool = True) -> np.ndarray:
        X = _as_2d(X)
        out = self.base.logits(X).reshape(-1)
        for d in self.deltas:
            out = out + d.alpha * d.logits(X).reshape(-1)
        if include_fast:
            out = out + self.fast.read_logits(X).reshape(len(out))
        return out

    def predict(self, X: np.ndarray, include_fast: bool = True) -> np.ndarray:
        return np.sign(self.logits(X, include_fast=include_fast))

    def accuracy(self, X: np.ndarray, y: np.ndarray, include_fast: bool = True) -> float:
        return float(np.mean(self.predict(X, include_fast=include_fast) == np.asarray(y)))

    def effective_head_hash(self, include_fast: bool = False) -> str:
        w = self.base.w.copy()  # type: ignore[union-attr]
        for d in self.deltas:
            w = w + d.alpha * d.w
        if include_fast:
            w = w + self.fast.W.reshape(len(w))
        return stable_hash(w)