"""Dream foundry: offline supervision from an uncertain world model + verifiers.

Rule (uncertainty gate):

    accept a dreamed trajectory  iff  std_k f_k(z, a) < eps_var
                                  and  verifier_score(trajectory) > eps_verifier

Only learn where the ensemble of world models agrees and an independent
verifier believes the dream is good.  Everything else is noise that would
train the agent to hallucinate.  (Reference implementation: a small NumPy
ensemble of linear transition models; production systems swap in a video /
latent world model behind the same ``predict`` interface.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

try:  # pragma: no cover - import guard
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]


@dataclass
class DreamGateConfig:
    eps_var: float = 0.05          # max ensemble std (in state units) to trust a dream
    eps_verifier: float = 0.6      # min verifier score in [0, 1]

    def accept(self, ensemble_std: float, verifier_score: float) -> bool:
        return ensemble_std < self.eps_var and verifier_score > self.eps_verifier


def gate_rollouts(
    stds: Sequence[float], verifier_scores: Sequence[float], config: Optional[DreamGateConfig] = None
) -> List[bool]:
    """Vectorised acceptance decisions for a batch of candidate dreams."""
    cfg = config or DreamGateConfig()
    if len(stds) != len(verifier_scores):
        raise ValueError("stds and verifier_scores must have equal length")
    return [cfg.accept(s, v) for s, v in zip(stds, verifier_scores)]


class LinearWorldModelEnsemble:
    """Bootstrap ensemble of linear dynamics models  s' = W [s, a] + b."""

    def __init__(self, state_dim: int, action_dim: int = 1, n_models: int = 5, lam: float = 1e-2, seed: int = 0) -> None:
        if np is None:  # pragma: no cover
            raise ImportError("cogos.dream.LinearWorldModelEnsemble requires numpy")
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.n_models = int(n_models)
        self.lam = float(lam)
        self.rng = np.random.default_rng(seed)
        self.models: List[np.ndarray] = []

    def _features(self, S: np.ndarray, A: np.ndarray) -> np.ndarray:
        S = np.asarray(S, dtype=np.float64)
        A = np.asarray(A, dtype=np.float64)
        if A.ndim == 1:
            A = A.reshape(-1, 1)
        return np.hstack([S, A, np.ones((len(S), 1))])

    def fit(self, S: np.ndarray, A: np.ndarray, S_next: np.ndarray) -> "LinearWorldModelEnsemble":
        Phi = self._features(S, A)
        Y = np.asarray(S_next, dtype=np.float64)
        n = len(Phi)
        d = Phi.shape[1]
        self.models = []
        for _ in range(self.n_models):
            idx = self.rng.integers(0, n, size=n)  # bootstrap resample
            P = Phi[idx]
            W = np.linalg.solve(P.T @ P + self.lam * np.eye(d), P.T @ Y[idx])
            self.models.append(W)
        return self

    def predict(self, s: np.ndarray, a: np.ndarray) -> Tuple[np.ndarray, float]:
        """Return (mean next state, ensemble std) for one state-action pair."""
        if not self.models:
            raise RuntimeError("fit the ensemble before predicting")
        s = np.asarray(s, dtype=np.float64).reshape(1, -1)
        a = np.asarray(a, dtype=np.float64).reshape(-1)
        if a.size == 0:
            a = np.zeros(self.action_dim)
        phi = self._features(s, a.reshape(1, -1))[0]
        preds = np.stack([phi @ W for W in self.models])  # (K, state_dim)
        return preds.mean(axis=0), float(np.sqrt(np.mean(np.var(preds, axis=0))))