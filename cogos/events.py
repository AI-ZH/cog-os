"""L0 perception: predictive-surprise event pipeline.

Design rule (architecture §2.1): never feed raw sensor streams into the
deliberator.  A lightweight per-source predictor consumes every frame; only
frames whose prediction error is surprising become :class:`EventPacket`
objects.  A 1080p@30fps stream is ~186 MB/s raw; a properly tuned predictor
turns almost all of it into silence.

This module is deliberately dependency-free.  The reference predictor is a
Holt linear-trend smoother with an online residual variance estimate; the
surprise is the Gaussian negative log-likelihood

    surprise(o_t) = -log p(o_t | o_<t)  (Gaussian with online mean/variance)

A production deployment swaps ``PredictiveEventizer`` for a learned world
model with the same ``observe(source, ts, value) -> EventPacket | None``
interface.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Deque, Dict, Iterable, List, Optional


@dataclass
class EventPacket:
    """Structured event: who, where, changed-what, how-surprising, confidence."""

    ts: float
    source: str
    kind: str
    surprise: float
    confidence: float
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RingBuffer:
    """Fixed-capacity buffer that keeps the most recent ``capacity`` items.

    Multi-rate ring buffers let any timeline be replayed retrospectively when
    the deliberator asks "what just happened?" without storing the whole stream.
    """

    def __init__(self, capacity: int = 256) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self._items: Deque[Any] = deque(maxlen=self.capacity)

    def push(self, item: Any) -> None:
        self._items.append(item)

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self):
        return iter(self._items)

    def snapshot(self) -> List[Any]:
        return list(self._items)

    def last_n(self, n: int) -> List[Any]:
        if n <= 0:
            return []
        return list(self._items)[-n:]


class PredictiveEventizer:
    """Per-source Holt smoother + online Gaussian surprise gate.

    Parameters
    ----------
    alpha, beta:
        Holt level / trend smoothing factors (0 < alpha, beta <= 1).
    threshold:
        Surprise (nats) above which an event is emitted.  Use
        :meth:`calibrate_threshold` on a warm-up stream to pick an empirical
        high quantile instead of guessing.
    warmup:
        Number of frames consumed before events may be emitted (the predictor
        must see a source before it can be surprised by it).
    min_sigma:
        Floor on the residual standard deviation to avoid dividing by zero.
    """

    def __init__(
        self,
        alpha: float = 0.35,
        beta: float = 0.12,
        threshold: float = 4.5,
        warmup: int = 12,
        min_sigma: float = 1e-6,
    ) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError("alpha must be in (0, 1]")
        if not (0.0 <= beta <= 1.0):
            raise ValueError("beta must be in [0, 1]")
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.threshold = float(threshold)
        self.warmup = int(warmup)
        self.min_sigma = float(min_sigma)

        self.n_frames = 0
        self.n_events = 0
        self._level: Optional[float] = None
        self._trend: float = 0.0
        self._var: float = 0.0  # EMA of squared residuals
        self._last_surprise: float = 0.0

    # ------------------------------------------------------------------ maths
    def _forecast(self) -> float:
        assert self._level is not None
        return self._level + self._trend

    def _update_variance(self, residual: float) -> None:
        # Exponentially weighted variance with the same horizon as the level.
        lam = min(0.98, max(0.5, 1.0 - self.alpha))
        self._var = lam * self._var + (1.0 - lam) * residual * residual

    def _gaussian_nll(self, residual: float) -> float:
        sigma = max(math.sqrt(max(self._var, 0.0)), self.min_sigma)
        return 0.5 * (residual / sigma) ** 2 + math.log(sigma) + 0.5 * math.log(2.0 * math.pi)

    def predict_next(self) -> Optional[float]:
        """Return the point forecast for the next frame (``None`` before warm-up)."""
        if self._level is None:
            return None
        return self._forecast()

    # ---------------------------------------------------------------- observe
    def observe(
        self,
        source: str,
        ts: float,
        value: float,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Optional[EventPacket]:
        """Consume one frame.  Returns an :class:`EventPacket` iff surprised."""
        self.n_frames += 1
        value = float(value)

        if self._level is None:
            self._level = value
            self._trend = 0.0
            self._var = 0.0
            self._last_surprise = 0.0
            return None

        forecast = self._forecast()
        residual = value - forecast
        nll = self._gaussian_nll(residual)
        self._last_surprise = nll

        # Update Holt smoother (only with data; predictors learn from every frame).
        new_level = self.alpha * value + (1.0 - self.alpha) * (self._level + self._trend)
        new_trend = self.beta * (new_level - self._level) + (1.0 - self.beta) * self._trend
        self._level, self._trend = new_level, new_trend
        if self.n_frames > 1:
            self._update_variance(residual)

        if self.n_frames <= self.warmup:
            return None

        if nll > self.threshold:
            self.n_events += 1
            # Confidence rises with the margin by which the surprise clears the gate.
            confidence = 1.0 - math.exp(-(nll - self.threshold) / max(self.threshold, 1e-9))
            payload: Dict[str, Any] = {
                "value": value,
                "forecast": forecast,
                "residual": residual,
                "nll": nll,
            }
            if meta:
                payload.update(meta)
            packet = EventPacket(
                ts=float(ts),
                source=source,
                kind="anomaly" if residual > 0 else "drop",
                surprise=float(nll),
                confidence=float(confidence),
                payload=payload,
            )
            return packet
        return None

    # ---------------------------------------------------------------- helpers
    def calibrate_threshold(self, values: Iterable[float], quantile: float = 0.995) -> float:
        """Pick a threshold from a warm-up stream: the given quantile of NLLs.

        The stream is consumed only for calibration; call :meth:`reset`
        afterwards before live use.
        """
        if not (0.0 < quantile < 1.0):
            raise ValueError("quantile must be in (0, 1)")
        nlls: List[float] = []
        for i, v in enumerate(values):
            before = self.n_events
            self.threshold = float("inf")
            self.observe("calibration", float(i), float(v))
            if self.n_frames > self.warmup:
                nlls.append(self._last_surprise)
            self.n_events = before
        if not nlls:
            return self.threshold
        nlls.sort()
        idx = min(len(nlls) - 1, max(0, int(math.ceil(quantile * len(nlls))) - 1))
        self.threshold = float(nlls[idx])
        return self.threshold

    def reset(self) -> None:
        self.n_frames = 0
        self.n_events = 0
        self._level = None
        self._trend = 0.0
        self._var = 0.0
        self._last_surprise = 0.0


class EventPipeline:
    """Multi-source event pipeline with per-source predictors and ring buffers."""

    def __init__(
        self,
        default_threshold: float = 4.5,
        buffer_size: int = 256,
        eventizer_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.default_threshold = float(default_threshold)
        self.buffer_size = int(buffer_size)
        self.eventizer_kwargs = dict(eventizer_kwargs or {})
        self._eventizers: Dict[str, PredictiveEventizer] = {}
        self._rings: Dict[str, RingBuffer] = {}
        self.ring = RingBuffer(buffer_size)  # global event log
        self.frames_total = 0
        self.events_total = 0

    def eventizer(self, source: str) -> PredictiveEventizer:
        if source not in self._eventizers:
            self._eventizers[source] = PredictiveEventizer(
                threshold=self.default_threshold, **self.eventizer_kwargs
            )
            self._rings[source] = RingBuffer(self.buffer_size)
        return self._eventizers[source]

    def feed(
        self,
        source: str,
        ts: float,
        value: float,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Optional[EventPacket]:
        ez = self.eventizer(source)
        self._rings[source].push((float(ts), float(value)))
        self.frames_total += 1
        packet = ez.observe(source, ts, value, meta=meta)
        if packet is not None:
            self.events_total += 1
            self.ring.push(packet)
        return packet

    def recent(self, source: str, n: int = 32) -> List[Any]:
        """Replay the last ``n`` raw frames of a source (retrospective context)."""
        ring = self._rings.get(source)
        if ring is None:
            return []
        return ring.last_n(n)

    @property
    def compression_ratio(self) -> float:
        if self.events_total == 0:
            return float("inf") if self.frames_total > 0 else 1.0
        return self.frames_total / self.events_total