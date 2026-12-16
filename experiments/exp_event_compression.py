"""Supporting A — Predictive-surprise event compression on a synthetic sensor stream.

A 20,000-frame stream (30 fps, ~11 minutes) of a slowly drifting sensor with
Gaussian noise and 15 injected single-frame anomalies.  A Holt predictor with
calibrated Gaussian surprise threshold decides which frames become events.

We report compression ratio, anomaly recall (±2 frames) and false-alarm rate
for several calibration quantiles, and compare against the raw-frame baseline.

Run:  python experiments/exp_event_compression.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cogos.events import EventPipeline, PredictiveEventizer  # noqa: E402
from experiments._common import format_table, save_figure, save_json  # noqa: E402

FS = 30
N_FRAMES = 20000
N_ANOMALIES = 15
NOISE = 0.05
QUANTILES = [0.99, 0.995, 0.999, 0.9995]
WINDOW = 2  # frames


def make_stream(seed: int = 0):
    rng = np.random.default_rng(seed)
    t = np.arange(N_FRAMES)
    signal = 20.0 + 3.0 * np.sin(2 * np.pi * t / 3600.0) + 0.002 * t
    signal = signal + rng.normal(0.0, NOISE, N_FRAMES)
    anomaly_times = np.sort(rng.choice(np.arange(600, N_FRAMES - 200, 400), size=N_ANOMALIES, replace=False))
    amplitudes = rng.uniform(1.2, 4.0, size=N_ANOMALIES) * rng.choice([-1.0, 1.0], size=N_ANOMALIES)
    signal[anomaly_times] += amplitudes
    clean = 20.0 + rng.normal(0.0, NOISE, 4000)  # independent warm-up stream
    return signal, anomaly_times, clean


def run_config(signal, anomaly_times, clean, quantile: float) -> dict:
    calibrator = PredictiveEventizer(warmup=12)
    threshold = calibrator.calibrate_threshold(clean, quantile=quantile)
    pipe = EventPipeline(default_threshold=threshold, buffer_size=128, eventizer_kwargs={"warmup": 12})
    events = []
    for t in range(N_FRAMES):
        pkt = pipe.feed("sensor", float(t), float(signal[t]))
        if pkt is not None:
            events.append((t, pkt.surprise))
    event_times = np.array([t for t, _ in events], dtype=int)

    hits = 0
    for a in anomaly_times:
        if np.any(np.abs(event_times - a) <= WINDOW):
            hits += 1
    near_anomaly = np.zeros(len(event_times), dtype=bool)
    for a in anomaly_times:
        near_anomaly |= np.abs(event_times - a) <= WINDOW
    false_alarms = int((~near_anomaly).sum())
    return {
        "quantile": quantile,
        "threshold_nats": float(threshold),
        "events": len(events),
        "compression_ratio": N_FRAMES / max(1, len(events)),
        "recall": hits / len(anomaly_times),
        "hits": hits,
        "anomalies": int(len(anomaly_times)),
        "false_alarms": false_alarms,
        "false_alarms_per_1000_frames": false_alarms / N_FRAMES * 1000.0,
        "mean_detection_surprise": float(np.mean([s for _, s in events])) if events else 0.0,
    }


def main() -> dict:
    signal, anomaly_times, clean = make_stream(seed=0)
    rows = []
    results = []
    for q in QUANTILES:
        r = run_config(signal, anomaly_times, clean, q)
        results.append(r)
        rows.append((q, f"{r['threshold_nats']:.2f}", r["events"], f"{r['compression_ratio']:.0f}x",
                     f"{r['recall']:.2f}", f"{r['false_alarms_per_1000_frames']:.2f}"))

    baseline = {"frames": N_FRAMES, "raw_bytes_per_frame": 1920 * 1080 * 3,
                "raw_MB": N_FRAMES * 1920 * 1080 * 3 / 1e6}
    out = {"params": {"FS": FS, "N_FRAMES": N_FRAMES, "N_ANOMALIES": N_ANOMALIES, "NOISE": NOISE},
           "configs": results, "raw_baseline": baseline}
    save_json("event_compression", out)
    print(format_table(["quantile", "threshold_nats", "events", "compression", "recall", "FA/1000f"], rows))
    print(f"raw 1080p@30fps stream equivalent: {baseline['raw_MB']:.0f} MB in this window")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        best = results[2]  # 0.999
        fig, ax = plt.subplots(figsize=(10, 3.4))
        t = np.arange(N_FRAMES)
        ax.plot(t, signal, lw=0.5, color="gray", label="sensor stream (20k frames)")
        calibrator = PredictiveEventizer(warmup=12)
        thr = calibrator.calibrate_threshold(clean, quantile=0.999)
        pipe = EventPipeline(default_threshold=thr, buffer_size=8, eventizer_kwargs={"warmup": 12})
        ev_t, ev_s = [], []
        for i in range(N_FRAMES):
            pkt = pipe.feed("sensor", float(i), float(signal[i]))
            if pkt is not None:
                ev_t.append(i)
                ev_s.append(pkt.surprise)
        ax.scatter(ev_t, signal[ev_t], s=18, color="crimson", zorder=3,
                   label=f"events ({len(ev_t)} -> {N_FRAMES/len(ev_t):.0f}x compression)")
        ax.set_xlabel("frame (30 fps)")
        ax.set_ylabel("sensor value")
        ax.set_title("Predictive-surprise eventization: almost all frames stay silent")
        ax.legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        save_figure(fig, "event_compression.png")
        plt.close(fig)
    except Exception as exc:  # pragma: no cover
        print("figure skipped:", exc)
    return out


if __name__ == "__main__":
    main()