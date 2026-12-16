import math
import random

from cogos.events import EventPacket, EventPipeline, PredictiveEventizer, RingBuffer


def test_ring_buffer_keeps_latest_items():
    rb = RingBuffer(3)
    for i in range(5):
        rb.push(i)
    assert len(rb) == 3
    assert rb.snapshot() == [2, 3, 4]
    assert rb.last_n(2) == [3, 4]


def test_eventizer_is_silent_on_smooth_signal_and_fires_on_spike():
    rng = random.Random(0)
    ez = PredictiveEventizer(threshold=4.5, warmup=12)
    events = []
    for t in range(300):
        value = 20.0 + 0.01 * t + rng.gauss(0.0, 0.1)
        pkt = ez.observe("tmp", float(t), value)
        if pkt is not None:
            events.append(pkt)
    assert len(events) <= 6  # noise should rarely clear the gate (uncalibrated default)
    pkt = ez.observe("tmp", 301.0, 40.0)  # huge jump
    assert isinstance(pkt, EventPacket)
    assert pkt.source == "tmp" and pkt.surprise > 4.5
    assert 0.0 <= pkt.confidence <= 1.0


def test_pipeline_compression_ratio_on_drifting_stream():
    rng = random.Random(1)
    pipe = EventPipeline(default_threshold=5.0, buffer_size=32, eventizer_kwargs={"warmup": 12})
    events = []
    for t in range(1000):
        v = 10.0 + 0.02 * t + rng.gauss(0, 0.1)
        if t == 500:
            v += 5.0
        pkt = pipe.feed("cam", float(t), v)
        if pkt is not None:
            events.append(pkt)
    assert pipe.frames_total == 1000
    assert pipe.events_total == len(events) >= 1
    assert pipe.compression_ratio > 20.0
    # the big jump at t=500 should be detected nearby
    assert any(495 <= e.ts <= 505 for e in events)
    assert len(pipe.recent("cam", 5)) == 5


def test_threshold_calibration_returns_quantile():
    rng = random.Random(2)
    vals = [rng.gauss(0, 1) for _ in range(200)]
    ez = PredictiveEventizer(warmup=5)
    thr = ez.calibrate_threshold(vals, quantile=0.99)
    assert math.isfinite(thr)
    assert thr > 0