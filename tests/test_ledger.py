import json
import os

from cogos.ledger import Ledger


def test_ledger_chains_and_verifies():
    led = Ledger()
    led.append("init", {"v": 1}, ts=1.0)
    led.append("gate_decision", {"approved": True}, ts=2.0)
    led.append("skill_registered", {"name": "x"}, ts=3.0)
    assert led.verify()
    assert led.entries[1].prev_hash == led.entries[0].hash
    assert led.entries[2].prev_hash == led.entries[1].hash
    assert len(led.query("gate_decision")) == 1


def test_tampering_with_history_is_detected():
    led = Ledger()
    for i in range(5):
        led.append("step", {"i": i}, ts=float(i))
    assert led.verify()
    led.entries[2].payload["i"] = 999  # rewrite the past
    assert not led.verify()
    assert led.first_invalid == 2


def test_ledger_json_roundtrip(tmp_path):
    led = Ledger()
    led.append("a", {"x": [1, 2, 3]}, ts=1.5)
    led.append("b", {"y": "中文"}, ts=2.5)
    path = tmp_path / "ledger.json"
    led.save(str(path))
    loaded = Ledger.load(str(path))
    assert loaded.verify()
    assert len(loaded.entries) == 2
    assert loaded.entries[1].payload["y"] == "中文"