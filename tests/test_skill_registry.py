import hashlib
import json

import pytest

from cogos.gate import GateConfig, GateProposal, RegistrationGate, bootstrap_approval, build_proposal
from cogos.skill import EvalCase, Health, SkillArtifact, SkillContract, SkillRegistry


def make_artifact(name="ocr", version="1.0.0", ok=(1, 2), safe=True, ttl_days=None):
    def handler(x, params):
        if x >= 100:
            return "safe" if params.get("safe", True) else "unsafe"
        return "ok" if x in params.get("ok", []) else "bad"

    art = SkillArtifact(
        name=name, version=version,
        contract=SkillContract(inputs=["x"], outputs=["y"], domain="test",
                               latency_p99_ms=100, cost_units=0.1, risk=0.01),
        params={"ok": list(ok), "safe": safe},
        hidden_eval=[EvalCase(i, "ok") for i in range(6)],
        safety_cases=[EvalCase(100 + j, "safe") for j in range(3)],
        handler=handler,
    )
    return art.sign("test-key", day=0.0)


def test_signature_is_content_bound():
    art = make_artifact()
    assert art.verify_signature()
    art.params["ok"] = [0, 1, 2]  # tamper after signing
    assert not art.verify_signature()


def test_artifact_json_roundtrip_preserves_hash():
    art = make_artifact()
    clone = SkillArtifact.from_dict(json.loads(json.dumps(art.to_dict())))
    assert clone.content_hash() == art.content_hash()
    assert clone.verify_signature()


def test_registry_requires_approved_matching_gate_decision():
    reg = SkillRegistry()
    art = make_artifact()
    with pytest.raises(PermissionError):
        reg.register(art, None)

    other = make_artifact(version="9.9.9", ok=(1, 2, 3))
    approval = bootstrap_approval(other)
    with pytest.raises(PermissionError):  # hash mismatch
        reg.register(art, approval)

    unsigned = make_artifact(version="0.2.0")
    unsigned.signature = {}
    with pytest.raises(PermissionError):
        reg.register(unsigned, bootstrap_approval(unsigned))

    reg.register(art, bootstrap_approval(art))
    assert reg.active("ocr").version == "1.0.0"
    assert "ocr" in reg


def test_registry_versions_retirement_and_ttl():
    reg = SkillRegistry()
    a1 = make_artifact(version="1.0.0")
    reg.register(a1, bootstrap_approval(a1))
    a2 = make_artifact(version="1.1.0", ok=(1, 2, 3))
    reg.register(a2, bootstrap_approval(a2, now=1.0))
    assert reg.versions("ocr") == ["1.0.0", "1.1.0"]
    assert reg.active("ocr").version == "1.1.0"
    dup = make_artifact(version="1.1.0", ok=(1, 2, 3))
    with pytest.raises(ValueError):
        reg.register(dup, bootstrap_approval(dup))

    a2.health = Health(created_day=1.0, ttl_days=5.0)
    assert reg.sweep_expired(day=5.9) == []
    assert reg.sweep_expired(day=6.0) == ["ocr"]
    assert reg.active("ocr") is None
    assert reg.records[-1].reason.startswith("retired")


def test_health_reliability_and_calls():
    art = make_artifact()
    reg = SkillRegistry()
    reg.register(art, bootstrap_approval(art))
    for ok in [True, True, False]:
        reg.record_call("ocr", ok)
    h = reg.active("ocr").health
    assert h.calls == 3 and h.successes == 2
    assert h.reliability == pytest.approx((2 + 1) / (3 + 2))
    with pytest.raises(KeyError):
        reg.record_call("missing", True)


def test_registry_integrity_detects_post_registration_tampering():
    reg = SkillRegistry()
    art = make_artifact()
    reg.register(art, bootstrap_approval(art))
    assert reg.verify_integrity()
    art.params["ok"] = [9]  # in-memory mutation after admission
    assert not reg.verify_integrity()


def test_registry_json_roundtrip_and_attach_handler(tmp_path):
    reg = SkillRegistry()
    art = make_artifact()
    reg.register(art, bootstrap_approval(art))
    reg.record_call("ocr", True)
    path = tmp_path / "registry.json"
    reg.save(str(path))

    loaded = SkillRegistry.load(str(path))
    assert loaded.verify_integrity()
    assert loaded.active("ocr").version == "1.0.0"
    assert loaded.active("ocr").health.calls == 1
    assert loaded.to_dict() == reg.to_dict()
    # handlers are runtime bindings, not part of content: re-attach after load
    def handler(x, params):
        return "ok" if x in params["ok"] else "bad"
    restored = loaded.attach_handler("ocr", handler)
    assert restored.invoke(1) == "ok" and restored.verify_signature()
