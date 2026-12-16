import json

import pytest

from cogos.exchange import (
    aggregate_rule_deltas,
    audit_package,
    clip_delta,
    package_content_hash,
)
from cogos.ir import (
    ArmOntology,
    GuiOntology,
    SkillIR,
    SubAgentOntology,
    compile_all,
    validate_plan,
)


def sample_ir():
    return SkillIR(
        name="put_cup_on_coaster",
        goal="把杯子放到杯垫上",
        objects=[
            {"role": "cup", "type": "manipulable", "relation": "on(table)"},
            {"role": "coaster", "type": "receptacle", "relation": "on(table)"},
        ],
        preconditions=["gripper_empty", "cup_visible"],
        completion_evidence=["grasp_sensor:holding", "vision:cup_on_coaster"],
        recovery=[{"on": "not_grasped", "action": "retry_grasp", "max_retries": 2}],
        constraints=["do_not_break_cup"],
        params={"text": None},
    )


def test_ir_validation():
    ir = sample_ir()
    assert ir.validate() == []
    bad = SkillIR(name="x", goal="y", objects=[{"role": "a", "type": "t"}, {"role": "a", "type": "t"}],
                  completion_evidence=[])
    problems = bad.validate()
    assert any("duplicate role" in p for p in problems)
    assert any("completion evidence" in p for p in problems)


def test_same_ir_compiles_to_three_embodiments():
    ir = sample_ir()
    plans = compile_all(ir)
    assert set(plans) == {"arm", "gui", "subagent"}
    assert "grasp" in plans["arm"].ops() and "release" in plans["arm"].ops()
    assert "drag" in plans["gui"].ops() and "click" in plans["gui"].ops()
    assert "delegate" in plans["subagent"].ops() and "verify" in plans["subagent"].ops()
    for name, plan in plans.items():
        onto = {"arm": ArmOntology(), "gui": GuiOntology(), "subagent": SubAgentOntology()}[name]
        assert validate_plan(plan, ir, onto) == []
    # every plan keeps all completion evidence as explicit checks
    for plan in plans.values():
        assert plan.evidence == ir.completion_evidence


def test_validate_plan_catches_bad_op_and_unknown_role():
    ir = sample_ir()
    plan = ArmOntology().compile(ir)
    plan.steps.append(type(plan.steps[0])("teleport", {"role": "cup"}))
    plan.steps.append(type(plan.steps[0])("reach", {"role": "ghost"}))
    problems = validate_plan(plan, ir, ArmOntology())
    assert any("teleport" in p for p in problems)
    assert any("ghost" in p for p in problems)


def test_ir_json_roundtrip():
    ir = sample_ir()
    clone = SkillIR.from_dict(json.loads(json.dumps(ir.to_dict())))
    assert clone.to_dict() == ir.to_dict()


def good_package():
    pkg = {
        "name": "meter_reader", "version": "0.2.0",
        "signer": "peer-A", "license": "MIT",
        "evaluations": {"hidden_pass_rate": 0.9, "hidden_cases": 60, "safety_violations": 0, "old_task_drop": 0.0},
        "provenance": {"audited": True, "source": "offline-exchange"},
    }
    pkg["content_hash"] = package_content_hash(pkg)
    return pkg


def test_audit_package_accepts_clean_and_rejects_risky():
    pkg = good_package()
    res = audit_package(pkg)
    assert res.passed, res.reasons

    bad = dict(pkg)
    bad["provenance"] = {"audited": False}
    assert not audit_package(bad).passed

    bad2 = dict(pkg)
    bad2["evaluations"] = dict(pkg["evaluations"], safety_violations=1)
    assert any("safety" in r for r in audit_package(bad2).reasons)

    bad3 = dict(pkg)
    bad3["evaluations"] = dict(pkg["evaluations"], old_task_drop=0.1)
    assert any("old_task_drop" in r for r in audit_package(bad3).reasons)


def test_clip_and_aggregate_rule_deltas():
    assert clip_delta([3.0, 4.0], 5.0) == pytest.approx([3.0, 4.0])
    clipped = clip_delta([6.0, 8.0], 1.0)
    assert pytest.approx(sum(x * x for x in clipped)) == 1.0

    local = [1.0, 0.0]
    peers = [[0.0, 1.0], [1.0, 1.0]]
    agg = aggregate_rule_deltas(local, peers, max_norm=10.0)
    assert agg == pytest.approx([2 / 3, 2 / 3])
    # clipping still bounds the merged delta
    big = aggregate_rule_deltas([100.0, 0.0], [[0.0, 100.0]], max_norm=1.0)
    assert sum(x * x for x in big) <= 1.0 + 1e-9


def test_audit_rejects_tampered_payload_under_old_hash():
    pkg = good_package()
    tampered = dict(pkg)
    tampered["evaluations"] = dict(pkg["evaluations"], hidden_pass_rate=0.99)
    res = audit_package(tampered)
    assert not res.passed
    assert any("does not match" in r for r in res.reasons)
    # once the hash is recomputed the package is internally consistent again
    tampered["content_hash"] = package_content_hash(tampered)
    assert audit_package(tampered).passed


def test_audit_handles_malformed_numeric_fields_without_crashing():
    pkg = good_package()
    pkg["evaluations"] = {"hidden_pass_rate": "not-a-number", "old_task_drop": "x",
                          "hidden_cases": "z", "safety_violations": 0}
    pkg["content_hash"] = package_content_hash(pkg)
    res = audit_package(pkg)
    assert not res.passed and len(res.reasons) >= 3
    pkg2 = good_package()
    pkg2["evaluations"] = ["not", "a", "dict"]
    pkg2["content_hash"] = package_content_hash(pkg2)
    assert not audit_package(pkg2).passed
