"""Embodiment-agnostic skill IR and ontology compilers.

A skill is not expressed in joint angles or screen pixels.  It is expressed as

    goal + object relations + completion evidence + recovery rules

and an **ontology compiler** translates the same IR into commands for a
particular body: an arm, a GUI/API surface, or another super-agent (which is
treated as just another embodiment).  The local tests verify that one IR
compiles to all three plans and that every referenced role/op/evidence is
consistent; real-world zero-shot transfer rates are an empirical question
left to the benchmark roadmap.
"""

from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set


# ---------------------------------------------------------------------------
# IR
# ---------------------------------------------------------------------------
@dataclass
class SkillIR:
    name: str
    goal: str
    objects: List[Dict[str, Any]] = field(default_factory=list)
    preconditions: List[str] = field(default_factory=list)
    completion_evidence: List[str] = field(default_factory=list)
    recovery: List[Dict[str, Any]] = field(default_factory=list)
    constraints: List[str] = field(default_factory=list)
    params: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def roles(self) -> Set[str]:
        return {str(o.get("role")) for o in self.objects if o.get("role") is not None}

    def validate(self) -> List[str]:
        """Return a list of structural problems (empty means valid)."""
        problems: List[str] = []
        if not self.name:
            problems.append("missing name")
        if not self.goal:
            problems.append("missing goal")
        if not self.objects:
            problems.append("no object relations declared")
        seen_roles: Set[str] = set()
        for i, obj in enumerate(self.objects):
            role = obj.get("role")
            if not role:
                problems.append(f"object[{i}] has no role")
                continue
            if role in seen_roles:
                problems.append(f"duplicate role {role!r}")
            seen_roles.add(str(role))
            if not obj.get("type"):
                problems.append(f"object {role!r} has no type")
        if not self.completion_evidence:
            problems.append("no completion evidence: success would be unverifiable")
        for i, rule in enumerate(self.recovery):
            if not rule.get("on") or not rule.get("action"):
                problems.append(f"recovery[{i}] must have 'on' and 'action'")
        return problems

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SkillIR":
        kwargs: Dict[str, Any] = {}
        for f in cls.__dataclass_fields__.values():
            if f.name in d:
                kwargs[f.name] = d[f.name]
            elif f.default is not dataclasses.MISSING:
                kwargs[f.name] = f.default
            elif f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
                kwargs[f.name] = f.default_factory()  # type: ignore[misc]
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# Compiled plan
# ---------------------------------------------------------------------------
@dataclass
class CompiledStep:
    op: str
    args: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CompiledPlan:
    embodiment: str
    skill: str
    steps: List[CompiledStep] = field(default_factory=list)
    evidence: List[str] = field(default_factory=list)
    recovery: List[Dict[str, Any]] = field(default_factory=list)

    def ops(self) -> List[str]:
        return [s.op for s in self.steps]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "embodiment": self.embodiment,
            "skill": self.skill,
            "steps": [s.to_dict() for s in self.steps],
            "evidence": list(self.evidence),
            "recovery": list(self.recovery),
        }


class Ontology:
    """Base class for embodiment compilers."""

    name: str = "abstract"
    capabilities: Set[str] = set()

    def compile(self, ir: SkillIR) -> CompiledPlan:  # pragma: no cover - overridden
        raise NotImplementedError


def _roles_by_type(ir: SkillIR, *types: str) -> List[str]:
    wanted = set(types)
    return [str(o["role"]) for o in ir.objects if str(o.get("type", "")) in wanted]


class ArmOntology(Ontology):
    """Tabletop manipulation: reach -> grasp -> lift -> transport -> release -> verify."""

    name = "arm"
    capabilities = {
        "locate", "reach", "grasp", "lift", "transport", "release", "retract", "verify",
    }

    def compile(self, ir: SkillIR) -> CompiledPlan:
        target = _roles_by_type(ir, "manipulable", "target")
        if not target and ir.objects:
            target = [str(ir.objects[0]["role"])]
        dest = _roles_by_type(ir, "receptacle", "destination", "place")
        steps: List[CompiledStep] = []
        for role in target:
            steps.append(CompiledStep("locate", {"role": role}))
            steps.append(CompiledStep("reach", {"role": role}))
            steps.append(CompiledStep("grasp", {"role": role}))
            steps.append(CompiledStep("lift", {"role": role}))
        if target and dest:
            steps.append(CompiledStep("transport", {"role": target[0], "to": dest[0]}))
            steps.append(CompiledStep("release", {"role": target[0], "at": dest[0]}))
        steps.append(CompiledStep("retract", {}))
        for ev in ir.completion_evidence:
            steps.append(CompiledStep("verify", {"evidence": ev}))
        return CompiledPlan("arm", ir.name, steps, list(ir.completion_evidence), list(ir.recovery))


class GuiOntology(Ontology):
    """Desktop / API surface: find -> click -> (drag | type) -> wait -> verify."""

    name = "gui"
    capabilities = {"find_element", "click", "type", "drag", "wait_for", "verify"}

    def compile(self, ir: SkillIR) -> CompiledPlan:
        target = _roles_by_type(ir, "manipulable", "target", "control")
        if not target and ir.objects:
            target = [str(ir.objects[0]["role"])]
        dest = _roles_by_type(ir, "receptacle", "destination", "place")
        steps: List[CompiledStep] = []
        for role in target:
            steps.append(CompiledStep("find_element", {"role": role}))
            steps.append(CompiledStep("click", {"role": role}))
            if dest:
                steps.append(CompiledStep("drag", {"role": role, "to": dest[0]}))
            if ir.params.get("text") is not None:
                steps.append(CompiledStep("type", {"text": ir.params["text"]}))
        for ev in ir.completion_evidence:
            steps.append(CompiledStep("wait_for", {"evidence": ev}))
            steps.append(CompiledStep("verify", {"evidence": ev}))
        return CompiledPlan("gui", ir.name, steps, list(ir.completion_evidence), list(ir.recovery))


class SubAgentOntology(Ontology):
    """Another super-agent is simply another embodiment: delegate and collect evidence."""

    name = "subagent"
    capabilities = {"delegate", "collect", "verify", "fallback"}

    def compile(self, ir: SkillIR) -> CompiledPlan:
        steps = [
            CompiledStep("delegate", {
                "goal": ir.goal,
                "objects": ir.objects,
                "constraints": ir.constraints,
                "params": ir.params,
            }),
            CompiledStep("collect", {"expect": list(ir.completion_evidence)}),
        ]
        for ev in ir.completion_evidence:
            steps.append(CompiledStep("verify", {"evidence": ev}))
        for rule in ir.recovery:
            steps.append(CompiledStep("fallback", dict(rule)))
        return CompiledPlan("subagent", ir.name, steps, list(ir.completion_evidence), list(ir.recovery))


def validate_plan(plan: CompiledPlan, ir: SkillIR, ontology: Ontology) -> List[str]:
    """Check that a compiled plan only uses declared capabilities and declared roles."""
    problems: List[str] = []
    roles = ir.roles()
    for step in plan.steps:
        if step.op not in ontology.capabilities:
            problems.append(f"{ontology.name}: op {step.op!r} is not supported")
        for key in ("role", "to", "at"):
            if key in step.args and isinstance(step.args[key], str) and step.args[key] not in roles:
                problems.append(f"{ontology.name}: step {step.op} references unknown role {step.args[key]!r}")
    if not plan.evidence:
        problems.append(f"{ontology.name}: plan has no completion evidence")
    return problems


def compile_all(ir: SkillIR, ontologies: Optional[Sequence[Ontology]] = None) -> Dict[str, CompiledPlan]:
    """Compile one IR onto every ontology and return {embodiment: plan}."""
    onto = list(ontologies or [ArmOntology(), GuiOntology(), SubAgentOntology()])
    return {o.name: o.compile(ir) for o in onto}