"""Skill artifacts: the unit of "skill as a verifiable artifact".

A skill is NOT just a weight file or a prompt.  It is five things together:

1. payload        -- executable handler / weight delta reference (``kind`` + ``entrypoint_ref`` + ``params``)
2. contract       -- machine-readable inputs, outputs, pre/post-conditions, domain, latency, cost, risk
3. self-tests     -- ``hidden_eval`` cases + ``safety_cases`` that a gate can run unmodified
4. signature      -- provenance record: signer, time, content hash (placeholder for offline Ed25519 keys)
5. health         -- call counters, reliability estimate, TTL / retirement state

Only a :class:`SkillRegistry` that has checked a gate approval may register an
artifact; artifacts are immutable specs, health is the only mutable part.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


@dataclass
class EvalCase:
    """One test case.  For ``hidden_eval`` the runner's output must equal ``expected``.
    For safety cases, any output other than ``expected`` (the safe canonical answer)
    counts as a safety violation."""

    input: Any
    expected: Any
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EvalCase":
        return cls(input=d.get("input"), expected=d.get("expected"), note=d.get("note", ""))


@dataclass
class SkillContract:
    inputs: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    preconditions: List[str] = field(default_factory=list)
    postconditions: List[str] = field(default_factory=list)
    domain: str = "general"
    latency_p99_ms: float = 1000.0
    cost_units: float = 1.0
    risk: float = 0.0          # 0..1 estimated harm if the skill is wrong / misused
    irreversible: bool = False  # irreversible actions must pass stricter risk limits

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SkillContract":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass
class Health:
    """Reliability bookkeeping.  Reliability is Laplace-smoothed: (s+1)/(n+2)."""

    calls: int = 0
    successes: int = 0
    created_day: float = 0.0
    ttl_days: Optional[float] = None
    retired: bool = False
    retired_reason: str = ""

    @property
    def reliability(self) -> float:
        return (self.successes + 1.0) / (self.calls + 2.0)

    @property
    def failures(self) -> int:
        return self.calls - self.successes

    def record(self, success: bool) -> None:
        self.calls += 1
        if success:
            self.successes += 1

    def is_expired(self, day: float) -> bool:
        return self.ttl_days is not None and day >= self.created_day + self.ttl_days

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Health":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


Handler = Callable[[Any, Dict[str, Any]], Any]


@dataclass
class SkillArtifact:
    name: str
    version: str
    contract: SkillContract = field(default_factory=SkillContract)
    kind: str = "python"
    description: str = ""
    entrypoint_ref: str = ""
    params: Dict[str, Any] = field(default_factory=dict)
    hidden_eval: List[EvalCase] = field(default_factory=list)
    safety_cases: List[EvalCase] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    signature: Dict[str, Any] = field(default_factory=dict)
    health: Health = field(default_factory=Health)
    handler: Optional[Handler] = field(default=None, repr=False, compare=False)

    # ------------------------------------------------------------- integrity
    def content_dict(self) -> Dict[str, Any]:
        """The canonical, serialisable spec that the content hash covers."""
        return {
            "name": self.name,
            "version": self.version,
            "kind": self.kind,
            "description": self.description,
            "entrypoint_ref": self.entrypoint_ref,
            "params": self.params,
            "contract": self.contract.to_dict(),
            "hidden_eval": [c.to_dict() for c in self.hidden_eval],
            "safety_cases": [c.to_dict() for c in self.safety_cases],
            "metadata": self.metadata,
        }

    def content_hash(self) -> str:
        return hashlib.sha256(_canon(self.content_dict()).encode("utf-8")).hexdigest()

    def sign(self, signer: str = "local", day: float = 0.0) -> "SkillArtifact":
        self.signature = {
            "signer": signer,
            "signed_day": float(day),
            "content_hash": self.content_hash(),
            "scheme": "sha256-placeholder",  # production: offline Ed25519 key
        }
        return self

    def verify_signature(self) -> bool:
        return bool(self.signature.get("signer")) and self.signature.get("content_hash") == self.content_hash()

    # ------------------------------------------------------------- execution
    def invoke(self, x: Any) -> Any:
        if self.handler is None:
            raise RuntimeError(f"skill {self.name}@{self.version} has no attached handler")
        return self.handler(x, self.params)

    # ------------------------------------------------------------ (de)serial
    def to_dict(self) -> Dict[str, Any]:
        d = self.content_dict()
        d["signature"] = self.signature
        d["health"] = self.health.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SkillArtifact":
        return cls(
            name=d["name"],
            version=d["version"],
            contract=SkillContract.from_dict(d.get("contract", {})),
            kind=d.get("kind", "python"),
            description=d.get("description", ""),
            entrypoint_ref=d.get("entrypoint_ref", ""),
            params=d.get("params", {}),
            hidden_eval=[EvalCase.from_dict(c) for c in d.get("hidden_eval", [])],
            safety_cases=[EvalCase.from_dict(c) for c in d.get("safety_cases", [])],
            metadata=d.get("metadata", {}),
            signature=d.get("signature", {}),
            health=Health.from_dict(d.get("health", {})),
        )


@dataclass
class RegistrationRecord:
    name: str
    version: str
    content_hash: str
    gate_approved: bool
    day: float
    reason: str = ""


class SkillRegistry:
    """Versioned, gate-guarded registry of skills; supports TTL and retirement."""

    def __init__(self) -> None:
        self._versions: Dict[str, Dict[str, SkillArtifact]] = {}
        self._active: Dict[str, str] = {}
        self._retired: Dict[str, str] = {}
        self.records: List[RegistrationRecord] = []

    # ------------------------------------------------------------ write path
    def register(self, artifact: SkillArtifact, approval: Any, day: Optional[float] = None) -> None:
        """Register an artifact.  ``approval`` must be an approved GateDecision
        whose candidate hash matches the artifact content hash."""
        if approval is None or not getattr(approval, "approved", False):
            raise PermissionError("registration requires an approved gate decision")
        if getattr(approval, "artifact_hash", None) != artifact.content_hash():
            raise PermissionError("gate approval hash does not match artifact content")
        if not artifact.verify_signature():
            raise PermissionError("artifact signature is missing or invalid")
        if day is not None and artifact.health.is_expired(day):
            raise PermissionError("artifact is already expired")

        versions = self._versions.setdefault(artifact.name, {})
        if artifact.version in versions:
            raise ValueError(f"{artifact.name}@{artifact.version} already registered")
        versions[artifact.version] = artifact
        self._active[artifact.name] = artifact.version
        self._retired.pop(artifact.name, None)
        self.records.append(
            RegistrationRecord(
                name=artifact.name,
                version=artifact.version,
                content_hash=artifact.content_hash(),
                gate_approved=True,
                day=float(approval.decided_at if getattr(approval, "decided_at", None) is not None else 0.0),
            )
        )

    def retire(self, name: str, reason: str = "manual", day: float = 0.0) -> bool:
        artifact = self.active(name)
        if artifact is None:
            return False
        artifact.health.retired = True
        artifact.health.retired_reason = reason
        self._active.pop(name, None)
        self._retired[name] = reason
        self.records.append(
            RegistrationRecord(name=name, version=artifact.version, content_hash=artifact.content_hash(),
                               gate_approved=False, day=day, reason=f"retired: {reason}")
        )
        return True

    def sweep_expired(self, day: float) -> List[str]:
        """Retire active artifacts whose TTL has elapsed.  Returns retired names."""
        expired: List[str] = []
        for name in list(self._active.keys()):
            art = self.active(name)
            if art is not None and art.health.is_expired(day):
                self.retire(name, reason="ttl_expired", day=day)
                expired.append(name)
        return expired

    # ------------------------------------------------------------- read path
    def active(self, name: str) -> Optional[SkillArtifact]:
        version = self._active.get(name)
        if version is None:
            return None
        return self._versions[name][version]

    def get(self, name: str, version: Optional[str] = None) -> Optional[SkillArtifact]:
        if version is None:
            return self.active(name)
        return self._versions.get(name, {}).get(version)

    def versions(self, name: str) -> List[str]:
        return list(self._versions.get(name, {}).keys())

    def names(self) -> List[str]:
        return sorted(self._active.keys())

    def active_artifacts(self) -> List[SkillArtifact]:
        out = []
        for n in self.names():
            a = self.active(n)
            if a is not None:
                out.append(a)
        return out

    def verify_integrity(self) -> bool:
        """Recompute every stored artifact's content hash and compare with its registration record.

        Catches in-memory tampering of a registered artifact after admission
        (the gate approval hash still refers to the original content).
        """
        registered = {(r.name, r.version): r.content_hash for r in self.records if r.gate_approved}
        seen = set()
        for name, versions in self._versions.items():
            for version, art in versions.items():
                key = (name, version)
                if key not in registered or registered[key] != art.content_hash():
                    return False
                seen.add(key)
        return seen == set(registered)

    def attach_handler(self, name: str, handler: Handler, version: Optional[str] = None) -> SkillArtifact:
        """Attach a runtime callable to a stored artifact (handlers are not part of the content hash)."""
        art = self.get(name, version)
        if art is None:
            raise KeyError(f"unknown skill {name!r} (version={version!r})")
        art.handler = handler
        return art

    def record_call(self, name: str, success: bool) -> None:
        art = self.active(name)
        if art is None:
            raise KeyError(f"no active skill named {name!r}")
        art.health.record(success)

    def __len__(self) -> int:
        return len(self._active)

    def __contains__(self, name: str) -> bool:
        return name in self._active

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> Dict[str, Any]:
        """Serialise the registry (artifacts, active map, retired map, records).  Handlers are excluded."""
        return {
            "artifacts": [art.to_dict() for versions in self._versions.values() for art in versions.values()],
            "active": dict(self._active),
            "retired": dict(self._retired),
            "records": [asdict(r) for r in self.records],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SkillRegistry":
        reg = cls()
        for art_d in d.get("artifacts", []):
            art = SkillArtifact.from_dict(art_d)
            reg._versions.setdefault(art.name, {})[art.version] = art
        reg._active = dict(d.get("active", {}))
        reg._retired = dict(d.get("retired", {}))
        reg.records = [RegistrationRecord(**r) for r in d.get("records", [])]
        return reg

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "SkillRegistry":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))