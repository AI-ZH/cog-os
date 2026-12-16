"""Online exchange: share rules and audited deltas, never raw memory.

When the agent is online it may exchange:
* rule parameters (router weights, gate thresholds, curriculum priors), or
* signed skill delta packages that passed provenance audit.

It never uploads episodic memory, raw sensor buffers or user documents.
Before a foreign package is merged it must pass :func:`audit_package`
(signature/hash present, hidden evaluation reported, zero safety violations,
old-task drop within tolerance, provenance marked audited).
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


_HEX64 = re.compile(r"^[0-9a-f]{64}$")


@dataclass
class AuditResult:
    passed: bool
    reasons: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {"passed": self.passed, "reasons": list(self.reasons)}


REQUIRED_FIELDS = ("name", "version", "content_hash", "signer", "license", "evaluations", "provenance")


def audit_package(
    package: Dict[str, Any],
    max_old_task_drop: float = 0.02,
    min_hidden_pass_rate: float = 0.5,
) -> AuditResult:
    """Provenance audit for an incoming skill delta / rule package."""
    reasons: List[str] = []
    for field_name in REQUIRED_FIELDS:
        if field_name not in package or package[field_name] in (None, ""):
            reasons.append(f"missing field: {field_name}")
    if reasons:
        return AuditResult(False, reasons)

    ch = str(package["content_hash"])
    if not _HEX64.match(ch):
        reasons.append("content_hash is not a sha256 hex digest")
    else:
        expected = package_content_hash(package)
        if ch != expected:
            reasons.append(
                "content_hash does not match package payload "
                f"(declared {ch[:12]}..., recomputed {expected[:12]}...)"
            )
    if not isinstance(prov := package.get("provenance", {}), dict):
        reasons.append("provenance must be an object")
        prov = {}
    if prov.get("audited") is not True:
        reasons.append("provenance.audited is not true (un-vetted public deltas can degrade capability)")

    ev = package.get("evaluations")
    if not isinstance(ev, dict):
        reasons.append("evaluations must be an object")
        ev = {}
    if ev.get("safety_violations", 1) != 0:
        reasons.append(f"safety_violations must be 0, got {ev.get('safety_violations')}")
    hidden_pass = _finite(ev.get("hidden_pass_rate"))
    if hidden_pass is None:
        reasons.append("evaluations.hidden_pass_rate missing or not a finite number")
    elif hidden_pass < min_hidden_pass_rate:
        reasons.append(f"hidden_pass_rate {ev['hidden_pass_rate']} below {min_hidden_pass_rate}")
    old_drop = _finite(ev.get("old_task_drop"))
    if old_drop is None:
        reasons.append("evaluations.old_task_drop missing or not a finite number")
    elif old_drop > max_old_task_drop:
        reasons.append(f"old_task_drop {ev['old_task_drop']} exceeds {max_old_task_drop}")
    hidden_cases = _finite(ev.get("hidden_cases"))
    if hidden_cases is None or hidden_cases <= 0 or hidden_cases != int(hidden_cases):
        reasons.append("evaluations.hidden_cases missing, non-integer or zero")

    return AuditResult(len(reasons) == 0, reasons)


def _finite(x: Any) -> Optional[float]:
    """Return ``float(x)`` when it is a real finite number, else ``None``."""
    if isinstance(x, bool) or x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def clip_delta(delta: Sequence[float], max_norm: float) -> List[float]:
    """L2-clip a delta vector so a single foreign package cannot dominate a merge."""
    norm = math.sqrt(sum(float(x) * float(x) for x in delta))
    if norm <= max_norm or norm == 0.0:
        return [float(x) for x in delta]
    scale = max_norm / norm
    return [float(x) * scale for x in delta]


def aggregate_rule_deltas(
    local_delta: Sequence[float],
    peer_deltas: Sequence[Sequence[float]],
    max_norm: float = 1.0,
    weights: Optional[Sequence[float]] = None,
) -> List[float]:
    """FedNL-style aggregation of *rule* parameter updates (not memory states).

    Local memory stays on device.  Only deltas of shared rule parameters are
    clipped, weighted and averaged into a new local delta.
    """
    deltas = [clip_delta(d, max_norm) for d in [local_delta, *peer_deltas]]
    if weights is None:
        weights = [1.0 / len(deltas)] * len(deltas)
    if len(weights) != len(deltas):
        raise ValueError("weights must align with local_delta + peer_deltas")
    total_w = sum(weights)
    if total_w <= 0:
        raise ValueError("weights must sum to a positive value")
    dim = len(deltas[0])
    out = [0.0] * dim
    for w, d in zip(weights, deltas):
        if len(d) != dim:
            raise ValueError("all deltas must have the same dimension")
        for i in range(dim):
            out[i] += (w / total_w) * d[i]
    return out


def package_content_hash(payload: Dict[str, Any]) -> str:
    """Deterministic hash of a package payload (excluding the hash field itself)."""
    import json

    body = {k: v for k, v in payload.items() if k not in ("content_hash", "signature")}
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()