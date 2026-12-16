"""Append-only hash-chained ledger for skill governance.

Every registration, rollback, retirement and gate decision is appended as an
entry whose hash covers the previous entry's hash.  Any retroactive edit of a
past entry invalidates the chain from that point on, which makes the "what did
this agent know, when, and on what evidence" question auditable offline.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


GENESIS_HASH = "0" * 64


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def compute_entry_hash(
    seq: int, ts: float, kind: str, payload: Dict[str, Any], prev_hash: str
) -> str:
    material = _canonical({"seq": seq, "ts": ts, "kind": kind, "payload": payload, "prev": prev_hash})
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


@dataclass
class LedgerEntry:
    seq: int
    ts: float
    kind: str
    payload: Dict[str, Any]
    prev_hash: str
    hash: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seq": self.seq,
            "ts": self.ts,
            "kind": self.kind,
            "payload": self.payload,
            "prev_hash": self.prev_hash,
            "hash": self.hash,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LedgerEntry":
        return cls(
            seq=int(d["seq"]),
            ts=float(d["ts"]),
            kind=str(d["kind"]),
            payload=dict(d["payload"]),
            prev_hash=str(d["prev_hash"]),
            hash=str(d["hash"]),
        )


class Ledger:
    """Hash-chained append-only log with verification and JSON persistence."""

    def __init__(self) -> None:
        self.entries: List[LedgerEntry] = []
        self.first_invalid: Optional[int] = None

    @property
    def head(self) -> str:
        return self.entries[-1].hash if self.entries else GENESIS_HASH

    def append(self, kind: str, payload: Dict[str, Any], ts: Optional[float] = None) -> LedgerEntry:
        seq = len(self.entries)
        ts = time.time() if ts is None else float(ts)
        prev = self.head
        h = compute_entry_hash(seq, ts, kind, payload, prev)
        entry = LedgerEntry(seq=seq, ts=ts, kind=kind, payload=payload, prev_hash=prev, hash=h)
        self.entries.append(entry)
        return entry

    def query(self, kind: Optional[str] = None) -> List[LedgerEntry]:
        if kind is None:
            return list(self.entries)
        return [e for e in self.entries if e.kind == kind]

    def verify(self) -> bool:
        """Recompute the whole chain.  Sets ``first_invalid`` on failure."""
        prev = GENESIS_HASH
        for i, e in enumerate(self.entries):
            expected = compute_entry_hash(e.seq, e.ts, e.kind, e.payload, prev)
            if e.seq != i or e.prev_hash != prev or e.hash != expected:
                self.first_invalid = i
                return False
            prev = e.hash
        self.first_invalid = None
        return True

    def to_dict(self) -> Dict[str, Any]:
        return {"entries": [e.to_dict() for e in self.entries]}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Ledger":
        ledger = cls()
        ledger.entries = [LedgerEntry.from_dict(x) for x in d.get("entries", [])]
        return ledger

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "Ledger":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))