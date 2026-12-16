"""CogOS — a cognitive operating system for verifier-gated offline self-evolution.

The package core is pure Python (standard library only).  The optional
``cogos.memory`` module and the ``experiments/`` suite additionally require
NumPy; everything else runs on a fully offline machine with no third-party
packages.
"""

__version__ = "0.1.2"

from .events import EventPacket, EventPipeline, PredictiveEventizer, RingBuffer
from .workspace import AttentionScheduler, GlobalWorkspace, PeriodicTask, WorkspaceSlot
from .ledger import Ledger, LedgerEntry
from .skill import Health, SkillArtifact, SkillContract, SkillRegistry
from .gate import GateConfig, GateDecision, RegistrationGate
from .router import Candidate, RouterPolicy, RoutingDecision, route
from .verifier import EnsembleVerifier, precision_curve, threshold_quality

__all__ = [
    "__version__",
    "EventPacket",
    "EventPipeline",
    "PredictiveEventizer",
    "RingBuffer",
    "AttentionScheduler",
    "GlobalWorkspace",
    "PeriodicTask",
    "WorkspaceSlot",
    "Ledger",
    "LedgerEntry",
    "Health",
    "SkillArtifact",
    "SkillContract",
    "SkillRegistry",
    "GateConfig",
    "GateDecision",
    "RegistrationGate",
    "Candidate",
    "RouterPolicy",
    "RoutingDecision",
    "route",
    "EnsembleVerifier",
    "precision_curve",
    "threshold_quality",
]