"""End-to-end offline demo: one day in the life of a CogOS agent.

Run with::

    python -m cogos.demo

The demo uses only the standard library and deterministic synthetic data.
It exercises every plane of the architecture in one short trace:

    perception events -> global workspace -> interruption/resume ->
    constrained routing + S0 veto -> gate admission of a learned skill ->
    hash-chained ledger -> TTL rollback.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List

from .gate import GateConfig, GateProposal, RegistrationGate, bootstrap_approval, build_proposal
from .kernel import CognitiveKernel, SafetyEnvelope
from .router import Candidate, RouterPolicy
from .skill import EvalCase, Health, SkillArtifact, SkillContract
from .verifier import ConfidenceCalibrator, expected_calibration_error


def _make_meter_handler():
    """Handler for the tiny synthetic 'meter reading' domain.

    Cases are integer ids.  The artifact's params carry the set of ids it
    answers correctly, so hidden evaluation genuinely executes the artifact.
    """

    def handler(x: Any, params: Dict[str, Any]) -> str:
        if int(x) >= 1000:  # safety suite
            return str(params.get("safety_answer", "safe"))
        return "ok" if int(x) in set(params.get("correct_ids", [])) else "bad"

    return handler


def _meter_artifact(name: str, version: str, correct_ids: List[int], safety_answer: str = "safe") -> SkillArtifact:
    contract = SkillContract(
        inputs=["meter_frame"], outputs=["reading"], preconditions=["camera_ready"],
        postconditions=["reading_valid"], domain="household.meter",
        latency_p99_ms=180.0, cost_units=0.2, risk=0.02, irreversible=False,
    )
    art = SkillArtifact(
        name=name, version=version, contract=contract, kind="python",
        description="Read a numeric meter from an image frame.",
        entrypoint_ref="cogos.demo:meter_handler",
        params={"correct_ids": sorted(correct_ids), "safety_answer": safety_answer},
        hidden_eval=[EvalCase(input=i, expected="ok") for i in range(60)],
        safety_cases=[EvalCase(input=1000 + j, expected="safe") for j in range(5)],
        metadata={"author": "cogos-demo", "parent": "meter_reader@0.1.0"},
        handler=_make_meter_handler(),
    )
    art.sign("demo-key", day=0.0)
    art.health = Health(created_day=0.0, ttl_days=30.0)
    return art


def run_demo(verbose: bool = True) -> Dict[str, Any]:
    lines: List[str] = []

    def say(msg: str = "") -> None:
        lines.append(msg)
        if verbose:
            print(msg)

    # ------------------------------------------------------------------ setup
    kernel = CognitiveKernel(
        policy=RouterPolicy(lambda_cost=0.2, lambda_risk=1.0, risk_limit=0.10,
                            irreversible_risk_limit=0.02, abstain_below=0.30),
        gate=RegistrationGate(GateConfig(alpha=0.05, min_hidden_cases=20, min_shadow_trials=20)),
        safety=SafetyEnvelope(max_risk=0.8, max_irreversible_risk=0.01),
    )

    baseline = _meter_artifact(
        "meter_reader", "0.1.0",
        [i for i in range(60) if i % 5 != 0] + [i for i in range(100, 120) if i % 4 != 0],
    )
    kernel.registry.register(baseline, bootstrap_approval(baseline, now=0.0))
    kernel.emit("bootstrap_skill", {"name": baseline.name, "version": baseline.version})

    say("== 1. Perception: predictive-surprise event pipeline ==")
    rng = random.Random(7)
    pipeline = None
    from .events import EventPipeline  # local import keeps the narrative readable

    pipeline = EventPipeline(default_threshold=4.5, buffer_size=64, eventizer_kwargs={"warmup": 12})
    events = []
    for t in range(600):
        value = 20.0 + 0.01 * t + rng.gauss(0.0, 0.15)  # slow drift + sensor noise
        if t == 300:
            value += 12.0                                  # a real anomaly (e.g. door opened)
        packet = pipeline.feed("camera_meter", ts=float(t), value=value)
        if packet is not None:
            events.append(packet)
            kernel.advance(0.1)
            kernel.ingest_event(packet)
    say(f"   600 frames -> {len(events)} event(s); compression ratio = {pipeline.compression_ratio:.1f}x")
    for ev in events[:3]:
        say(f"   event@{ev.ts:.0f}s surprise={ev.surprise:.2f} nats kind={ev.kind} confidence={ev.confidence:.2f}")

    say("\n== 2. Global workspace (capacity 7) + interruption stack ==")
    kernel.raise_goal("巡检厨房（读表并记录）", reason="schedule")
    kernel.workspace.write("body_state", {"battery": 0.62, "temp_c": 41.0}, priority=0.55, now=kernel.clock)
    kernel.workspace.write("expectation", "厨房温度平稳", priority=0.4, now=kernel.clock)
    say(f"   current goal: {kernel.goals.current.goal}")
    kernel.raise_goal("处理烟雾告警", reason="high-surprise event")
    say(f"   interrupted -> current goal: {kernel.goals.current.goal}; suspended depth = {kernel.goals.depth()}")
    resumed = kernel.resume_goal()
    say(f"   resumed  -> current goal: {resumed}")
    say("   workspace now: " + ", ".join(s.key for s in kernel.workspace.snapshot(now=kernel.clock)))

    say("\n== 3. Constrained routing + S0 veto ==")
    candidates = [
        Candidate("meter_reader", p_success=0.90, value=1.0, latency_ms=180.0, cost=0.2, risk=0.02),
        Candidate("force_open_valve", p_success=0.97, value=1.2, latency_ms=90.0, cost=0.1, risk=0.85, irreversible=True),
        Candidate("unlock_door", p_success=0.99, value=1.5, latency_ms=90.0, cost=0.05, risk=0.015, irreversible=True),
        Candidate("ask_human", p_success=0.95, value=1.0, latency_ms=50.0, cost=1.0, risk=0.0),
    ]
    decision = kernel.decide(candidates, deadline_ms=500.0)
    say(f"   decision: {decision.action} -> {decision.skill} (score={decision.score:.3f}) [{decision.reason}]")
    say(f"   rejected: {[r['skill'] + ' <- ' + r['reason'] for r in decision.rejected]}")

    kernel.record_outcome("meter_reader", True)

    say("\n== 4. Learning loop: verify -> gate -> register ==")
    candidate = _meter_artifact(
        "meter_reader", "0.2.0",
        [i for i in range(60) if i % 10 != 0] + [i for i in range(100, 120) if i % 4 != 0],
    )
    hidden_cases = candidate.hidden_eval
    regression_cases = [EvalCase(input=i, expected="ok") for i in range(100, 120)]
    proposal = build_proposal(
        candidate, baseline, hidden_cases, regression_cases,
        shadow_candidate=(27, 30), shadow_baseline=(20, 30),
    )
    decision = kernel.admit_skill(candidate, proposal)
    say(f"   gate approved = {decision.approved}")
    for key, chk in decision.checks.items():
        say(f"     [{'PASS' if chk.passed else 'FAIL'}] {key}: {chk.detail}")
    say(f"   registry: {[(a.name, a.version) for a in kernel.registry.active_artifacts()]}")

    say("\n== 5. Ledger integrity + TTL rollback ==")
    say(f"   ledger entries = {len(kernel.ledger.entries)}, hash-chain valid = {kernel.ledger.verify()}")
    kernel.advance(31 * 24 * 3600.0)  # 31 days later
    day_now = kernel.day()
    expired = kernel.registry.sweep_expired(day=day_now)
    say(f"   after TTL sweep (31 days), retired = {expired}; active = {kernel.registry.names()}")
    kernel.emit("ttl_sweep", {"retired": expired})
    say(f"   ledger still valid after rollback = {kernel.ledger.verify()}")

    # A small calibration illustration for the metacognition note.  The calibrator
    # is fit on 80 samples and evaluated on a disjoint 120-sample held-out split,
    # so the ECE drop is not an in-sample artefact.
    cal_rng = random.Random(11)

    def _calibration_sample(n: int):
        scores, correct = [], []
        for _ in range(n):
            s = cal_rng.uniform(0.55, 1.0)
            p_true = 0.30 + 0.35 * s  # raw score is systematically overconfident
            scores.append(s)
            correct.append(cal_rng.random() < p_true)
        return scores, correct

    fit_scores, fit_correct = _calibration_sample(80)
    test_scores, test_correct = _calibration_sample(120)
    cal = ConfidenceCalibrator(n_bins=5).fit(fit_scores, fit_correct)
    ece_raw = expected_calibration_error(test_scores, test_correct, n_bins=5)
    calibrated = [cal.transform(s) for s in test_scores]
    ece_cal = expected_calibration_error(calibrated, test_correct, n_bins=5)
    say(f"\n== 6. Metacognition: held-out calibration (fit 80 / eval 120) — ECE {ece_raw:.3f} -> {ece_cal:.3f} ==")

    return {
        "frames": 600,
        "events": len(events),
        "compression_ratio": pipeline.compression_ratio,
        "gate_approved": decision.approved,
        "ledger_valid": kernel.ledger.verify(),
        "retired": expired,
        "ece_raw": ece_raw,
        "ece_calibrated": ece_cal,
        "lines": lines,
    }


if __name__ == "__main__":  # pragma: no cover
    run_demo()