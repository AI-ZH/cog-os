# CogOS (知核)

**A reference architecture for verifier-gated offline self-evolution of super-agents — blueprint + runnable kernel + reproducible experiments.**

[![CI](https://github.com/AI-ZH/cog-os/actions/workflows/ci.yml/badge.svg)](https://github.com/AI-ZH/cog-os/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> English summary. The full documentation is currently written in Chinese: see [README.md](README.md), [docs/architecture.md](docs/architecture.md) and [docs/propositions.md](docs/propositions.md).

## Goal

Build a super-agent that can run **fully offline** (with optional online learning): without network access it acquires new knowledge and skills from its own perceptual inputs, actions, internal deliberation and accumulated experience; with network access it exchanges only audited skill increments and rule parameters. It is intended as a cognitive kernel for embodied robots and as a runtime substrate for other super-agents.

## TL;DR

An offline agent can only keep improving without external signals if three preconditions hold: (1) it has a verifier whose precision can be measured, (2) every learned skill must pass a statistically controlled registration gate, and (3) every decision is recorded in a tamper-evident ledger. Everything else — architecture, routing, three-speed weights, offline "dream" training, curriculum — is built around and subordinated to these three.

Core package is **pure Python standard library** (the optional `cogos.memory` module and the `experiments/` suite need NumPy/Matplotlib). 63 pytest unit tests, 8 reproducible experiments, all CPU-only and deterministic.

## Design philosophy in one paragraph

**Verifiable autonomy**: an agent may rewrite its own capabilities only inside verifiable, rollback-able boundaries. Eight principles: verifier before learner; admission as statistical control (error budget alpha, full-gate false approval ≈ alpha²); temporal separation with unlearnable safety (S0 vetoes every model); scarcity-driven cognition; conditional non-interference (zero-regression only on the protected subspace); capabilities travel as audited artifacts while memories stay on-device; the ledger is the constitution; and graduated autonomy L0 (execute) → L1 (calibrate) → **L2 (gated self-registration, the level validated here)** → L3 (open-domain self-evolution) → L4 (self-set goals). See [docs/design-philosophy.md](docs/design-philosophy.md) (Chinese).

## Architecture at a glance

- **Runtime plane (S0–S3)**: S0 hard-real-time safety with veto and bypass of every model → predictive-surprise eventization (trend predictor + online Gaussian NLL, default threshold 4.5) → 7-slot global workspace with EDF schedulability bound (U = ΣC/T ≤ 1) → S1 resident skill pool → S2 thinking model woken by events → S3 offline dream workshop in idle windows.
- **Skill plane**: a skill is a verifiable artifact (payload + contract + hidden self-tests + content-hash signature + health). It must pass **four simultaneous gate conditions** — held-out improvement (exact one-sided McNemar), no regression on old tasks, zero safety-case violations, and shadow-mode win (one-sided two-proportion z-test) — before entering the registry (versions, TTL, retirement, rollback).
- **Learning plane**: three-speed weights — frozen slow base, orthogonal-projector medium LoRA delta (zero interference on old tasks), delta-rule fast memory (session-scoped, one-shot). Dream workshop: world-model ensemble rollouts gated by epistemic + verifier uncertainty.
- **Exchange plane**: when online, only rule parameters and audited skill increments are exchanged — never raw memory.
- **Ledger**: every gate decision, registration, rollback, S0 veto and route is appended to a SHA-256 hash chain.

## Seven propositions, checked locally

| Proposition | Result (synthetic experiments, seeds fixed) |
|---|---|
| T1 phase transition of offline self-evolution | q*_k = b^k/(a^k+b^k): with a=0.9, b=0.3, thresholds are 0.25 / 0.10 / 0.0357 for k=1,2,3; 66/66 phase classifications match theory; with a=b the threshold is 1/2 (self-training collapse regime) |
| T2 verifier ensemble | unanimous passing gives error rate ∝ b^k; the original draft formula omitted the k-th power (0.0654 vs correct 0.0795 at q=0.3, k=3); majority voting threshold is non-monotone (0.1818 at k=3) |
| T3 four-condition registration gate | 200 candidate stream × 40 seeds: 0 harmful, 0 unsafe, final quality 0.750 (worst seed 0.750); hidden-set-only gate admits 16.65 unsafe skills; no gate: worst seed 0.38 |
| T4 constrained routing | constrained utility 0.740, 0 violations; greedy-confidence −0.078 (74% violations); greedy-EV −0.402 (89% violations) |
| T5 zero-regression three-speed weights | old task 0.949 → 0.949 (0 drop) vs naive delta −0.148; new task 0.481 → 0.807; fast memory 0% → 97.5% one-shot, base hash unchanged 10/10 |
| T6 attention scheduling | all 116 task sets with U ≤ 1 have zero deadline misses; U > 1 suffer 80–100% misses |
| T7 autonomous curriculum | budget 40: 0.787 vs uniform 0.566 vs random 0.440; high-risk skill receives zero samples |
| (supporting) eventization | 741× compression, recall 1.00, 0.6 false alarms per 1k frames at 99.9% quantile |

Full report (Chinese): [docs/feasibility-report.md](docs/feasibility-report.md).

## Quick start

```bash
git clone https://github.com/AI-ZH/cog-os.git && cd cog-os

python3 -m cogos.demo          # end-to-end offline demo, stdlib only
pip install pytest && python3 -m pytest   # 63 tests
pip install -e ".[dev]" && python3 experiments/run_all.py --verbose  # all experiments + figures
```

## Honest boundaries

Everything here is validated on synthetic data and small linear toy models. **No real LLM, no real robot, no real verifier independence measurement has been done yet.** The signature scheme is a SHA-256 content-hash placeholder. This is an engineering blueprint + runnable kernel + reproducible experiments, not a claim of top-venue results; see [docs/roadmap.md](docs/roadmap.md) for the staged plan to get there.

## License

MIT © 2026 AI-ZH (ZiHao Wu)