# Changelog

All notable changes to CogOS are documented in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres to [Semantic Versioning](https://semver.org/).

## [0.1.2] — 2026-12-16

### Added

- **`docs/design-philosophy.md`** — the project's design philosophy: first-principles analysis of the offline "verification deficit", three closed loops (experience / verification / governance), eight design principles P1–P8, graduated autonomy ladder L0–L4 (this repo validates L2: gated self-registration), key trade-offs, anti-patterns, a falsifiable agenda and a six-question checklist for new learning mechanisms.
- README / README_EN / architecture / roadmap / CONTRIBUTING cross-linked to the philosophy document; roadmap stages mapped to autonomy levels and principles.

### Changed

- `docs/architecture.md`: §0.4 principle summary added; T3 and T7 summary rows synced with the v0.1.1 calibration and DP-oracle results.

## [0.1.1] — 2026-12-16

Audit release: fixes found by an internal review of theoretical rigor, practicality and novelty (full report: [`docs/audit-report.md`](docs/audit-report.md)).

### Fixed

- **`verifier.SplitConformal.calibrate`**: when \(\lceil(n+1)(1-\alpha)\rceil > n\), the quantile rank is now \(+\infty\) (full prediction set) instead of being clamped to the largest finite score, restoring the \(1-\alpha\) coverage guarantee for tiny calibration sets.
- **`exchange.audit_package`**: now recomputes `package_content_hash(package)` and compares it with the declared `content_hash` (previously only the hex shape was checked, so payload tampering with a stale hash verified). Malformed provenance/evaluation types and NaN/non-finite numbers are rejected without crashing.
- **`gate.mcnemar_one_sided`**: extracted `mcnemar_one_sided_counts`, exact integer arithmetic \( \text{numerator}/(1 \ll n) \) — no `OverflowError` for \(n > 1023\).
- **`gate` input validation**: `two_proportion_z_test` and `RegistrationGate.evaluate` raise `ValueError` for impossible counts (successes > trials, safety violations > total).
- **Kernel clock units**: added `SECONDS_PER_DAY` and `day()`; `admit_skill` now checks TTL with day units at registration; `rollback_skill` passes days (was seconds); `advance()` rejects negative time.
- **`ThreeSpeedModel`**: rejects `FastWeightMemory(value_dim != 1)` instead of silently truncating logits.
- **`demo` calibration**: ECE demo now evaluates on a held-out split (fit 80 / eval 120): **0.231 → 0.058** (was in-sample 0.258 → 0.019).
- **Experiment docstrings**: proposition numbers aligned with `docs/propositions.md` (T3/T4/T5/T6, Supporting A).
- **`exp_three_speed`**: base-weight fingerprint uses `stable_hash` (SHA-256) instead of process-salted builtin `hash`.

### Added

- **`SkillRegistry`**: `verify_integrity()`, `attach_handler()`, and JSON persistence (`to_dict`/`from_dict`/`save`/`load`).
- **`curriculum.optimal_allocation`**: dynamic-programming exact optimum (budget discretized to 0.1) as an oracle; `exp_curriculum` reports `optimal_exact` and `marginal_gap_to_optimal` (greedy gap ≤ 0.0054, relative ≤ 0.7%).
- **`experiments/exp_gate_calibration.py`**: Type-I calibration of the registration gate on 20,000 null candidates + 4,000 true-improvement candidates. Hidden-test pass 0.0377 (≤ α=0.05), shadow pass 0.0518, **full-gate false approval 27/20000 = 0.00135 ≤ α² = 0.0025**, power 0.832.
- **`docs/audit-report.md`**: rigor / practicality / novelty audit with the fixed-defect table and remaining risks.
- **10 new tests** (53 → 63 total).

### Changed (documentation rigor)

- `docs/propositions.md`: T1 states its three assumptions and absorbing boundaries; §11 gives the joint-verifier threshold \(q^*_{\text{joint}}=b_{\text{joint}}/(a_{\text{joint}}+b_{\text{joint}})\); T3 corrected from "≤ α" to "≈ α²" with measured calibration table; T5 states the zero-interference condition (all old-task runtime inputs in the protected row space); T6 documents the deadline-miss simulation convention; T7 rewritten with the DP oracle.
- `docs/feasibility-report.md`, `README.md`: numbers synced; new section 5.7 for gate calibration; test/experiment counts updated; `pyproject.toml` gains project URLs.
- All outward-facing docs made self-contained: the project goal (fully offline-capable, online-optional self-learning super-agent for robots and other agents) is stated directly in README §1; references to an inaccessible external discussion replaced with "早期方案" / "项目早期调研整理".

## [0.1.0] — 2026-12-16

- Initial public release: pure-stdlib reference kernel (`cogos/`, 15 modules), 7 reproducible experiments + `check_reproducible.py`, 53 pytest tests, CI on Python 3.10–3.12, architecture/propositions/feasibility/roadmap/related-work/design-decisions docs, skill-artifact schema and examples.