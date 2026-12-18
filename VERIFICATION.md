# Verification Report

> **Superseded (2026-12-18 hardening).** This records an earlier iteration whose evaluators read a method-written `checkpoints/ppl_outputs/ppl_results.json`. That interface is retired; the current evaluators, experiments and checks are described in `briefing/evaluation.md` and `HARDENING.md`.

## Initial Assessment

The workspace already contained a completed scaled LongMamba reproduction at `core_claim_plus`. The claimed milestone was justified: the method implements the paper's calibration-time and inference-time procedure, previous GPU jobs produced a valid artifact, and the packaged scores show improved long-context perplexity over the vanilla fixed-checkpoint baseline with no parameter growth and no weight updates.

## Issues Found

- Minor: `briefing/evaluation.md` named the paper's method in a method-agnostic file.
- Minor: `eval/evaluate_ppl.py` required the paper method artifact key, so a future non-paper method using the same artifact format would not be scored by the top-level evaluator.
- Minor: high-level constraint/direction docs used wording that was more specific to the paper implementation than necessary.
- Minor: the reusable output contract used a method-specific checkpoint subdirectory name.

## Fixes Applied

- Reworded `briefing/evaluation.md` to describe the proposed context-extension system without naming the paper method.
- Updated `eval/evaluate_ppl.py` to score any primary non-auxiliary method entry in `ppl_results.json`, while preserving the current baseline and reproduced method scores and excluding threshold-sweep ablation entries from the main score.
- Reworded `scoring/CONSTRAINTS.md` and `scoring/DIRECTION.md` to keep from-scratch-facing guidance high-level.
- Switched the reusable artifact contract to `checkpoints/ppl_outputs/ppl_results.json` and copied the existing artifact there for validation.
- Added a final verification entry to `MILESTONES.md`.
- Removed a generated root-level `__pycache__/`.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can use the method implementation and existing artifacts, while from-scratch-mode agents can use the problem definition, fixed data/model constraints, and evaluator without relying on the paper method. The remaining limitation is scale: the benchmark uses Mamba2-130M and a PG19-style perplexity slice rather than the paper's larger PG19, RULER, and LongBench-E coverage.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: scaled Mamba2-130M PG19-style perplexity benchmark only
