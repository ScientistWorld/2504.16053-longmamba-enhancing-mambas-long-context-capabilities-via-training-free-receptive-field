# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-12 23:30] - core_claim_plus
- Verified the packaged LongMamba reproduction with `python validate.py --compare`.
- The method runs the paper's calibration-time global-channel identification and inference-time Delta-threshold filtering on Mamba2-130M.
- Reproduced the core PG19-style long-context claim across 4k, 8k, and 12k contexts: average long-context PPL improved from 49.846 for vanilla Mamba2-130M to 27.335 with LongMamba, with no added parameters and no weight updates.
- Also ran a scaled threshold sweep over theta values 0.075, 0.05, and 0.025; all remained better than the vanilla long-context baseline.

## Stop Justification
- Completed at milestone `core_claim_plus`. Higher milestones would require additional benchmark families such as RULER or LongBench-E, or larger paper-scale checkpoints.
