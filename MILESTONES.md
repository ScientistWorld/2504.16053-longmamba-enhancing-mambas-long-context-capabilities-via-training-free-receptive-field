# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-12 23:20] - method_runs
- Official LongMamba code path executes end-to-end on Mamba2-130M.
- Calibration records Delta/A values and writes alignment artifacts.

### [2026-06-12 23:20] - core_claim
- LongMamba improves long-context perplexity over vanilla Mamba2-130M in the scaled PG19-style setup.
- The evaluated constraint metrics remain fixed: 0.0M added parameters and 0 weight updates.

### [2026-06-12 23:20] - core_claim_plus
- Expanded the run from the smoke setting to 4k, 8k, and 12k context lengths.
- Average long-context PPL improved from 49.846 for vanilla Mamba2-130M to 27.335 for LongMamba.

### [2026-06-12 23:45] - core_claim_plus
- Audited the inherited workspace and confirmed the implementation follows the paper's LongMamba computation rather than a surrogate.
- Added a threshold robustness sweep to target the paper's secondary threshold-ablation claim; the next submitted job will produce the new scores.

### [2026-06-12 23:55] - core_claim_plus
- Completed threshold sweep job `9b0a1b96-449`.
- All threshold settings improved over vanilla long-context PPL, but the sweep spread was larger than the paper's reported threshold ablation, so the milestone remains `core_claim_plus`.
