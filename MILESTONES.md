# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-12 22:50] - none
- Read the LongMamba paper and identified the core training-free receptive-field enlargement algorithm.
- Cloned the official implementation into `method/official_longmamba` and inspected its Delta-threshold path.
- Added scaled Mamba2-130M alignment, inference, and evaluation scripts.
- Downloaded the Mamba2-130M checkpoint and GPT-NeoX tokenizer into `data/downloads/`.
- Prepared the first GPU smoke job; no end-to-end method result has completed yet.

### [2026-06-12 23:15] - method_runs
- GPU job `ecb6a837-5c4` completed end-to-end.
- Generated LongMamba alignment artifacts for all 24 Mamba2-130M layers.
- Ran vanilla and LongMamba inference with the paper's Delta-threshold filtering path.
- Wrote `checkpoints/longmamba_outputs/ppl_results.json` and `scoring/scores.json`.
- Smoke result: long-context PPL improved from 40.286 to 36.260 with no parameter increase and no weight updates.

## Stop Justification
- Not stopped.
