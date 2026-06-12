# Reproduction Milestones

**Current: core_claim_plus**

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

### [2026-06-12 23:25] - core_claim_plus
- GPU job `4c81060f-bb5` completed the expanded scaled experiment.
- Used four calibration samples, three evaluation windows, 128 target tokens, and context lengths 2k/4k/8k/12k.
- Vanilla Mamba2-130M degraded at longer contexts: PPL 58.885 at 8k and 62.687 at 12k.
- LongMamba held much lower long-context PPL: 27.460 at 8k and 28.677 at 12k.
- Average long-context PPL improved from 49.846 to 27.335 with no parameter increase and no weight updates.

## Stop Justification
- Reproduced the core LongMamba claim on a scaled Mamba2-130M setting across multiple context lengths. Higher milestones would require reproducing additional benchmark families such as LongBench-E or RULER, which are beyond the current packaged core gym.
