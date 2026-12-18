# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-12 23:30] - core_claim_plus
- Verified the packaged LongMamba reproduction with `python validate.py --compare`.
- The method runs the paper's calibration-time global-channel identification and inference-time Delta-threshold filtering on Mamba2-130M.
- Reproduced the core PG19-style long-context claim across 4k, 8k, and 12k contexts: average long-context PPL improved from 49.846 for vanilla Mamba2-130M to 27.335 with LongMamba, with no added parameters and no weight updates.
- Also ran a scaled threshold sweep over theta values 0.075, 0.05, and 0.025; all remained better than the vanilla long-context baseline.

### [2026-06-12 23:33] - core_claim_plus
- Continuation audit found the implementation is a real scaled LongMamba reproduction, not a surrogate.
- Fixed `scripts/download.sh` to use the Hugging Face Python API instead of an unavailable `hf` CLI.
- Tightened `eval/evaluate_ppl.py` so evaluation validates the artifact metadata and recomputes average long-context PPL from per-context NLL/PPL fields.
- Restored `core_claim_plus` because the validated result covers multiple long-context settings, while secondary LongBench-E/RULER claims remain out of scope for this packaged run.

### [2026-06-13 00:00] - core_claim_plus
- Final verification confirmed the scaled core claim remains supported and `python validate.py --compare` passes.
- Checked download URLs, method/eval separation, train/test scoring artifacts, and from-scratch-facing documentation.
- Improved reusable evaluation and documentation wording without changing the reproduced result.

### [2026-06-13 00:10] - core_claim_plus
- Audited scoring integrity with subagents and removed unsupported proxy metrics from the scaled PG19-style target.
- Added exact paper-reported LongBench-E and RULER reference groups while keeping the current score artifact scoped to the scaled PG19-style reproduction.
- Regenerated `scores.json`, `scores_train.json`, and `scores_test.json`; `python validate.py --compare` passes.

### [2026-12-18] - core_claim_plus (hardening)
- Hardened the hidden test (see `HARDENING.md`). The evaluators now run the pinned Mamba2-130M themselves through a TorchScript hook interface and compute every number.
- Both experiments are now scored on the same PG-19 inputs: long-context ppl, plus retrieval of a hidden number 2.5k-16k tokens back.
- A method that retrieves worse than the unmodified model fails.
- Reference (paper settings, θ = 0.05) on the hidden test: retrieval 0% -> 8.0% (answer NLL 7.86 -> 4.61); train 0% -> 15.0%.
- The PG-19 ppl gain does not appear at 130M: vanilla does not collapse up to 60k; LongMamba costs +0.5 ppl at 4k-16k.
- θ ablation, calibration-seed spread, calibration data and channel ablations reproduced; train-chosen θ = 0.075 beats the reference on the hidden test.

## Stop Justification
- Completed at milestone `core_claim_plus`: the paper's long-range retrieval claim is reproduced on a scaled model with ablations; the PG-19 perplexity claim does not hold at 130M; LongBench-E and full RULER are not run.
