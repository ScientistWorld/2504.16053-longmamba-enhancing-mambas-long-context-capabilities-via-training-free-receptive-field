# Overview

- **Paper ID:** 2504.16053
- **Title:** LongMamba: Enhancing Mamba's Long-Context Capabilities via Training-Free Receptive Field Enlargement
- **Domain:** Long-context language modeling / state-space models
- **TL;DR:** LongMamba modifies pretrained Mamba inference so selected state channels preserve information over contexts longer than the training length.

## Short Summary

The paper studies why Mamba-family models lose long-range information when evaluated beyond their trained context length. It proposes a training-free calibration and inference modification that identifies long-memory channels and skips low-importance state updates for those channels on long inputs. The authors report improved PG19 perplexity, RULER accuracy, and LongBench-E accuracy without changing pretrained weights.

## Key Results

- On LongBench-E, the paper reports average accuracy rising from 8.21 to 17.34 for Mamba2-1.3B.
- On RULER with Zamba2-1.2B, the paper reports average accuracy at 32k rising from 2.72 to 13.83.
- On PG19, the paper reports vanilla Mamba perplexity exceeding 40 after 10k tokens while LongMamba remains below 20 up to substantially longer contexts.

---

# Problem Definition

## Research Question

State-space language models can process long sequences efficiently, but their quality often collapses when evaluated on contexts much longer than those used during training. The problem is to preserve useful information from very early tokens while evaluating long-context language modeling and retrieval-style tasks.

## Why It Matters

Long-context models are useful only if they can use distant evidence, not merely accept long inputs. A successful solution should extend usable context length without retraining a new large model from scratch.

## Success Criteria

A good solution lowers long-context language-modeling perplexity or improves long-context task accuracy compared with the same pretrained model in its default inference mode. It should keep the model weights fixed and avoid adding a large number of new parameters.

---

# Paper's Method

## Key Contribution

LongMamba extends the effective receptive field of pretrained Mamba models at inference time. It does this without training by modifying how selected state-space channels update on long sequences.

## Approach

The method first calibrates the pretrained model on representative text and records the state-space Delta values and transition parameters. It identifies global channels using cumulative decay over the training-length context and a channel-selection threshold `theta`. In the paper, the authors calibrate from five Pile sequences, clamp extreme Delta values by a searched percentage, and build a per-channel lookup table `g(S)` at 1000-token intervals for target sequence lengths.

For those global channels, LongMamba computes per-channel Delta thresholds for longer sequence lengths. During inference on a long sequence, tokens whose Delta falls below the threshold do not update or decay the selected channel state: the effective transition becomes identity and the input contribution becomes zero for that channel and token. Tokens above the threshold use the original Mamba update. This differs from DeciMamba-style token pruning because it filters state updates only for selected global channels rather than pruning tokens for all channels in later layers.

## Main Claims

The primary claim is that this training-free receptive-field enlargement improves long-context performance for Mamba-family language models. The paper reports lower PG19 perplexity at long lengths and higher RULER and LongBench-E accuracy than the vanilla model. A secondary claim is that the change is lightweight, adding no new trained parameters and only modest inference overhead.

---

# Evaluation

## Metrics

The primary metric in this reproduction is average perplexity on long contexts, computed from next-token cross entropy over the final target tokens of each evaluation window. Lower perplexity is better.

Constraint metrics are parameter increase and weight updates. A valid inference-time context-extension method should add no model parameters and should not update pretrained weights.

## Baselines and Targets

The baseline is the same Mamba-family checkpoint evaluated in its default inference mode. The proposed system is evaluated on the same text windows, target tokens, tokenizer, and checkpoint.

The paper reports on PG19 that the default model's perplexity rises above 40 after the training-length regime, while the proposed context-extension system remains below 20 over much longer contexts. The paper also reports exact LongBench-E and RULER task accuracies; those values are recorded in `scoring/reference.json`.

This reproduction runs a scaled Mamba2-130M PG19-style replacement experiment. Its scores should be interpreted as evidence for the same core mechanism on a smaller checkpoint, not as a direct reproduction of the paper's 1.2B-1.4B benchmark tables.

## Evaluation Protocol

Run the method script to produce `checkpoints/ppl_outputs/ppl_results.json`, then run `scripts/evaluate.sh`. The evaluator reads that artifact and writes `scoring/scores.json`; it does not import or run code from `method/`.

All compared methods must use the same checkpoint, text source, context lengths, target-token count, and evaluation windows. The reproduction reports a scaled set of contexts to fit a single-GPU smoke run.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 19m | **GPU**: 0.1h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 22m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 0.2h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
