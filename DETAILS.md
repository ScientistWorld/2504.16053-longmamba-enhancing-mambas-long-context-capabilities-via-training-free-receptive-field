# Overview

- **Paper ID:** 2504.16053
- **Title:** LongMamba: Enhancing Mamba's Long-Context Capabilities via Training-Free Receptive Field Enlargement
- **Domain:** Long-context language modeling / state-space models
- **TL;DR:** LongMamba modifies pretrained Mamba inference so selected state channels preserve information over contexts longer than the training length.

## Short Summary

The paper studies why Mamba-family models lose long-range information when evaluated beyond their pretraining length. It proposes a training-free calibration plus an inference-time change: identify long-memory ("global") channels, and on long inputs let those channels skip the state update for unimportant tokens. The authors report improved PG-19 perplexity, RULER accuracy and LongBench-E accuracy without changing pretrained weights.

## Key Results (paper)

- **LongBench-E:** average accuracy rises from 8.21 to 17.34 for Mamba2-1.3B.
- **RULER with Zamba2-1.2B:**
  - average accuracy at 32k rises from 2.72 to 13.83;
  - S2 passkey retrieval in essays goes 11 → 92 at 16k and 0 → 73 at 32k.
- **PG-19:** vanilla Mamba perplexity exceeds 40 beyond 10k tokens (1.2B–1.4B models), while LongMamba stays below 20 up to 60k.

## This gym

- **Setup:** frozen Mamba2-130M, training-free plug-ins, PG-19 text.
- **Retrieval claim: reproduced.** LongMamba with the paper's settings raises long-range retrieval of a hidden number from 0% to 8% on the hidden test and to 15% on train. Answer NLL drops from 7.9 to 4.6.
- **PG-19 perplexity claim: not reproduced at this scale.** The unmodified 130M model does not collapse on PG-19, even at 60k. LongMamba costs about +0.5–0.9 perplexity at 4k–16k.
- **Room to improve:** a better operating point exists. θ = 0.075, tuned on the train slice, beats the reference on the hidden test. See `HARDENING.md`.

---

# Problem Definition

## Research Question

State-space language models such as Mamba2 run in linear time and keep a fixed-size recurrent state, but they are pretrained on short sequences (2k tokens for the model used here). Beyond that length they tend to forget early information or let their state drift. The question is how to make a *frozen*, pretrained Mamba2 model use information from far back in a long input, well beyond its pretraining length, without retraining it.

## Why It Matters

A long-context model is only useful if it can use distant evidence, not merely accept long inputs. Making an existing SSM use long contexts at inference time, with no retraining, is cheap compared with long-context pretraining or fine-tuning.

## Setting in this gym

- **Model:** Mamba2-130M (`state-spaces/mamba2-130m`), frozen. Its weights are pinned by hash and never change.
- **What a solution controls:** how each layer's recurrent state is updated, one token at a time, through a small plug-in that the evaluator calls (see `briefing/evaluation.md`).
- **Inputs:** long passages of PG-19 books, 4k–16k tokens. Each contains one hidden fact, a random number, far from the end, and ends with a question about it.

## Success Criteria

- **Main criterion:** better long-range retrieval of the hidden number (higher exact-match accuracy, lower answer negative log-likelihood) than the unmodified model.
- **Language modeling must stay good:** perplexity on ordinary book text at long and normal (2k) context lengths should not degrade.
- **Hard constraint:** a solution that retrieves worse than the unmodified model fails outright.

---

# Paper's Method

## Key Contribution

LongMamba extends the effective receptive field of pretrained Mamba models at inference time. It does this without training, by changing how selected state-space channels update on long sequences.

## Approach

**Calibration.**
- The pretrained model is run on a few representative sequences. In the paper these are 5 random 2k-token Pile sequences.
- The method records every channel's step sizes Δ and transition parameters.
- A channel is **global** if its cumulative decay over the training length exceeds a threshold θ. θ is searched per model: 0.05 for Mamba2-1.3B.
- For each global channel, Δ is clamped at its top C% (C = 5 for Mamba2).
- A per-channel lookup table g(S) is built at 1000-token intervals of the input length S. The threshold is chosen so that keeping only tokens with Δ > g(S) reproduces, over S tokens, the cumulative decay the channel had over the training length.

**Inference.**
- The change applies only when an input is longer than the training regime (official rule: int(S / 1000) > 2).
- On such inputs, each global channel uses the original update only for tokens with Δ_t > g(S).
- For every other token, the channel neither decays nor takes input (Ā = 1, B̄ = 0, i.e. Δ = 0).
- Local channels and short inputs are untouched.
- This differs from DeciMamba-style token pruning, which drops tokens for all channels.

## Main Claims

- **Primary:** this training-free receptive-field enlargement improves long-context performance of Mamba-family models: lower PG-19 perplexity at long lengths, and higher RULER and LongBench-E accuracy than the vanilla model.
- **Secondary:** it adds no trained parameters and only modest inference overhead.

## Implementation in this gym

**Calibration.** `method/longmamba_alignment.py` follows the paper's settings:
- 5 random Pile sequences (seed 0) from the official repo's `subseq_thepile.txt`;
- C = 5%;
- the official cumulative-decay rule;
- a lookup table at 1000-token steps up to 64k.

**Hook.** `method/longmamba_hook.py` packages the inference rule as the gym's TorchScript hook, with θ = 0.05 (the paper's Mamba2 value). It returns Δ where Δ > g(S) on global channels and 0 otherwise.

**Run it.** `bash scripts/method.sh` does both steps and scores the train slice.

**Check against the official code.** `method/consistency_check.py` compares the gym's model plus hook with the official CUDA implementation. The largest per-token NLL difference is 0.004.

---

# Evaluation

## What is scored

The evaluator runs the frozen Mamba2-130M itself. It scores two experiments on the same inputs.

Each input is built from one PG-19 book segment and one context length L ∈ {2k, 4k, 6k, 8k, 12k, 16k}:

1. A one-sentence instruction comes first.
2. Book text follows. For a given segment it always ends at the same token, so the windows are nested.
3. For L ≥ 4k, a sentence stating a random 5-digit number is inserted into the book text at least 2.5k tokens before the end.
4. For L ≥ 4k, the input ends with a question asking for the number. The number is the answer.

| experiment | metric | direction | what it is |
|---|---|---|---|
| `pg19_long_context_ppl` (weight 0.3) | `avg_long_ppl` (primary, coefficient 1.0) | lower | Perplexity of the 128 book tokens just before the question, averaged over L = 4k–16k. These are the same tokens at every length. |
| | `short_ctx_ppl` (coefficient 0.25) | lower | Perplexity of the same 128 tokens at L = 2k, the pretraining length. |
| `long_range_passkey_retrieval` (weight 0.7) | `passkey_accuracy` (primary, coefficient 1.0) | higher | Percent of the 200 long inputs (40 segments × 5 lengths) on which every token of the number is the model's top-1 prediction (teacher-forced). |
| | `passkey_answer_nll` (coefficient 1.0) | lower | Mean negative log-likelihood per answer token. |

**Constraint.** A method whose `passkey_answer_nll` is higher than the unmodified model's (`vanilla_mamba_long_context`, scored in the same run) has failed the task. It gets the worst value in every metric of both experiments.

## Method interface

A method is a directory `checkpoints/methods/<name>/` holding `hook.pt`. This is a TorchScript module (`torch.jit.script(...).save(...)`) with this signature:

```python
forward(layer: int, dt: Tensor, x: Tensor, B: Tensor, C: Tensor,
        seq_len: int, start: int, carry: Tensor) -> Tuple[Tensor, Tensor, Tensor]
```

It returns `(dt_decay, dt_input, carry)`.

For every Mamba2 layer, the evaluator passes the inputs of that layer's SSM for positions `[start, start + n)`:
- `dt`: (batch, n, heads), the softplus step size;
- `x`: (batch, n, heads, headdim);
- `B`, `C`: (batch, n, d_state);
- `seq_len`: the total input length.

The SSM then uses:
- `exp(dt_decay * A)` as the per-token state decay;
- `dt_input * B x` as the per-token state input.

Returning `dt, dt` reproduces the unmodified model.

**Call pattern.** The context before the scored tokens arrives in one call (`start = 0`). Each scored token then arrives alone (`n = 1`), so a hook never sees a token before it has been predicted.

**Carry.** `carry` (first dimension = batch) lets the hook keep per-sequence state between calls of the same layer. It starts as shape (batch, 0).

**Fresh copy.** A fresh copy of the hook is loaded for every evaluation pass.

A minimal working hook is `baseline/identity_hook.py`.

**A method fails** (worst values everywhere) if any of these happens:
- the hook is missing or larger than 16 MiB;
- it is not TorchScript;
- it uses file, serialization or Python-callback ops (only `aten::` and `prim::` ops are allowed);
- it raises an error;
- it returns wrongly shaped, negative or non-finite step sizes;
- it makes the model produce non-finite logits;
- it fails the retrieval constraint above.

**Worst values:** ppl 50288 (uniform over the vocabulary), accuracy 0, NLL ln 50288 ≈ 10.83.

## Baselines

The evaluator scores `vanilla_mamba_long_context`, the unmodified model, in every run as the comparison point. The model weights, config and tokenizer are SHA-256 pinned. Any other checkpoint makes the whole run fail.

## Protocol

| | train slice (visible) | test slice (hidden) |
|---|---|---|
| text | 40 segments from the PG-19 *validation* books that `scripts/download.sh` fetches | 40 segments from PG-19 *test* books, held only by the hidden evaluator |
| command | `bash scripts/evaluate_train.sh` | `bash scripts/evaluate_test.sh` |
| writes | `scoring/scores_train.json` | `scoring/scores_test.json` |

Each slice has its own seed, its own numbers and its own wording of the hidden-number sentence.

Both scripts take no arguments and score every method directory on disk. They delete any existing score file first and recompute every number.

**Cost.** Scoring is deterministic: fp32, TF32 off, no time limits. On one A100 it takes about 35–45 s per method.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 49m | **GPU**: 2.4h
- **Jobs**: 13 total (10 completed, 2 failed)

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

### [2026-12-18] - core_claim_plus (hardening)
- Hardened the hidden test (see `HARDENING.md`). The evaluators now run the pinned Mamba2-130M themselves through a TorchScript hook interface and compute every number.
- Both experiments are now scored on the same PG-19 inputs: long-context ppl, plus retrieval of a hidden number 2.5k-16k tokens back.
- A method that retrieves worse than the unmodified model fails.
- Reference (paper settings, θ = 0.05) on the hidden test: retrieval 0% -> 8.0% (answer NLL 7.86 -> 4.61); train 0% -> 15.0%.
- The PG-19 ppl gain does not appear at 130M: vanilla does not collapse up to 60k; LongMamba costs +0.5 ppl at 4k-16k.
- θ ablation, calibration-seed spread, calibration data and channel ablations reproduced; train-chosen θ = 0.075 beats the reference on the hidden test.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
