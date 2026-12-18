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
