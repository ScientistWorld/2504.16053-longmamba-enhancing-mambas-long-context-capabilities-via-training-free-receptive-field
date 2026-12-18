# Evaluation Targets

Both experiments are scored by the evaluator from the same inputs. Run them with:
- `bash scripts/evaluate_train.sh` (visible train slice);
- `bash scripts/evaluate_test.sh` (hidden test slice).

Each script scores every method under `checkpoints/methods/`.

## Primary: long_range_passkey_retrieval (weight 0.7)

Tests whether the frozen model can retrieve a fact (a random 5-digit number) stated 2.5k–16k tokens earlier in a long book passage, when asked for it at the end.

- **`passkey_accuracy`** (primary, higher is better): percent of inputs on which the whole number is predicted exactly.
- **`passkey_answer_nll`** (lower is better): mean NLL per answer token.
- **Constraint:** `passkey_answer_nll` must not be worse than the unmodified model's. Otherwise the run is scored as failed, with the worst value in every metric.

## pg19_long_context_ppl (weight 0.3)

Tests whether ordinary language modeling on long book text holds up.

- **`avg_long_ppl`** (primary, lower is better): perplexity of 128 fixed book tokens at context lengths 4k–16k.
- **`short_ctx_ppl`** (lower is better): the same tokens at 2k context, the pretraining length. Behaviour on normal-length inputs must not degrade.
