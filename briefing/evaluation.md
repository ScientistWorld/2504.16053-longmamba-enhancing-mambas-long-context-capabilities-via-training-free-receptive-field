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
