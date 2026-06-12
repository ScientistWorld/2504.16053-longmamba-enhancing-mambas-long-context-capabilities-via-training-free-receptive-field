# Scientist Constraints

## Model

Use the provided Mamba2-130M checkpoint in `data/downloads/mamba2-130m` for this scaled gym. Do not switch to a larger checkpoint, a Transformer, or an ensemble. The benchmark is intended to measure inference-time long-context improvements for a fixed Mamba-family model, not gains from model scaling.

## Data

Use the provided text sources from the official LongMamba repository for calibration and evaluation unless adding a separate, clearly named experiment. Do not use evaluation text for supervised training or tune parameters on the target-token losses.

## Training

Do not fine-tune, train adapters, or update pretrained weights for the main experiment. Methods may compute calibration statistics, lookup tables, masks, or other inference-time control data from the calibration text.

## Evaluation

Keep the evaluator interface fixed: a method writes `checkpoints/longmamba_outputs/ppl_results.json`, and `scripts/evaluate.sh` reads that artifact without importing `method/`. Use the same context lengths, number of windows, target-token count, and tokenizer when comparing against the provided scores.

## Compliance Checklist

- [ ] Uses `data/downloads/mamba2-130m` as the base checkpoint
- [ ] Does not replace the SSM language model with a Transformer or ensemble
- [ ] Does not update pretrained model weights for the main experiment
- [ ] Uses the fixed evaluation artifact format consumed by `scripts/evaluate.sh`
- [ ] Reports parameter increase and weight-update counts alongside perplexity
