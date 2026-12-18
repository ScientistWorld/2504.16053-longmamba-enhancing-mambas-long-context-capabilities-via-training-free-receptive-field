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
