# Research Direction

## Research Problem

Extend the usable context of a pretrained Mamba-family state-space language model without retraining it. The model should *use* information far beyond its 2k-token pretraining length, not merely survive long inputs.

## Core Contribution Area

Training-free or calibration-time control of the recurrent state dynamics of a frozen SSM. That is: which tokens each layer, head and channel writes into its state, and how fast that state forgets, as a function of the input and its length.

## Approach Scope

In bounds:
- calibration procedures;
- per-channel or per-head step-size rules;
- token selection;
- length-dependent schedules;
- small learned controllers inside the hook, fitted on allowed data.

The frozen Mamba2-130M must stay the only sequence model.

## What a better method looks like

- **Retrieval goes up:** higher retrieval accuracy and lower answer NLL on hidden facts thousands of tokens back.
- **Language modeling does not suffer:** long-context perplexity on ordinary book text stays at or below the unmodified model's, and 2k-context behaviour is unchanged.
- **Forgetting is not a solution.** Methods that win perplexity by forgetting distant context fail the retrieval constraint.

## Out of Bounds

- changing, fine-tuning or swapping model weights;
- larger checkpoints, Transformers, ensembles or retrieval systems outside the model;
- tuning on the PG-19 test split.
