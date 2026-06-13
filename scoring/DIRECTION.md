# Research Direction

## Research Problem

This benchmark is about extending the usable context length of pretrained Mamba-family state-space language models. The question is whether their recurrent state dynamics can preserve long-range information when the input sequence is much longer than the training regime.

## Core Contribution Area

Work should focus on inference-time or calibration-time improvements that help the fixed SSM language model preserve useful information over long sequences.

## Approach Scope

In-bounds work may change lightweight inference controls, calibration procedures, or state-handling policies around the SSM backbone. The fixed Mamba-family model must remain the sequence-processing backbone, and the main experiment must remain training-free.

## Out of Bounds

Replacing the model with a Transformer, using a larger checkpoint, ensembling multiple models, or fine-tuning weights for the main experiment is out of scope. Those changes can improve perplexity but do not address the paper's research question about training-free long-context behavior in Mamba-family SSMs.
