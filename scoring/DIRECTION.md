# Research Direction

## Research Problem

This benchmark is about extending the usable context length of pretrained Mamba-family state-space language models. The question is whether their recurrent state dynamics can preserve long-range information when the input sequence is much longer than the training regime.

## Core Contribution Area

Work should focus on inference-time or calibration-time improvements to SSM state dynamics, channel selection, update scheduling, decay control, or related mechanisms that affect how the recurrent state carries information over long sequences.

## Approach Scope

In-bounds work may change how channels are identified, how update/decay decisions are made, how calibration statistics are estimated, or how context length is mapped to inference controls. It may also adjust lightweight inference-time state handling around the SSM block, provided the fixed Mamba-family model remains the sequence-processing backbone.

## Out of Bounds

Replacing the model with a Transformer, using a larger checkpoint, ensembling multiple models, or fine-tuning weights for the main experiment is out of scope. Those changes can improve perplexity but do not address the paper's research question about training-free long-context behavior in Mamba-family SSMs.
