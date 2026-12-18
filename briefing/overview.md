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
