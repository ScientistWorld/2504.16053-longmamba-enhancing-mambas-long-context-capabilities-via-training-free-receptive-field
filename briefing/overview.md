# Overview

- **Paper ID:** 2504.16053
- **Title:** LongMamba: Enhancing Mamba's Long-Context Capabilities via Training-Free Receptive Field Enlargement
- **Domain:** Long-context language modeling / state-space models
- **TL;DR:** LongMamba modifies pretrained Mamba inference so selected state channels preserve information over contexts longer than the training length.

## Short Summary

The paper studies why Mamba-family models lose long-range information when evaluated beyond their trained context length. It proposes a training-free calibration and inference modification that identifies long-memory channels and skips low-importance state updates for those channels on long inputs. The authors report improved PG19 perplexity, RULER accuracy, and LongBench-E accuracy without changing pretrained weights.

## Key Results

- On LongBench-E, the paper reports average accuracy rising from 8.21 to 17.34 for Mamba2-1.3B.
- On RULER with Zamba2-1.2B, the paper reports average accuracy at 32k rising from 2.72 to 13.83.
- On PG19, the paper reports vanilla Mamba perplexity exceeding 40 after 10k tokens while LongMamba remains below 20 up to substantially longer contexts.
