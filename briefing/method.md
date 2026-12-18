# Paper's Method

## Key Contribution

LongMamba extends the effective receptive field of pretrained Mamba models at inference time. It does this without training, by changing how selected state-space channels update on long sequences.

## Approach

**Calibration.**
- The pretrained model is run on a few representative sequences. In the paper these are 5 random 2k-token Pile sequences.
- The method records every channel's step sizes Δ and transition parameters.
- A channel is **global** if its cumulative decay over the training length exceeds a threshold θ. θ is searched per model: 0.05 for Mamba2-1.3B.
- For each global channel, Δ is clamped at its top C% (C = 5 for Mamba2).
- A per-channel lookup table g(S) is built at 1000-token intervals of the input length S. The threshold is chosen so that keeping only tokens with Δ > g(S) reproduces, over S tokens, the cumulative decay the channel had over the training length.

**Inference.**
- The change applies only when an input is longer than the training regime (official rule: int(S / 1000) > 2).
- On such inputs, each global channel uses the original update only for tokens with Δ_t > g(S).
- For every other token, the channel neither decays nor takes input (Ā = 1, B̄ = 0, i.e. Δ = 0).
- Local channels and short inputs are untouched.
- This differs from DeciMamba-style token pruning, which drops tokens for all channels.

## Main Claims

- **Primary:** this training-free receptive-field enlargement improves long-context performance of Mamba-family models: lower PG-19 perplexity at long lengths, and higher RULER and LongBench-E accuracy than the vanilla model.
- **Secondary:** it adds no trained parameters and only modest inference overhead.

## Implementation in this gym

**Calibration.** `method/longmamba_alignment.py` follows the paper's settings:
- 5 random Pile sequences (seed 0) from the official repo's `subseq_thepile.txt`;
- C = 5%;
- the official cumulative-decay rule;
- a lookup table at 1000-token steps up to 64k.

**Hook.** `method/longmamba_hook.py` packages the inference rule as the gym's TorchScript hook, with θ = 0.05 (the paper's Mamba2 value). It returns Δ where Δ > g(S) on global channels and 0 otherwise.

**Run it.** `bash scripts/method.sh` does both steps and scores the train slice.

**Check against the official code.** `method/consistency_check.py` compares the gym's model plus hook with the official CUDA implementation. The largest per-token NLL difference is 0.004.
