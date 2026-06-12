# Paper's Method

## Key Contribution

LongMamba extends the effective receptive field of pretrained Mamba models at inference time. It does this without training by modifying how selected state-space channels update on long sequences.

## Approach

The method first calibrates the pretrained model on representative text and records the state-space Delta values and transition parameters. It identifies global channels whose cumulative decay over the training-length context is large enough to indicate long-range memory.

For those global channels, LongMamba computes per-channel Delta thresholds for longer sequence lengths. During inference on a long sequence, tokens whose Delta falls below the threshold do not update or decay the selected channel state: the effective transition becomes identity and the input contribution becomes zero for that channel and token. Tokens above the threshold use the original Mamba update. This keeps the accumulated decay for long contexts closer to the decay seen at training length.

## Main Claims

The primary claim is that this training-free receptive-field enlargement improves long-context performance for Mamba-family language models. The paper reports lower PG19 perplexity at long lengths and higher RULER and LongBench-E accuracy than the vanilla model. A secondary claim is that the change is lightweight, adding no new trained parameters and only modest inference overhead.
