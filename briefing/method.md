# Paper's Method

## Key Contribution

LongMamba extends the effective receptive field of pretrained Mamba models at inference time. It does this without training by modifying how selected state-space channels update on long sequences.

## Approach

The method first calibrates the pretrained model on representative text and records the state-space Delta values and transition parameters. It identifies global channels using cumulative decay over the training-length context and a channel-selection threshold `theta`. In the paper, the authors calibrate from five Pile sequences, clamp extreme Delta values by a searched percentage, and build a per-channel lookup table `g(S)` at 1000-token intervals for target sequence lengths.

For those global channels, LongMamba computes per-channel Delta thresholds for longer sequence lengths. During inference on a long sequence, tokens whose Delta falls below the threshold do not update or decay the selected channel state: the effective transition becomes identity and the input contribution becomes zero for that channel and token. Tokens above the threshold use the original Mamba update. This differs from DeciMamba-style token pruning because it filters state updates only for selected global channels rather than pruning tokens for all channels in later layers.

## Main Claims

The primary claim is that this training-free receptive-field enlargement improves long-context performance for Mamba-family language models. The paper reports lower PG19 perplexity at long lengths and higher RULER and LongBench-E accuracy than the vanilla model. A secondary claim is that the change is lightweight, adding no new trained parameters and only modest inference overhead.
