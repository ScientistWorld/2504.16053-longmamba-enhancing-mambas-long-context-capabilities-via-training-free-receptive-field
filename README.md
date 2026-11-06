# LongMamba: Enhancing Mamba's Long Context Capabilities via Training-Free Receptive Field Enlargement

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2504.16053"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2504.16053-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2504.16053](https://arxiv.org/abs/2504.16053) |
|:---|:---|
| **Domain** | Long-context language modeling / state-space models |
| **TL;DR** | LongMamba modifies pretrained Mamba inference so selected state channels preserve information over contexts longer than the training length. |

## Summary

The paper studies why Mamba-family models lose long-range information when evaluated beyond their trained context length. It proposes a training-free calibration and inference modification that identifies long-memory channels and skips low-importance state updates for those channels on long inputs. The authors report improved PG19 perplexity, RULER accuracy, and LongBench-E accuracy without changing pretrained weights.

## Problem

State-space language models can process long sequences efficiently, but their quality often collapses when evaluated on contexts much longer than those used during training. The problem is to preserve useful information from very early tokens while evaluating long-context language modeling and retrieval-style tasks.

## The paper's method

LongMamba extends the effective receptive field of pretrained Mamba models at inference time. It does this without training by modifying how selected state-space channels update on long sequences.

## Key results of the paper

- On LongBench-E, the paper reports average accuracy rising from 8.21 to 17.34 for Mamba2-1.3B.
- On RULER with Zamba2-1.2B, the paper reports average accuracy at 32k rising from 2.72 to 13.83.
- On PG19, the paper reports vanilla Mamba perplexity exceeding 40 after 10k tokens while LongMamba remains below 20 up to substantially longer contexts.

## Run it

```bash
pip install sciworld
sw research 2504.16053 --mode innovate --agent claude-code
sw evaluate 2504.16053
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

