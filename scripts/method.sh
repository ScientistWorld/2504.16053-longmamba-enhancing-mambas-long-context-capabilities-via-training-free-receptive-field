#!/bin/bash
# Run the paper's method (LongMamba, training-free) and score it on the visible train slice.
#
#   1. calibration (paper settings): 5 randomly sampled 2k-token Pile sequences
#      (fixed seed 0), Delta clamped at the top 5% per channel, cumulative decay
#      per channel over the training length, Delta-threshold lookup table g(S)
#      at 1000-token intervals;
#   2. the inference-time rule (theta = 0.05, the paper's Mamba2 setting) is
#      packaged as the gym's method hook: checkpoints/methods/longmamba_long_context/hook.pt;
#   3. scripts/evaluate_train.sh scores every method under checkpoints/methods/.
#
# Usage: bash scripts/method.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

export LONGMAMBA_TOKENIZER="$REPO_ROOT/data/downloads/gpt-neox-20b-tokenizer"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

python method/longmamba_alignment.py \
  --model data/downloads/mamba2-130m \
  --tokenizer data/downloads/gpt-neox-20b-tokenizer \
  --align-name mamba2-130m-longmamba-repro \
  --calibration-text method/official_longmamba/subseq_thepile.txt \
  --num-samples 5 --sample-seed 0 \
  --train-length 2000 --clamp-frac 0.05 \
  --out-calibration checkpoints/longmamba_calibration/pile5_seed0.pt

python method/longmamba_hook.py \
  --calibration checkpoints/longmamba_calibration/pile5_seed0.pt \
  --theta 0.05 \
  --out checkpoints/methods/longmamba_long_context/hook.pt

bash scripts/evaluate_train.sh
