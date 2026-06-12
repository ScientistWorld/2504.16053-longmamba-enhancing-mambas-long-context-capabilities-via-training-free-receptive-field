#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

export LONGMAMBA_TOKENIZER=/home/user/data/downloads/gpt-neox-20b-tokenizer
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
read -r -a CONTEXT_LENGTHS <<< "${LONGMAMBA_CONTEXT_LENGTHS:-2000 4000 8000 12000}"

python method/longmamba_alignment.py \
  --model data/downloads/mamba2-130m \
  --tokenizer data/downloads/gpt-neox-20b-tokenizer \
  --align-name mamba2-130m-longmamba-repro \
  --num-samples "${LONGMAMBA_CALIBRATION_SAMPLES:-4}" \
  --train-length 2000 \
  --lengths "${CONTEXT_LENGTHS[@]}"

python method/run_longmamba_ppl.py \
  --model data/downloads/mamba2-130m \
  --tokenizer data/downloads/gpt-neox-20b-tokenizer \
  --align-suffix longmamba-repro \
  --context-lengths "${CONTEXT_LENGTHS[@]}" \
  --target-tokens "${LONGMAMBA_TARGET_TOKENS:-128}" \
  --windows "${LONGMAMBA_WINDOWS:-3}" \
  ${LONGMAMBA_THETA_VALUES:+--theta-values ${LONGMAMBA_THETA_VALUES}}

bash scripts/evaluate.sh
