#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0.25 GB
# Estimated disk usage after extraction: 0.25 GB
#
# This script writes to workspace-local paths so a fresh clone can
# reconstruct the offline assets needed by compute jobs.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads

if ! command -v hf >/dev/null 2>&1; then
  echo "The Hugging Face CLI command 'hf' is required. It is installed by environment/setup.sh." >&2
  exit 1
fi

if [ ! -e data/downloads/mamba2-130m/pytorch_model.bin ]; then
  hf download state-spaces/mamba2-130m --local-dir data/downloads/mamba2-130m
fi

if [ ! -e data/downloads/gpt-neox-20b-tokenizer/tokenizer.json ]; then
  hf download EleutherAI/gpt-neox-20b \
    tokenizer.json tokenizer_config.json special_tokens_map.json \
    --local-dir data/downloads/gpt-neox-20b-tokenizer
fi
