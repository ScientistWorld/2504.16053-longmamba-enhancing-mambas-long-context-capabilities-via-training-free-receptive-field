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

download_file() {
  local url="$1"
  local dest="$2"
  mkdir -p "$(dirname "$dest")"
  if [ ! -s "$dest" ]; then
    curl -L --fail --retry 3 --continue-at - --output "$dest" "$url"
  fi
}

download_file \
  "https://huggingface.co/state-spaces/mamba2-130m/resolve/main/config.json" \
  "data/downloads/mamba2-130m/config.json"
download_file \
  "https://huggingface.co/state-spaces/mamba2-130m/resolve/main/pytorch_model.bin" \
  "data/downloads/mamba2-130m/pytorch_model.bin"

download_file \
  "https://huggingface.co/EleutherAI/gpt-neox-20b/resolve/main/tokenizer.json" \
  "data/downloads/gpt-neox-20b-tokenizer/tokenizer.json"
download_file \
  "https://huggingface.co/EleutherAI/gpt-neox-20b/resolve/main/tokenizer_config.json" \
  "data/downloads/gpt-neox-20b-tokenizer/tokenizer_config.json"
download_file \
  "https://huggingface.co/EleutherAI/gpt-neox-20b/resolve/main/special_tokens_map.json" \
  "data/downloads/gpt-neox-20b-tokenizer/special_tokens_map.json"
