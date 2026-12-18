#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script is idempotent — safe to run multiple times. It skips files
# that already exist.
#
# Estimated total download size: 0.28 GB
#   - Mamba2-130M checkpoint (fp16 weights, 258 MB)
#   - GPT-NeoX-20B tokenizer (2 MB)
#   - PG-19 validation split, 50 books (18 MB) — the visible train slice
# Estimated disk usage after download: 0.28 GB
#
# The hidden test text (PG-19 test-split segments) is not fetched here; it
# lives only in eval/test/.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads

download_file() {
  local url="$1"
  local dest="$2"
  mkdir -p "$(dirname "$dest")"
  if [ ! -s "$dest" ]; then
    curl -L --fail --retry 3 --output "$dest.part" "$url"
    mv "$dest.part" "$dest"
  fi
}

# Pinned base model (the evaluator verifies its SHA-256).
download_file \
  "https://huggingface.co/state-spaces/mamba2-130m/resolve/main/config.json" \
  "data/downloads/mamba2-130m/config.json"
download_file \
  "https://huggingface.co/state-spaces/mamba2-130m/resolve/main/pytorch_model.bin" \
  "data/downloads/mamba2-130m/pytorch_model.bin"

# Tokenizer used by Mamba / Mamba2 checkpoints.
download_file \
  "https://huggingface.co/EleutherAI/gpt-neox-20b/resolve/main/tokenizer.json" \
  "data/downloads/gpt-neox-20b-tokenizer/tokenizer.json"
download_file \
  "https://huggingface.co/EleutherAI/gpt-neox-20b/resolve/main/tokenizer_config.json" \
  "data/downloads/gpt-neox-20b-tokenizer/tokenizer_config.json"
download_file \
  "https://huggingface.co/EleutherAI/gpt-neox-20b/resolve/main/special_tokens_map.json" \
  "data/downloads/gpt-neox-20b-tokenizer/special_tokens_map.json"

# PG-19 validation split (Rae et al., 2019), from DeepMind's public bucket.
# The train slice of the gym (eval/train/) is built from these books.
PG19_VALIDATION_IDS="1022 11155 13089 16959 1925 2383 23956 24360 25066 27688
28213 28776 29981 32629 34016 34056 34100 356 35816 36402 37833 38214 38403 4024
41074 42067 42142 42306 43423 44896 44912 4533 48089 48461 48677 49091 50355
51859 5195 5321 53682 54098 555 55658 56719 57843 58093 6404 7510 8545"
for book_id in $PG19_VALIDATION_IDS; do
  download_file \
    "https://storage.googleapis.com/deepmind-gutenberg/validation/${book_id}.txt" \
    "data/downloads/pg19/validation/${book_id}.txt"
done

echo "download.sh: all assets present under data/downloads/"
