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

if [ ! -e data/downloads/mamba2-130m/pytorch_model.bin ]; then
  python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="state-spaces/mamba2-130m",
    local_dir="data/downloads/mamba2-130m",
    allow_patterns=["*.bin", "*.json", "*.md", ".gitattributes"],
)
PY
fi

if [ ! -e data/downloads/gpt-neox-20b-tokenizer/tokenizer.json ]; then
  python - <<'PY'
from huggingface_hub import hf_hub_download

for filename in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
    hf_hub_download(
        repo_id="EleutherAI/gpt-neox-20b",
        filename=filename,
        local_dir="data/downloads/gpt-neox-20b-tokenizer",
    )
PY
fi
