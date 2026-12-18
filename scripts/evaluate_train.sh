#!/bin/bash
# Visible train-slice evaluator (PG-19 validation books). Scores every method
# under checkpoints/methods/<name>/hook.pt plus the built-in vanilla baseline by
# running the pinned model itself, and writes scoring/scores_train.json.
# Needs one GPU (falls back to CPU, much slower).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p scoring
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
rm -f scoring/scores_train.json
python eval/train/evaluate.py
