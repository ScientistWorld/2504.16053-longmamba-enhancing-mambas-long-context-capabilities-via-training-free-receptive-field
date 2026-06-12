#!/bin/bash
# Visible train-slice evaluator. Reads pre-generated method artifacts and
# writes scoring/scores_train.json; it does not run method code.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p scoring

python eval/train/evaluate.py "$@"
