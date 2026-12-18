#!/bin/bash
# Run the ResearchGym train/test scoring split over existing method artifacts.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

bash scripts/evaluate_train.sh "$REPO_ROOT/checkpoints"
bash scripts/evaluate_test.sh "$REPO_ROOT/checkpoints"
