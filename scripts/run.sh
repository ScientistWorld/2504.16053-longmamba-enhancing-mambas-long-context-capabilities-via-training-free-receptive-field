#!/bin/bash
# Reproduce the reference end to end on one GPU:
#   1. scripts/method.sh  - LongMamba calibration (paper settings) -> hook -> train-slice scores
#   2. scripts/evaluate_test.sh - hidden-test scores for every method under checkpoints/methods/
# The full hardening check (variants, ablations, shortcuts) is redteam/hardening/run_hardening.sh.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
bash scripts/method.sh
cp scoring/scores_train.json scoring/scores.json
bash scripts/evaluate_test.sh
