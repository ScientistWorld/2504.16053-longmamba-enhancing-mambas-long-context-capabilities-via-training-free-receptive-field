#!/bin/bash
# Reproduce the paper's method end-to-end on this gym: calibration, hook,
# train-slice scores (scripts/method.sh). The hidden test is run separately
# with scripts/evaluate_test.sh (no arguments).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

bash scripts/method.sh
