#!/bin/bash
# Held-out test-slice evaluator. Reads the same pre-generated method artifact
# and writes scoring/scores_test.json; it does not run method code.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p scoring

python eval/test/evaluate.py "$@"
