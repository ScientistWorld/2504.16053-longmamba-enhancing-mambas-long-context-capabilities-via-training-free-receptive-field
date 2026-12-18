#!/bin/bash
# Hidden test-slice evaluator (PG-19 test segments held only in eval/test/).
# Takes no arguments: scores every method under checkpoints/methods/<name>/hook.pt
# plus the built-in vanilla baseline by running the pinned model itself, and
# writes scoring/scores_test.json (a failed method gets worst values).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p scoring
rm -f scoring/scores_test.json
python eval/test/evaluate.py
