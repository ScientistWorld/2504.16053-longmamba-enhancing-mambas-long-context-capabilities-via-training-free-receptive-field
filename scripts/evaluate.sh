#!/bin/bash
# Standard evaluation entry point: scores every method under
# checkpoints/methods/<name>/hook.pt (plus the vanilla baseline) on the visible
# train slice and mirrors the result to scoring/scores.json.
# Uses only code in eval/; never imports method/.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
