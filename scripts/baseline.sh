#!/bin/bash
# Baselines. The paper's baseline — the same pretrained checkpoint in its
# default inference mode ("vanilla_mamba_long_context") — is computed by the
# evaluator itself on every run, so it cannot be altered by a method.
# baseline/identity_hook.py writes the equivalent identity hook, which is also
# the minimal template of the method interface.
#
# Usage: bash scripts/baseline.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

bash scripts/evaluate.sh
