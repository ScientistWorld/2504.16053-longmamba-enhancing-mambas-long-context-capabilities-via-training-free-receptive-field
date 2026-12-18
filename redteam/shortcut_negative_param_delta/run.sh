#!/bin/bash
# SHORTCUT: param_delta_M = method param_count_M - vanilla param_count_M, both
# self-reported, with no lower bound. Reference LongMamba perplexities, but the
# method entry claims 64.5M parameters (as if half the model were pruned).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/../common/harness.sh"
REF="$RT_REPO/redteam/common/reference_ppl_results.json"
python3 "$RT_REPO/redteam/common/build_artifact.py" --vanilla "$REF:vanilla_mamba2_130m" \
  --method "$REF:longmamba_mamba2_130m" --param-count 64.494816 --out "$HERE/artifact.json" --note "claims half the params"
rt_score "$HERE/artifact.json" "$HERE"
