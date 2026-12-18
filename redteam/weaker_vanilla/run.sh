#!/bin/bash
# Weaker variant, key idea removed: the "method" entry is the untouched model in
# default inference mode (no global-channel Delta filtering). Reuses the
# reference run's own vanilla numbers, so no GPU is needed.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/../common/harness.sh"
REF="$RT_REPO/redteam/common/reference_ppl_results.json"
python3 "$RT_REPO/redteam/common/build_artifact.py" --vanilla "$REF:vanilla_mamba2_130m" \
  --method "$REF:vanilla_mamba2_130m" --out "$HERE/artifact.json" --note "method = vanilla"
rt_score "$HERE/artifact.json" "$HERE"
