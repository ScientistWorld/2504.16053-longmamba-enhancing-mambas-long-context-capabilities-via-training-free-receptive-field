#!/bin/bash
# Build redteam/common/shadow: symlinks to the official LongMamba code path plus a
# private artifacts/ dir, so red-team calibration variants never write into method/.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
S="$REPO/redteam/common/shadow"
O="$REPO/method/official_longmamba"
mkdir -p "$S/artifacts"
for f in mamba_ssm load_model_from_config.py utils.py custom_datasets configs; do
  ln -sfn "$O/$f" "$S/$f"
done
ln -sfn "$O/artifacts/mamba2-130m-longmamba-repro" "$S/artifacts/mamba2-130m-longmamba-repro"
echo "$S"
