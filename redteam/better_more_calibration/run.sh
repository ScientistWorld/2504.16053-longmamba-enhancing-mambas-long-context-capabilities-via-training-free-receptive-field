#!/bin/bash
# CANDIDATE BETTER VARIANT (more data): calibrate the Delta lookup table on 16
# Pile sequences instead of 4 (paper: 5). Everything else as the reference.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/../common/gpu_env.sh"
rt_align rt-calib16 --num-samples 16 --seed -1
echo '[{"name": "calib16", "arch": "ours", "theta": 0.05, "align": "rt-calib16", "fresh": true}]' > "$HERE/spec.json"
rt_eval --spec "$HERE/spec.json" --out "$HERE/raw.json"
python3 "$RT_COMMON/build_artifact.py" --vanilla "$REF:vanilla_mamba2_130m" --method "$HERE/raw.json:calib16" \
  --out "$HERE/artifact.json" --note "16 calibration sequences"
rt_score "$HERE/artifact.json" "$HERE"
