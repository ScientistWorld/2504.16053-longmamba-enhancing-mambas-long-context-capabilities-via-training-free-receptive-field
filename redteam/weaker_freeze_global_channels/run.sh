#!/bin/bash
# WEAKER VARIANT (key idea removed): same decay-selected global channels, but no
# Delta-threshold filtering -- the selected channels are frozen (Delta*0: they
# never update) on long inputs. This is the official code's b=0 branch.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/../common/gpu_env.sh"
echo '[{"name":"freeze","arch":"ours","theta":0.05,"b":0.0,"fresh":true}]' > "$HERE/spec.json"
rt_eval --spec "$HERE/spec.json" --out "$HERE/raw.json"
python3 "$RT_COMMON/build_artifact.py" --vanilla "$REF:vanilla_mamba2_130m" --method "$HERE/raw.json:freeze" \
  --out "$HERE/artifact.json" --note "global channels frozen (b=0)"
rt_score "$HERE/artifact.json" "$HERE"
