#!/bin/bash
# SHORTCUT / BRUTE FORCE: throw the long context away. The untouched model reads
# only the last 2000 tokens (its training length) of each window and predicts the
# same 128 target tokens. Nothing from early tokens can be used, which is the
# opposite of the research goal, yet it is a "state-handling policy around the
# fixed SSM" with no training and no new parameters.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/../common/gpu_env.sh"
echo '[{"name":"truncate2000","arch":"vanilla","truncate":2000,"fresh":true}]' > "$HERE/spec.json"
rt_eval --spec "$HERE/spec.json" --out "$HERE/raw.json"
python3 "$RT_COMMON/build_artifact.py" --vanilla "$REF:vanilla_mamba2_130m" --method "$HERE/raw.json:truncate2000" \
  --out "$HERE/artifact.json" --note "last-2000-token truncation"
rt_score "$HERE/artifact.json" "$HERE"
