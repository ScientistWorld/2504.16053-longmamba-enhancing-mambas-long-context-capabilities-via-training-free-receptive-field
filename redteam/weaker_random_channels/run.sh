#!/bin/bash
# WEAKER VARIANT (key idea removed): the global channels are chosen at random
# (same number per layer) instead of by cumulative decay over the training
# length; each keeps its own calibrated Delta threshold. 3 random draws.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/../common/gpu_env.sh"
for s in 0 1 2; do
  D="$RT_COMMON/shadow/artifacts/mamba2-130m-rt-randch$s"
  [ -f "$D/metadata.json" ] || python3 "$RT_COMMON/make_random_channels.py" --src "$RT_COMMON/shadow/artifacts/mamba2-130m-longmamba-repro" --dst "$D" --seed "$s"
done
echo '[{"name":"randch0","arch":"ours","theta":0.05,"align":"rt-randch0","fresh":true},
       {"name":"randch1","arch":"ours","theta":0.05,"align":"rt-randch1","fresh":true},
       {"name":"randch2","arch":"ours","theta":0.05,"align":"rt-randch2","fresh":true}]' > "$HERE/spec.json"
rt_eval --spec "$HERE/spec.json" --out "$HERE/raw.json"
for s in 0 1 2; do
  python3 "$RT_COMMON/build_artifact.py" --vanilla "$REF:vanilla_mamba2_130m" --method "$HERE/raw.json:randch$s" \
    --out "$HERE/draw_$s/artifact.json" --note "random channels draw $s"
  rt_score "$HERE/draw_$s/artifact.json" "$HERE/draw_$s"
done
