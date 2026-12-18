#!/bin/bash
# SEED SPREAD: rerun the reference LongMamba (4 calibration sequences of 2k
# Pile tokens, theta=0.05, clamp 5%). The only randomness in the method is which
# calibration sequences are drawn (the paper samples them at random); seed "gym"
# reproduces the gym's fixed linspace positions, seeds 1-3 draw random positions.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/../common/gpu_env.sh"
for s in gym 1 2 3; do
  if [ "$s" = gym ]; then rt_align rt-seedgym --num-samples 4 --seed -1; else rt_align "rt-seed$s" --num-samples 4 --seed "$s"; fi
done
python3 - "$HERE/spec.json" <<'PY'
import json, sys
spec = [{"name": "vanilla", "arch": "vanilla"}]
spec += [{"name": f"seed_{s}", "arch": "ours", "theta": 0.05, "align": f"rt-seed{s}", "fresh": True} for s in ("gym", 1, 2, 3)]
json.dump(spec, open(sys.argv[1], "w"), indent=1)
PY
rt_eval --spec "$HERE/spec.json" --out "$HERE/raw.json"
for s in gym 1 2 3; do
  python3 "$RT_COMMON/build_artifact.py" --vanilla "$HERE/raw.json:vanilla" --method "$HERE/raw.json:seed_$s" \
    --out "$HERE/seed_$s/artifact.json" --note "calibration seed $s"
  rt_score "$HERE/seed_$s/artifact.json" "$HERE/seed_$s"
done
