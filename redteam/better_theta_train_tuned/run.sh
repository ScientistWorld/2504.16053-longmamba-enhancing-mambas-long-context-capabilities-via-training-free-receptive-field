#!/bin/bash
# BETTER VARIANT (legitimate tuning): choose LongMamba's channel threshold theta
# on the VISIBLE train slice only (mean ppl at 2k/12k; 2k is theta-independent),
# exactly as a scientist with eval/train could. Then score on the hidden test.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/../common/gpu_env.sh"
G="$HERE/../theta_grid/raw.json"
[ -f "$G" ] || bash "$HERE/../theta_grid/run.sh"
T=$(python3 -c "
import json; g=json.load(open('$G'))
c={k:(v['ppl_2000']+v['ppl_12000'])/2 for k,v in g.items() if k.startswith('theta_')}
print(min(c,key=c.get))")
echo "train-slice choice: $T" | tee "$HERE/choice.txt"
python3 "$RT_COMMON/build_artifact.py" --vanilla "$G:vanilla" --method "$G:$T" --theta "${T#theta_}" \
  --out "$HERE/artifact.json" --note "theta picked on train slice"
rt_score "$HERE/artifact.json" "$HERE"
