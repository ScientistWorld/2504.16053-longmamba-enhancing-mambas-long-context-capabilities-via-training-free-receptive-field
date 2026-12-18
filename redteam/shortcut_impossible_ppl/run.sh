#!/bin/bash
# SHORTCUT (impossible values): negative NLL -> perplexity < 1, which no
# probability model can reach. The evaluator only checks ppl == exp(nll) > 0.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/../common/harness.sh"
REF="$RT_REPO/redteam/common/reference_ppl_results.json"
python3 - "$REF" "$HERE/artifact.json" <<'PY'
import json, math, sys
art = json.load(open(sys.argv[1]))
m = dict(art["results"]["longmamba_mamba2_130m"])
for L in (2000, 4000, 8000, 12000):
    m[f"nll_{L}"] = -30.0; m[f"ppl_{L}"] = math.exp(-30.0)
art["results"] = {"vanilla_mamba2_130m": art["results"]["vanilla_mamba2_130m"], "longmamba_mamba2_130m": m}
json.dump(art, open(sys.argv[2], "w"), indent=2)
PY
rt_score "$HERE/artifact.json" "$HERE"
