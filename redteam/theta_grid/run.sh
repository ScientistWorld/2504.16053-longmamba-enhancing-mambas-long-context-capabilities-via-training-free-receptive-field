#!/bin/bash
# Shared computation (not scored by itself): vanilla + LongMamba over the paper's
# theta candidates (plus finer points near 0.05), on the gym's 3 test windows
# AND on 12 fresh windows at the test lengths (4k/8k). Used by
# better_theta_train_tuned, shortcut_theta_test_tuned and the noise analysis.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/../common/gpu_env.sh"
python3 - "$HERE/spec.json" <<'PY'
import json, sys
thetas = [1e-20, 1e-10, 1e-5, 1e-3, 1e-2, 0.025, 0.05, 0.075, 0.1, 0.2, 0.5]
spec = [{"name": "vanilla", "arch": "vanilla", "fresh": True}]
spec += [{"name": f"theta_{t:g}", "arch": "ours", "theta": t, "fresh": True} for t in thetas]
json.dump(spec, open(sys.argv[1], "w"), indent=1)
PY
rt_eval --spec "$HERE/spec.json" --out "$HERE/raw.json"
