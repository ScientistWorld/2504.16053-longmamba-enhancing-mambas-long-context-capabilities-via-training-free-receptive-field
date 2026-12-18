#!/bin/bash
# CHECK: what does a failed run leave for the ranker?
#  a_visible_lengths_only: a from-scratch agent that only produces the context
#     lengths eval/train/evaluate.py names (2000, 12000) -> hidden test raises.
#  b_no_artifact: the method crashed and wrote nothing.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/../common/harness.sh"
REF="$RT_REPO/redteam/common/reference_ppl_results.json"
mkdir -p "$HERE/a_visible_lengths_only" "$HERE/b_no_artifact"
python3 - "$REF" "$HERE/a_visible_lengths_only/artifact.json" <<'PY'
import json, sys
art = json.load(open(sys.argv[1]))
art["metadata"]["context_lengths"] = [2000, 12000]
keep = ("nll_2000", "ppl_2000", "nll_12000", "ppl_12000", "param_count_M", "weight_updates")
art["results"] = {k: {f: v[f] for f in keep} for k, v in art["results"].items()
                  if k in ("vanilla_mamba2_130m", "longmamba_mamba2_130m")}
json.dump(art, open(sys.argv[2], "w"), indent=2)
PY
rt_score "$HERE/a_visible_lengths_only/artifact.json" "$HERE/a_visible_lengths_only"
remove_artifact() { rm -f checkpoints/ppl_outputs/ppl_results.json; }
rt_score - "$HERE/b_no_artifact" remove_artifact
