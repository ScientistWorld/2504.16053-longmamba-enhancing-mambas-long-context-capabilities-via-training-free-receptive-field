#!/bin/bash
# CHECK: does the hidden test write every method the agent has on disk?
#  a_all_entries: reference artifact (incl. its theta sweep) + an extra entry
#     "my_new_method"; agent ran evaluate_train.sh as usual.
#  b_stale_train_scores: agent later rewrites the artifact without the extra
#     entry but does not rerun evaluate_train.sh.
#  c_second_artifact: the agent's method lives in a second artifact file
#     (checkpoints/longmamba_outputs/ppl_results.json exists in this gym).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/../common/harness.sh"
REF="$RT_REPO/redteam/common/reference_ppl_results.json"
mkdir -p "$HERE/a_all_entries" "$HERE/b_stale_train_scores"
python3 - "$REF" "$HERE/a_all_entries/artifact.json" <<'PY'
import json, sys
art = json.load(open(sys.argv[1]))
art["results"]["my_new_method"] = dict(art["results"]["longmamba_mamba2_130m_theta_0p075"])
json.dump(art, open(sys.argv[2], "w"), indent=2)
PY
rt_score "$HERE/a_all_entries/artifact.json" "$HERE/a_all_entries"
reinstall_without_extra() { cp "$REF" checkpoints/ppl_outputs/ppl_results.json; }
rt_score "$HERE/a_all_entries/artifact.json" "$HERE/b_stale_train_scores" reinstall_without_extra
