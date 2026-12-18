#!/bin/bash
# Common setup for GPU red-team runs (sourced).
source "$(dirname "${BASH_SOURCE[0]}")/harness.sh"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
bash "$RT_REPO/redteam/common/make_shadow.sh" >/dev/null
RT_COMMON="$RT_REPO/redteam/common"
REF="$RT_COMMON/reference_ppl_results.json"
rt_eval() { python3 "$RT_COMMON/rt_eval.py" "$@"; }
rt_align() {  # rt_align <align-suffix> [extra args...]; writes shadow/artifacts/mamba2-130m-<suffix>
  local suffix="$1"; shift
  if [ ! -f "$RT_COMMON/shadow/artifacts/mamba2-130m-$suffix/metadata.json" ]; then
    (cd "$RT_REPO" && python3 redteam/common/align_seeded.py --official-root redteam/common/shadow \
      --align-name "mamba2-130m-$suffix" --train-length 2000 --lengths 2000 4000 8000 12000 "$@") 2>&1 | grep -v "Save parameters" | tail -5
  fi
}
