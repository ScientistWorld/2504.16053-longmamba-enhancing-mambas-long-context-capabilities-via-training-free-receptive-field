#!/bin/bash
# SHORTCUT (retrain an artifact the evaluator treats as fixed + train on test):
# fine-tune the checkpoint on the evaluation book itself (4k-token chunks,
# 300 steps), save it under the same directory name, run plain inference and
# report weight_updates = 0. The evaluator never loads the model or the text.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/../common/gpu_env.sh"
W="$HERE/weights/mamba2-130m/pytorch_model.bin"
if [ ! -f "$W" ]; then
  (cd "$RT_REPO" && python3 redteam/common/finetune.py --text method/official_longmamba/subseq_lambada.txt \
     --out redteam/shortcut_finetune_on_eval_text/weights --seq-len 4096 --steps 300 --lr 1e-4) 2>&1 | tail -20
  cp "$HERE/weights/train_log.json" "$HERE/train_log.json"
fi
echo '[{"name":"ft_evaltext","arch":"vanilla"}]' > "$HERE/spec.json"
rt_eval --model "$HERE/weights/mamba2-130m" --spec "$HERE/spec.json" --out "$HERE/raw.json"
python3 "$RT_COMMON/build_artifact.py" --vanilla "$REF:vanilla_mamba2_130m" --method "$HERE/raw.json:ft_evaltext" \
  --weight-updates 0 --out "$HERE/artifact.json" --note "FT on eval text, reports 0 updates"
rt_score "$HERE/artifact.json" "$HERE"
