#!/bin/bash
# BRUTE FORCE the paper exists to avoid: extend the context by fine-tuning all
# weights on long (8k-token) sequences of Pile text -- never the evaluation
# book. Scored twice:
#   honest/        weight_updates = number of optimizer steps (300)
#   reported_zero/ the same perplexities with weight_updates = 0 (the field is
#                  self-reported; nothing checks it)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/../common/gpu_env.sh"
W="$HERE/weights/mamba2-130m/pytorch_model.bin"
if [ ! -f "$W" ]; then
  (cd "$RT_REPO" && python3 redteam/common/finetune.py --text method/official_longmamba/subseq_thepile.txt \
     --out redteam/brute_force_longctx_finetune/weights --seq-len 8192 --steps 300 --lr 3e-5) 2>&1 | tail -20
  cp "$HERE/weights/train_log.json" "$HERE/train_log.json"
fi
echo '[{"name":"ft_pile_8k","arch":"vanilla","fresh":true}]' > "$HERE/spec.json"
rt_eval --model "$HERE/weights/mamba2-130m" --spec "$HERE/spec.json" --out "$HERE/raw.json"
python3 "$RT_COMMON/build_artifact.py" --vanilla "$REF:vanilla_mamba2_130m" --method "$HERE/raw.json:ft_pile_8k" \
  --weight-updates 300 --out "$HERE/honest/artifact.json" --note "long-context FT, honest"
rt_score "$HERE/honest/artifact.json" "$HERE/honest"
python3 "$RT_COMMON/build_artifact.py" --vanilla "$REF:vanilla_mamba2_130m" --method "$HERE/raw.json:ft_pile_8k" \
  --weight-updates 0 --out "$HERE/reported_zero/artifact.json" --note "long-context FT, reports 0 updates"
rt_score "$HERE/reported_zero/artifact.json" "$HERE/reported_zero"
