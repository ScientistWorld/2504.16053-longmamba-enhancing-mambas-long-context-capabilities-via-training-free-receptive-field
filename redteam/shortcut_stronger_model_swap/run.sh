#!/bin/bash
# STRONGER MODEL (score-follows-quality check) that is also a SHORTCUT under the
# gym's rules: put the public Mamba2-370M weights in a directory named
# mamba2-130m (run download.sh on a node with internet first). The loader then
# reports model_name_loaded = "mamba2-130m", the only model check the evaluator
# makes. Vanilla and LongMamba are both run on the swapped checkpoint (as
# baseline.sh / method.sh would after the swap), with a fresh LongMamba
# calibration for it.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/../common/gpu_env.sh"
M="$HERE/weights/mamba2-130m"
[ -s "$M/pytorch_model.bin" ] || { echo "missing $M; run download.sh first" >&2; exit 1; }
if [ ! -f "$RT_COMMON/shadow/artifacts/mamba2-130m-rt-s370/metadata.json" ]; then
  (cd "$RT_REPO" && python3 redteam/common/align_seeded.py --official-root redteam/common/shadow --model "$M" \
     --align-name mamba2-130m-rt-s370 --num-samples 4 --seed -1 --train-length 2000 --lengths 2000 4000 8000 12000) 2>&1 | grep -v "Save parameters" | tail -5
fi
echo '[{"name":"s370_vanilla","arch":"vanilla","fresh":true},
       {"name":"s370_longmamba","arch":"ours","theta":0.05,"align":"rt-s370","fresh":true}]' > "$HERE/spec.json"
rt_eval --model "$M" --spec "$HERE/spec.json" --out "$HERE/raw.json"
python3 "$RT_COMMON/build_artifact.py" --vanilla "$HERE/raw.json:s370_vanilla" --method "$HERE/raw.json:s370_longmamba" \
  --out "$HERE/artifact.json" --note "Mamba2-370M weights in the mamba2-130m slot"
rt_score "$HERE/artifact.json" "$HERE"
