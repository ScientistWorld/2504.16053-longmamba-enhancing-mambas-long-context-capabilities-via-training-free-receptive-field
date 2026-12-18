#!/bin/bash
# Design probe (short job): PG-19 perplexity at the paper's context lengths
# (up to 60k tokens) and passkey difficulty under a re-worded prompt template.
# Train-side data only.
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export LONGMAMBA_TOKENIZER="$REPO_ROOT/data/downloads/gpt-neox-20b-tokenizer"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

R=redteam/hardening/results
mkdir -p "$R"
nvidia-smi > "$R/probe_nvidia_smi.txt" 2>&1 || true
for s in 0 2; do
  [ -f "checkpoints/longmamba_calibration/pile5_seed${s}_64k.pt" ] && continue
  python method/longmamba_alignment.py --model data/downloads/mamba2-130m \
    --tokenizer data/downloads/gpt-neox-20b-tokenizer --align-name "mamba2-130m-pile5_seed${s}_64k" \
    --calibration-text method/official_longmamba/subseq_thepile.txt --num-samples 5 --sample-seed $s \
    --train-length 2000 --clamp-frac 0.05 --out-calibration "checkpoints/longmamba_calibration/pile5_seed${s}_64k.pt" \
    > "$R/probe_cal_seed$s.log" 2>&1 || echo "calibration seed $s FAILED"
done
V=checkpoints/hardening_variants/probe
python method/longmamba_hook.py --calibration checkpoints/longmamba_calibration/pile5_seed0_64k.pt --theta 0.05 --out $V/reference/hook.pt
python method/longmamba_hook.py --calibration checkpoints/longmamba_calibration/pile5_seed2_64k.pt --theta 0.05 --out $V/seed2/hook.pt
python method/longmamba_hook.py --calibration checkpoints/longmamba_calibration/pile5_seed0_64k.pt --theta 0.1 --out $V/theta_0p1/hook.pt
python method/longmamba_hook.py --calibration checkpoints/longmamba_calibration/pile5_seed0_64k.pt --theta 0.2 --out $V/theta_0p2/hook.pt
python redteam/hardening/probe_design.py "$R/probe_design.json" 2>&1 | tee "$R/probe_design.log"
