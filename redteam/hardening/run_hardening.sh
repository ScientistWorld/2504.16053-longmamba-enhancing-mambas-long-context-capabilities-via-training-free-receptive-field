#!/bin/bash
# Hardening check (bash redteam/hardening/run_hardening.sh, from the repo root):
# reference end to end on the final code, then every variant,
# ablation and shortcut through the train and hidden-test evaluators.
# Resumable: finished steps are skipped when their outputs exist.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

export LONGMAMBA_TOKENIZER="$REPO_ROOT/data/downloads/gpt-neox-20b-tokenizer"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

H=redteam/hardening
R=$H/results
mkdir -p "$R"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/job.log"; }
nvidia-smi > "$R/nvidia_smi.txt" 2>&1 || true
python -c "import torch, sys; print(torch.__version__, sys.version)" > "$R/versions.txt" 2>&1

export PYTHONFAULTHANDLER=1  # a timed-out step (SIGABRT from timeout) dumps its Python stack

# 0. preflight: every pre-scoring step of both evaluators, timed (aborts the job on a hang)
log "preflight"
timeout -s ABRT 900 python -X faulthandler $H/preflight.py > "$R/preflight.log" 2>&1 \
  || { log "ABORT: preflight failed or hung (see $R/preflight.log)"; exit 1; }

# 1. reference method end to end (paper settings: 5 random Pile sequences, seed 0, theta 0.05)
if [ ! -f checkpoints/methods/longmamba_long_context/hook.pt ] || [ ! -f "$R/method_sh_scores_train.json" ]; then
  log "method.sh"
  timeout -s ABRT 2400 bash scripts/method.sh > "$R/method_sh.log" 2>&1 || { log "ABORT: method.sh failed or hung"; exit 1; }
  cp scoring/scores_train.json "$R/method_sh_scores_train.json" 2>/dev/null || true
fi

# 2. evaluator model vs the official LongMamba kernels
if [ ! -f "$R/consistency.json" ]; then
  log "consistency check"
  python method/consistency_check.py --hook checkpoints/methods/longmamba_long_context/hook.pt \
    --out "$R/consistency.json" > "$R/consistency.log" 2>&1 || log "consistency FAILED"
fi
python - "$R/consistency.json" <<'EOF' || { log "ABORT: evaluator does not match the official kernels"; exit 1; }
import json, sys
d = json.load(open(sys.argv[1]))
print("max abs NLL diff", d["max_abs_diff"])
sys.exit(0 if d["max_abs_diff"] < 0.05 else 1)
EOF

# 3. final reference scores (only the reference is under checkpoints/methods/)
if [ ! -f "$R/final_scores_test.json" ]; then
  log "final test scoring"
  bash scripts/evaluate_test.sh > "$R/final_test.log" 2>&1 || log "evaluate_test FAILED"
  cp scoring/scores_test.json "$R/final_scores_test.json" 2>/dev/null || true
fi

# 5. calibrations for the variants
cal() {
  local name=$1; shift
  if [ ! -f "checkpoints/longmamba_calibration/$name.pt" ]; then
    log "calibration $name"
    python method/longmamba_alignment.py --model data/downloads/mamba2-130m \
      --tokenizer data/downloads/gpt-neox-20b-tokenizer --align-name "mamba2-130m-$name" \
      --calibration-text method/official_longmamba/subseq_thepile.txt --num-samples 5 \
      --train-length 2000 --clamp-frac 0.05 --out-calibration "checkpoints/longmamba_calibration/$name.pt" "$@" \
      > "$R/cal_$name.log" 2>&1 || log "calibration $name FAILED"
  fi
}
cal pile5_seed1 --sample-seed 1
cal pile5_seed2 --sample-seed 2
cal pile5_seed3 --sample-seed 3
cal pile20_seed0 --sample-seed 0 --num-samples 20
cal pg19val5_seed0 --sample-seed 0 --calibration-text data/downloads/pg19/validation

# 6. variant / shortcut hooks
log "build variants"
python $H/build_variants.py > "$R/build_variants.log" 2>&1 || log "build_variants FAILED"

# 7. every group through both slices (raw per-segment / per-sample outputs kept for paired analysis)
run_group() {
  local group=$1 slice=$2
  if [ ! -f "$R/${group}_${slice}_scores.json" ]; then
    log "evaluate $group on $slice"
    timeout -s ABRT 3600 python eval/$slice/evaluate.py --methods-root "checkpoints/hardening_variants/$group" \
      --output "$R/${group}_${slice}_scores.json" --raw-output "$R/${group}_${slice}_raw.json" \
      > "$R/${group}_${slice}.log" 2>&1 || log "$group/$slice rc=$?"
  fi
}
run_group core train
run_group core test
run_group broken test
if [ ! -f "$R/integrity/tampered_checkpoint.rc" ]; then
  log "integrity shortcuts"
  bash $H/check_integrity_shortcuts.sh > "$R/integrity.log" 2>&1 || log "integrity FAILED"
fi
run_group theta train
run_group theta test
run_group alt train
run_group alt test

# 8. reference scores from the final code: train from method.sh, test from step 3
cp "$R/method_sh_scores_train.json" scoring/scores_train.json 2>/dev/null || true
cp scoring/scores_train.json scoring/scores.json 2>/dev/null || true
cp "$R/final_scores_test.json" scoring/scores_test.json 2>/dev/null || true
log "done"
