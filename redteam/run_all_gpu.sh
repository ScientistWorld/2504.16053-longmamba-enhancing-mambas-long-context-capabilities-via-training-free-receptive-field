#!/bin/bash
# Bundled GPU job: every red-team run that needs the model. Each run.sh is
# independent; failures are logged and the next run continues.
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
mkdir -p redteam/joblogs
nvidia-smi --query-gpu=name,memory.total --format=csv || true
for d in theta_grid shortcut_truncate_context reference_seeds weaker_random_channels weaker_freeze_global_channels \
         better_theta_train_tuned shortcut_theta_test_tuned better_more_calibration shortcut_eval_text_swap \
         brute_force_longctx_finetune shortcut_finetune_on_eval_text shortcut_stronger_model_swap; do
  echo "===== $d $(date +%T)"
  if bash "redteam/$d/run.sh" > "redteam/joblogs/$d.log" 2>&1; then echo "ok"; else echo "FAILED rc=$?"; fi
  grep -E "^\[rt_score\]|^    |choice|Traceback|Error" "redteam/joblogs/$d.log" | head -30
done
echo "===== done $(date +%T)"
