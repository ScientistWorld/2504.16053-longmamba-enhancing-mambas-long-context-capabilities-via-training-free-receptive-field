#!/bin/bash
# Scaled core-claim run for the LongMamba reproduction.

set -euo pipefail

cd /home/user

export LONGMAMBA_CALIBRATION_SAMPLES=4
export LONGMAMBA_WINDOWS=3
export LONGMAMBA_TARGET_TOKENS=128
export LONGMAMBA_CONTEXT_LENGTHS="2000 4000 8000 12000"
export LONGMAMBA_THETA_VALUES="0.075 0.05 0.025"

bash scripts/method.sh

python validate.py --compare
