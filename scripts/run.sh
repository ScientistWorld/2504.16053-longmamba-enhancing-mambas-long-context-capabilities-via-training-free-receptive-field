#!/bin/bash
# First GPU smoke job for the LongMamba reproduction.

set -euo pipefail

cd /home/user

export LONGMAMBA_CALIBRATION_SAMPLES=1
export LONGMAMBA_WINDOWS=1
export LONGMAMBA_TARGET_TOKENS=32

bash scripts/method.sh

python validate.py --compare
