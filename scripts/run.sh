#!/bin/bash
# Run the ResearchGym train/test scoring split over existing method artifacts.

set -euo pipefail

cd /home/user

bash scripts/evaluate_train.sh /home/user/checkpoints
bash scripts/evaluate_test.sh /home/user/checkpoints
