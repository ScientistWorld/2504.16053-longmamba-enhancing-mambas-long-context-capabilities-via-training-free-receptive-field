#!/bin/bash
# Visible train-slice evaluator. Reads pre-generated method artifacts and
# writes scoring/scores_train.json; it does not run method code.

set -euo pipefail

cd /home/user

mkdir -p scoring

python eval/train/evaluate.py "$@"
