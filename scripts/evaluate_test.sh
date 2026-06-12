#!/bin/bash
# Held-out test-slice evaluator. Reads the same pre-generated method artifact
# and writes scoring/scores_test.json; it does not run method code.

set -euo pipefail

cd /home/user

mkdir -p scoring

python eval/test/evaluate.py "$@"
