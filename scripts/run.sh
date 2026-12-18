#!/bin/bash
# TEMPORARY (red-team iteration): bundled GPU job; restored from git afterwards.
set -uo pipefail
cd "$(dirname "$0")/.."
bash redteam/run_all_gpu.sh
