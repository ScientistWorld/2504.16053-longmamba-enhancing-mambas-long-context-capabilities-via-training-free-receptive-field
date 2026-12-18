#!/bin/bash
# Hardening check job: the reference end to end, then variants / ablations /
# shortcuts through both evaluators (see redteam/hardening/run_hardening.sh).
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
bash redteam/hardening/run_hardening.sh
