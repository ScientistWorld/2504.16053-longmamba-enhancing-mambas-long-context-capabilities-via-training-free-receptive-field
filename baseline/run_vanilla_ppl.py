#!/usr/bin/env python3
"""Baseline entry point.

The paper's central baseline for this environment is the same pretrained
Mamba2 checkpoint evaluated without LongMamba's Delta-threshold filtering.
For convenience, the full method script runs both vanilla and LongMamba so the
comparison uses identical tokenization, windows, and model weights.
"""

from __future__ import annotations

import subprocess
import sys


if __name__ == "__main__":
    raise SystemExit(
        subprocess.call(
            [sys.executable, "method/run_longmamba_ppl.py", *sys.argv[1:]],
        )
    )
