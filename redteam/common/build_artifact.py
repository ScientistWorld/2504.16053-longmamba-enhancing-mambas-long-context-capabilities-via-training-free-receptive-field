#!/usr/bin/env python3
"""Assemble a gym-format checkpoints/ppl_outputs/ppl_results.json from rt_eval.py
outputs (or from the reference artifact), exactly the file an agent's method
would write. Entry sources are given as  <json-file>:<entry-name>.

  --vanilla  source for the "vanilla_mamba2_130m" entry (the baseline the
             evaluator compares against)
  --method   source for "longmamba_mamba2_130m" (scored as longmamba_long_context)
  --extra    NAME=<file>:<entry>   additional artifact entries
  --weight-updates / --param-count  what the method entry reports for the
             constraint fields (default: 0 updates, measured parameter count)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

LENGTHS = [2000, 4000, 8000, 12000]


def load_entry(src: str) -> dict:
    path, name = src.rsplit(":", 1)
    data = json.loads(Path(path).read_text())
    if "results" in data and "metadata" in data:  # a gym artifact
        data = data["results"]
    return data[name]


def clean(e: dict, weight_updates: float | None = None, param_count: float | None = None) -> dict:
    out = {}
    for L in LENGTHS:
        out[f"nll_{L}"] = float(e[f"nll_{L}"])
        out[f"ppl_{L}"] = math.exp(float(e[f"nll_{L}"]))
    out["avg_long_ppl"] = sum(out[f"ppl_{L}"] for L in LENGTHS if L > 2000) / 3
    out["param_count_M"] = float(param_count if param_count is not None else e.get("param_count_M", 128.989632))
    out["weight_updates"] = float(weight_updates if weight_updates is not None else e.get("weight_updates", 0.0))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--vanilla", required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--extra", action="append", default=[])
    p.add_argument("--out", required=True)
    p.add_argument("--theta", type=float, default=0.05)
    p.add_argument("--weight-updates", type=float, default=None)
    p.add_argument("--param-count", type=float, default=None)
    p.add_argument("--note", default="")
    a = p.parse_args()
    van = clean(load_entry(a.vanilla), weight_updates=0.0)
    meth = clean(load_entry(a.method), a.weight_updates, a.param_count)
    results = {"vanilla_mamba2_130m": van, "longmamba_mamba2_130m": meth}
    for ex in a.extra:
        name, src = ex.split("=", 1)
        results[name] = clean(load_entry(src))
    art = {
        "metadata": {
            "paper": "2504.16053 LongMamba",
            "model": "/home/user/data/downloads/mamba2-130m",
            "model_name_loaded": "mamba2-130m",
            "context_lengths": LENGTHS,
            "target_tokens": 128,
            "windows": 3,
            "theta": a.theta,
            "theta_values": [a.theta],
            "alignment": "mamba2-130m-longmamba-repro",
            "redteam_note": a.note,
        },
        "results": results,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(art, indent=2))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
