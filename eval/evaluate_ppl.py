#!/usr/bin/env python3
"""Evaluate LongMamba reproduction artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="checkpoints/longmamba_outputs/ppl_results.json")
    parser.add_argument("--output", default="scoring/scores.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    results = payload["results"]

    scores = {
        "experiments": {
            "pg19_style_long_context_ppl": {
                "results": {
                    "vanilla_mamba_long_context": {},
                    "longmamba_long_context": {},
                }
            }
        }
    }
    method_map = {
        "vanilla_mamba_long_context": "vanilla_mamba2_130m",
        "longmamba_long_context": "longmamba_mamba2_130m",
    }
    for scored_name, artifact_name in method_map.items():
        metrics = results[artifact_name]
        scores["experiments"]["pg19_style_long_context_ppl"]["results"][scored_name] = {
            "avg_long_ppl": metrics["avg_long_ppl"],
            "param_delta_M": 0.0,
            "weight_updates": metrics["weight_updates"],
        }

    theta_results = {
        name: metrics
        for name, metrics in results.items()
        if name.startswith("longmamba_mamba2_130m_theta_")
    }
    if len(theta_results) >= 2:
        values = [float(metrics["avg_long_ppl"]) for metrics in theta_results.values()]
        best = min(values)
        worst = max(values)
        scores["experiments"]["threshold_robustness"] = {
            "results": {
                "longmamba_threshold_sweep": {
                    "relative_metric_spread_pct": 100.0 * (worst - best) / best,
                    "param_delta_M": 0.0,
                    "weight_updates": 0.0,
                }
            }
        }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
