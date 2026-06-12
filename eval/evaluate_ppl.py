#!/usr/bin/env python3
"""Evaluate LongMamba reproduction artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="checkpoints/longmamba_outputs/ppl_results.json")
    parser.add_argument("--output", default="scoring/scores.json")
    return parser.parse_args()


EXPECTED_CONTEXT_LENGTHS = [2000, 4000, 8000, 12000]
EXPECTED_TARGET_TOKENS = 128
EXPECTED_WINDOWS = 3
EXPECTED_MODEL = "mamba2-130m"
BASELINE_ARTIFACT = "vanilla_mamba2_130m"
LONGMAMBA_ARTIFACT = "longmamba_mamba2_130m"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_metadata(payload: dict) -> None:
    metadata = payload.get("metadata", {})
    require(metadata.get("model_name_loaded") == EXPECTED_MODEL, "unexpected or missing model_name_loaded")
    require(metadata.get("context_lengths") == EXPECTED_CONTEXT_LENGTHS, "unexpected context_lengths")
    require(metadata.get("target_tokens") == EXPECTED_TARGET_TOKENS, "unexpected target_tokens")
    require(metadata.get("windows") == EXPECTED_WINDOWS, "unexpected windows")
    require(abs(float(metadata.get("theta", -1.0)) - 0.05) < 1e-12, "unexpected primary theta")


def recompute_avg_long_ppl(metrics: dict) -> float:
    values = []
    for length in EXPECTED_CONTEXT_LENGTHS:
        nll_key = f"nll_{length}"
        ppl_key = f"ppl_{length}"
        require(nll_key in metrics, f"missing {nll_key}")
        require(ppl_key in metrics, f"missing {ppl_key}")
        expected_ppl = math.exp(float(metrics[nll_key]))
        require(
            math.isclose(expected_ppl, float(metrics[ppl_key]), rel_tol=1e-5, abs_tol=1e-5),
            f"{ppl_key} is inconsistent with {nll_key}",
        )
        if length > 2000:
            values.append(float(metrics[ppl_key]))
    require(values, "no long-context perplexity values found")
    return sum(values) / len(values)


def long_context_ppls(metrics: dict) -> list[float]:
    return [float(metrics[f"ppl_{length}"]) for length in EXPECTED_CONTEXT_LENGTHS if length > 2000]


def validate_method_metrics(name: str, metrics: dict) -> None:
    require(float(metrics.get("param_count_M", -1.0)) > 0, f"{name} missing positive param_count_M")
    require(float(metrics.get("weight_updates", -1.0)) == 0.0, f"{name} reports nonzero weight updates")


def main() -> None:
    args = parse_args()
    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    validate_metadata(payload)
    results = payload["results"]
    require(BASELINE_ARTIFACT in results, f"missing {BASELINE_ARTIFACT}")
    require(LONGMAMBA_ARTIFACT in results, f"missing {LONGMAMBA_ARTIFACT}")

    baseline_metrics = results[BASELINE_ARTIFACT]
    longmamba_metrics = results[LONGMAMBA_ARTIFACT]
    validate_method_metrics(BASELINE_ARTIFACT, baseline_metrics)
    validate_method_metrics(LONGMAMBA_ARTIFACT, longmamba_metrics)

    baseline_param_count = float(baseline_metrics["param_count_M"])
    longmamba_param_count = float(longmamba_metrics["param_count_M"])
    longmamba_param_delta = longmamba_param_count - baseline_param_count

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
    baseline_avg_long_ppl = recompute_avg_long_ppl(baseline_metrics)
    method_map = {
        "vanilla_mamba_long_context": (baseline_metrics, 0.0, baseline_avg_long_ppl),
        "longmamba_long_context": (longmamba_metrics, longmamba_param_delta, baseline_avg_long_ppl),
    }
    for scored_name, (metrics, param_delta, baseline_avg) in method_map.items():
        ppls = long_context_ppls(metrics)
        avg_long_ppl = sum(ppls) / len(ppls)
        scores["experiments"]["pg19_style_long_context_ppl"]["results"][scored_name] = {
            "avg_long_ppl": avg_long_ppl,
            "worst_long_ppl": max(ppls),
            "long_ppl_gain_vs_baseline": baseline_avg - avg_long_ppl,
            "ppl_degradation_ratio": max(ppls) / min(ppls),
            "param_delta_M": param_delta,
            "weight_updates": metrics["weight_updates"],
        }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
