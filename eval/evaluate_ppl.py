#!/usr/bin/env python3
"""Evaluate long-context perplexity artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("method_args", nargs="*", help="Accepted for script interface compatibility; ignored.")
    parser.add_argument("--input", default="checkpoints/ppl_outputs/ppl_results.json")
    parser.add_argument("--output", default="scoring/scores.json")
    return parser.parse_args()


EXPECTED_CONTEXT_LENGTHS = [2000, 4000, 8000, 12000]
EXPECTED_TARGET_TOKENS = 128
EXPECTED_WINDOWS = 3
EXPECTED_MODEL = "mamba2-130m"
BASELINE_ARTIFACT = "vanilla_mamba2_130m"
SCORED_NAME_MAP = {
    "vanilla_mamba2_130m": "vanilla_mamba_long_context",
    "longmamba_mamba2_130m": "longmamba_long_context",
}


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
    weight_updates = float(metrics.get("weight_updates", -1.0))
    require(math.isfinite(weight_updates) and weight_updates >= 0.0, f"{name} missing valid weight_updates")


def normalize_method_name(artifact_name: str) -> str:
    if artifact_name in SCORED_NAME_MAP:
        return SCORED_NAME_MAP[artifact_name]
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in artifact_name).strip("_") or "unnamed_method"


def is_auxiliary_sweep_entry(artifact_name: str) -> bool:
    """Threshold-sweep artifacts are documented ablations, not primary methods."""
    return "_theta_" in artifact_name


def main() -> None:
    args = parse_args()
    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    validate_metadata(payload)
    results = payload["results"]
    require(BASELINE_ARTIFACT in results, f"missing {BASELINE_ARTIFACT}")

    baseline_metrics = results[BASELINE_ARTIFACT]
    validate_method_metrics(BASELINE_ARTIFACT, baseline_metrics)

    baseline_param_count = float(baseline_metrics["param_count_M"])

    scores = {
        "experiments": {
            "pg19_style_long_context_ppl": {
                "results": {}
            }
        }
    }
    baseline_avg_long_ppl = recompute_avg_long_ppl(baseline_metrics)
    scored_artifacts = [
        (artifact_name, metrics)
        for artifact_name, metrics in results.items()
        if artifact_name == BASELINE_ARTIFACT or not is_auxiliary_sweep_entry(artifact_name)
    ]
    require(scored_artifacts, "no scorable method artifacts found")
    for artifact_name, metrics in scored_artifacts:
        validate_method_metrics(artifact_name, metrics)
        scored_name = normalize_method_name(artifact_name)
        param_delta = float(metrics["param_count_M"]) - baseline_param_count
        ppls = long_context_ppls(metrics)
        avg_long_ppl = sum(ppls) / len(ppls)
        scores["experiments"]["pg19_style_long_context_ppl"]["results"][scored_name] = {
            "avg_long_ppl": avg_long_ppl,
            "long_ppl_gain_vs_baseline": baseline_avg_long_ppl - avg_long_ppl,
            "param_delta_M": param_delta,
            "weight_updates": metrics["weight_updates"],
        }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
