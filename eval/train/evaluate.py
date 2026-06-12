#!/usr/bin/env python3
"""Visible train-slice evaluator for LongMamba perplexity artifacts.

This code intentionally does not import from method/. It scores whatever
method entries are present in the pre-generated artifact.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any


EXPERIMENT_NAME = "pg19_style_long_context_ppl"
SLICE_CONTEXT_LENGTHS = (2000, 12000)
EXPECTED_TARGET_TOKENS = 128
EXPECTED_WINDOWS = 3
EXPECTED_MODEL = "mamba2-130m"
BASELINE_ARTIFACT_NAMES = ("vanilla_mamba2_130m", "vanilla_mamba_long_context")
SCORED_NAME_MAP = {
    "vanilla_mamba2_130m": "vanilla_mamba_long_context",
    "longmamba_mamba2_130m": "longmamba_long_context",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("method_args", nargs="*", help="Accepted for parity with scripts/evaluate.sh; ignored.")
    parser.add_argument("--input", default="checkpoints/longmamba_outputs/ppl_results.json")
    parser.add_argument("--output", default="scoring/scores_train.json")
    parser.add_argument("--declared-methods", default="scoring/scores.json")
    parser.add_argument("--reference", default="scoring/reference.json")
    return parser.parse_args()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def normalize_method_name(artifact_name: str) -> str:
    if artifact_name in SCORED_NAME_MAP:
        return SCORED_NAME_MAP[artifact_name]
    normalized = re.sub(r"[^A-Za-z0-9_]+", "_", artifact_name).strip("_")
    return normalized or "unnamed_method"


def experiment_results(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    experiments = payload.get("experiments", {})
    exp = experiments.get(EXPERIMENT_NAME)
    if not isinstance(exp, dict):
        return None
    results = exp.get("results")
    return results if isinstance(results, dict) and results else None


def declared_method_order(scores_path: Path, reference_path: Path) -> list[str] | None:
    """Return benchmark-declared method ids, excluding auxiliary artifact sweeps."""
    for path in (scores_path, reference_path):
        results = experiment_results(path)
        if results:
            return list(results)
    return None


def validate_metadata(payload: dict[str, Any]) -> None:
    metadata = payload.get("metadata", {})
    require(metadata.get("model_name_loaded") == EXPECTED_MODEL, "unexpected or missing model_name_loaded")
    require(int(metadata.get("target_tokens", -1)) == EXPECTED_TARGET_TOKENS, "unexpected target_tokens")
    require(int(metadata.get("windows", -1)) == EXPECTED_WINDOWS, "unexpected windows")
    context_lengths = metadata.get("context_lengths", [])
    for length in SLICE_CONTEXT_LENGTHS:
        require(length in context_lengths, f"metadata missing context length {length}")


def validate_method_metrics(name: str, metrics: dict[str, Any]) -> None:
    require(float(metrics.get("param_count_M", -1.0)) > 0, f"{name} missing positive param_count_M")
    weight_updates = float(metrics.get("weight_updates", -1.0))
    require(math.isfinite(weight_updates) and weight_updates >= 0.0, f"{name} missing valid weight_updates")
    for length in SLICE_CONTEXT_LENGTHS:
        nll_key = f"nll_{length}"
        ppl_key = f"ppl_{length}"
        require(nll_key in metrics, f"{name} missing {nll_key}")
        require(ppl_key in metrics, f"{name} missing {ppl_key}")
        expected_ppl = math.exp(float(metrics[nll_key]))
        require(
            math.isclose(expected_ppl, float(metrics[ppl_key]), rel_tol=1e-5, abs_tol=1e-5),
            f"{name} {ppl_key} is inconsistent with {nll_key}",
        )
        require(math.isfinite(float(metrics[ppl_key])), f"{name} {ppl_key} is not finite")
        require(float(metrics[ppl_key]) > 0.0, f"{name} {ppl_key} must be positive")


def baseline_param_count(results: dict[str, dict[str, Any]]) -> float:
    for name in BASELINE_ARTIFACT_NAMES:
        if name in results:
            return float(results[name]["param_count_M"])
    return min(float(metrics["param_count_M"]) for metrics in results.values())


def slice_avg_ppl(metrics: dict[str, Any]) -> float:
    values = [float(metrics[f"ppl_{length}"]) for length in SLICE_CONTEXT_LENGTHS]
    return sum(values) / len(values)


def slice_worst_ppl(metrics: dict[str, Any]) -> float:
    return max(float(metrics[f"ppl_{length}"]) for length in SLICE_CONTEXT_LENGTHS)


def slice_degradation_ratio(metrics: dict[str, Any]) -> float:
    values = [float(metrics[f"ppl_{length}"]) for length in SLICE_CONTEXT_LENGTHS]
    return max(values) / min(values)


def build_scores(payload: dict[str, Any], method_order: list[str] | None) -> dict[str, Any]:
    validate_metadata(payload)
    raw_results = payload.get("results", {})
    require(isinstance(raw_results, dict) and raw_results, "missing results map")

    normalized_results: dict[str, dict[str, Any]] = {}
    for artifact_name, metrics in raw_results.items():
        require(isinstance(metrics, dict), f"{artifact_name} metrics must be a dict")
        validate_method_metrics(artifact_name, metrics)
        scored_name = normalize_method_name(artifact_name)
        normalized_results.setdefault(scored_name, metrics)

    if method_order is None:
        method_order = list(normalized_results)
    else:
        missing = [name for name in method_order if name not in normalized_results]
        require(not missing, f"artifact is missing declared methods: {missing}")

    baseline_params = baseline_param_count(raw_results)
    baseline_avg = None
    for name in BASELINE_ARTIFACT_NAMES:
        if name in raw_results:
            baseline_avg = slice_avg_ppl(raw_results[name])
            break
    if baseline_avg is None:
        baseline_avg = max(slice_avg_ppl(metrics) for metrics in raw_results.values())

    scored_results: dict[str, dict[str, float]] = {}
    for scored_name in method_order:
        metrics = normalized_results[scored_name]
        param_delta = float(metrics["param_count_M"]) - baseline_params
        scored_results[scored_name] = {
            "avg_long_ppl": slice_avg_ppl(metrics),
            "worst_long_ppl": slice_worst_ppl(metrics),
            "long_ppl_gain_vs_baseline": baseline_avg - slice_avg_ppl(metrics),
            "ppl_degradation_ratio": slice_degradation_ratio(metrics),
            "param_delta_M": param_delta,
            "weight_updates": float(metrics["weight_updates"]),
        }

    return {"experiments": {EXPERIMENT_NAME: {"_slice": "train", "results": scored_results}}}


def main() -> None:
    args = parse_args()
    method_order = declared_method_order(Path(args.declared_methods), Path(args.reference))
    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    scores = build_scores(payload, method_order)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
