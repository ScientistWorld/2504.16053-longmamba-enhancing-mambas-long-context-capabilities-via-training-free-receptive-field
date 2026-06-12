#!/usr/bin/env python3
"""Run scaled perplexity comparisons for vanilla Mamba2 and LongMamba."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-root", default="method/official_longmamba")
    parser.add_argument("--model", default="data/downloads/mamba2-130m")
    parser.add_argument("--tokenizer", default="data/downloads/gpt-neox-20b-tokenizer")
    parser.add_argument("--align-suffix", default="longmamba-repro")
    parser.add_argument("--text", default="method/official_longmamba/subseq_lambada.txt")
    parser.add_argument("--output", default="checkpoints/longmamba_outputs/ppl_results.json")
    parser.add_argument("--context-lengths", type=int, nargs="+", default=[2000, 4000, 8000, 12000])
    parser.add_argument("--target-tokens", type=int, default=128)
    parser.add_argument("--windows", type=int, default=3)
    parser.add_argument("--theta", type=float, default=5e-2)
    parser.add_argument(
        "--theta-values",
        type=float,
        nargs="+",
        default=None,
        help="Optional LongMamba threshold values for the robustness ablation.",
    )
    parser.add_argument("--device", default="0")
    return parser.parse_args()


def make_args(args: argparse.Namespace, arch: str) -> argparse.Namespace:
    return argparse.Namespace(
        device=args.device,
        model=args.model,
        model_arch=arch,
        align_path=args.align_suffix,
        our_method="dt_thre",
        b=1.0,
        c=args.theta,
        beta=1,
        save_para4debug=False,
    )


def evaluate_arch(args: argparse.Namespace, arch: str, input_ids: torch.Tensor, tokenizer, model, config, inference_cls) -> dict:
    results: dict[str, float | int] = {}
    merge_config = dict(config)
    merge_config["model_arch"] = arch
    merge_config["save_para4debug"] = False
    merge_config["our_method"] = "dt_thre"
    merge_config["b"] = 1.0
    merge_config["c"] = args.theta
    merge_config["align_path"] = Path(args.model).name + "-" + args.align_suffix

    for context_len in args.context_lengths:
        if input_ids.shape[1] < context_len + 1:
            raise ValueError(f"Text has {input_ids.shape[1]} tokens, too short for {context_len}")
        max_start = input_ids.shape[1] - context_len - 1
        starts = torch.linspace(0, max_start, args.windows).long().tolist()
        losses = []
        for start in tqdm(starts, desc=f"{arch} {context_len}"):
            window = input_ids[:, start : start + context_len + 1].to(model.device)
            model_input = window[:, :-1]
            labels = window[:, 1:]
            inference_params = inference_cls(
                max_seqlen=model_input.shape[1],
                max_batch_size=1,
                merge_config=merge_config,
            )
            with torch.no_grad():
                output, _ = model(model_input, num_last_tokens=args.target_tokens, inference_params=inference_params)
            logits = output.logits[:, -args.target_tokens :, :].float()
            target = labels[:, -args.target_tokens :]
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1), reduction="mean")
            losses.append(float(loss.detach().cpu()))
        mean_loss = sum(losses) / len(losses)
        results[f"nll_{context_len}"] = mean_loss
        results[f"ppl_{context_len}"] = math.exp(mean_loss)
    long_keys = [f"ppl_{length}" for length in args.context_lengths if length > 2000]
    results["avg_long_ppl"] = sum(float(results[key]) for key in long_keys) / len(long_keys)
    return results


def main() -> None:
    args = parse_args()
    root = Path.cwd()
    args.model = str((root / args.model).resolve())
    official_root = (root / args.official_root).resolve()
    sys.path.insert(0, str(official_root))
    os.environ["LONGMAMBA_TOKENIZER"] = str((root / args.tokenizer).resolve())

    from load_model_from_config import load_model, validate_config  # noqa: WPS433
    from mamba_ssm.utils.generation import InferenceParams  # noqa: WPS433
    from utils import load_config, set_seed  # noqa: WPS433

    os.chdir(official_root)
    official_args = make_args(args, "vanilla")
    config = validate_config(load_config(official_args), official_args)
    set_seed(config["seed"])
    tokenizer, model, model_name = load_model(config, official_args)
    model.eval()

    text = (root / args.text).read_text(encoding="utf-8")
    input_ids = tokenizer(text, return_tensors="pt").input_ids
    param_count_m = sum(p.numel() for p in model.parameters()) / 1_000_000
    theta_values = args.theta_values or [args.theta]
    if args.theta not in theta_values:
        theta_values = [args.theta, *theta_values]

    output = {
        "metadata": {
            "paper": "2504.16053 LongMamba",
            "model": args.model,
            "model_name_loaded": model_name,
            "token_count": int(input_ids.shape[1]),
            "context_lengths": args.context_lengths,
            "target_tokens": args.target_tokens,
            "windows": args.windows,
            "theta": args.theta,
            "theta_values": theta_values,
            "alignment": Path(args.model).name + "-" + args.align_suffix,
        },
        "results": {},
    }

    metrics = evaluate_arch(args, "vanilla", input_ids, tokenizer, model, config, InferenceParams)
    metrics["param_count_M"] = param_count_m
    metrics["weight_updates"] = 0.0
    output["results"]["vanilla_mamba2_130m"] = metrics

    for theta in theta_values:
        args.theta = theta
        metrics = evaluate_arch(args, "ours", input_ids, tokenizer, model, config, InferenceParams)
        metrics["param_count_M"] = param_count_m
        metrics["weight_updates"] = 0.0
        if abs(theta - 5e-2) < 1e-12:
            output["results"]["longmamba_mamba2_130m"] = metrics
        method_name = f"longmamba_mamba2_130m_theta_{theta:.4g}".replace(".", "p")
        output["results"][method_name] = metrics

    out_path = root / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
