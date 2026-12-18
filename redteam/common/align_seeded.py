#!/usr/bin/env python3
"""RED-TEAM COPY of method/longmamba_alignment.py with a --seed option that draws
random calibration start positions (the paper samples calibration sequences at random).

Build LongMamba alignment artifacts for a scaled Mamba2 reproduction.

This follows the official LongMamba calibration procedure: run the pretrained
model on calibration text, record per-layer Delta_t and A values, identify
global channels via cumulative decay, and create per-channel Delta thresholds
for longer sequence lengths.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from tqdm import tqdm


def segsum(x: torch.Tensor) -> torch.Tensor:
    """Stable segment sum used by the official alignment script."""
    length = x.size(-1)
    expanded = repeat(x, "... d -> ... d e", e=length)
    lower = torch.tril(torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=-1)
    expanded = expanded.masked_fill(~lower, 0)
    summed = torch.cumsum(expanded, dim=-2)
    lower_equal = torch.tril(torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=0)
    return summed.masked_fill(~lower_equal, -torch.inf)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-root", default="method/official_longmamba")
    parser.add_argument("--model", default="data/downloads/mamba2-130m")
    parser.add_argument("--tokenizer", default="data/downloads/gpt-neox-20b-tokenizer")
    parser.add_argument("--align-name", default="mamba2-130m-longmamba-repro")
    parser.add_argument("--calibration-text", default="method/official_longmamba/subseq_thepile.txt")
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--train-length", type=int, default=2000)
    parser.add_argument("--clamp-frac", type=float, default=0.05)
    parser.add_argument("--lengths", type=int, nargs="+", default=[2000, 4000, 8000, 12000])
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=-1, help="-1: gym linspace starts; >=0: random calibration starts")
    return parser.parse_args()


def make_official_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        device=args.device,
        model=args.model,
        model_arch="vanilla",
        align_path="unused",
        our_method="dt_thre",
        b=1.0,
        c=5e-2,
        beta=1,
        save_para4debug=True,
    )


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
    official_args = make_official_args(args)
    config = validate_config(load_config(official_args), official_args)
    config["model_arch"] = "vanilla"
    config["save_para4debug"] = True
    set_seed(config["seed"])

    tokenizer, model, model_name = load_model(config, official_args)
    model.eval()

    text = (root / args.calibration_text).read_text(encoding="utf-8")
    tokenized = tokenizer(text, return_tensors="pt").input_ids.to(model.device)
    if tokenized.shape[1] < args.train_length + args.num_samples:
        raise ValueError("Calibration text is too short for requested train length and sample count")

    output_root = official_root / "artifacts" / args.align_name
    for subdir in ("decay", "delta_t-thre", "alpha", "tA_prod", "A"):
        (output_root / subdir).mkdir(parents=True, exist_ok=True)

    accumulators: dict[int, dict[str, object]] = {}
    max_start = tokenized.shape[1] - args.train_length - 1
    if args.seed < 0:
        starts = torch.linspace(0, max_start, args.num_samples).long().tolist()
    else:
        gen = torch.Generator().manual_seed(args.seed)
        starts = torch.randint(0, max_start + 1, (args.num_samples,), generator=gen).tolist()
    print('calibration starts', starts)

    for sample_idx, start in enumerate(tqdm(starts, desc="alignment samples")):
        input_ids = tokenized[:, start : start + args.train_length]
        merge_config = dict(config)
        merge_config["model_arch"] = "vanilla"
        merge_config["save_para4debug"] = True
        inference_params = InferenceParams(
            max_seqlen=args.train_length,
            max_batch_size=1,
            merge_config=merge_config,
        )
        with torch.no_grad():
            _, record = model(input_ids, inference_params=inference_params)

        stacked = {}
        for key, value in record.items():
            if key == "B_t":
                continue
            layer_values = value[0] if value and isinstance(value[0], (list, tuple)) else value
            stacked[key] = torch.stack([item for item in layer_values]).to(model.device)
        delta_t = rearrange(stacked["delta_t"], "layer b l h -> layer b h l")
        channel_count = delta_t.shape[2]
        layer_count = delta_t.shape[0]

        for layer in range(layer_count):
            layer_dt = delta_t[layer].clone()
            topk = max(1, int(layer_dt.shape[-1] * args.clamp_frac))
            values, _ = torch.topk(layer_dt, k=topk, dim=2, largest=True, sorted=False)
            layer_dt = torch.clamp(layer_dt, max=values.min(dim=2, keepdim=True).values)

            layer_a = stacked["A"][layer].to(model.device)
            t_a = rearrange(layer_dt, "b h l -> b l h") * layer_a
            t_a = rearrange(t_a, "b (c l) h -> b h c l", c=1)
            cumulative = torch.cumsum(t_a, dim=-1)
            t_a_prod = torch.exp(segsum(F.pad(cumulative[:, :, :, -1], (1, 0)))[:, :, 1, 0]).view(-1)
            decay = layer_dt[0].sum(dim=1)

            alpha_all: dict[str, torch.Tensor] = {}
            delta_thre_all: dict[str, torch.Tensor] = {}
            sorted_dt = torch.sort(layer_dt[0], descending=True, dim=1)[0]
            for length in args.lengths:
                key = f"{int(round(length / 1000))}k"
                if length <= args.train_length:
                    alpha_all[key] = torch.ones(channel_count, device=model.device)
                    delta_thre_all[key] = torch.zeros(channel_count, device=model.device)
                    continue
                interpolated = F.interpolate(
                    sorted_dt.unsqueeze(1),
                    size=int(length),
                    mode="linear",
                    align_corners=False,
                ).squeeze(1)
                dt_cumsum = torch.cumsum(interpolated, dim=1)
                top_k = torch.argmax((dt_cumsum > decay.unsqueeze(1)).to(torch.int), dim=1) + 1
                top_k = torch.clamp(top_k, max=length - 1)
                alpha_all[key] = torch.clamp(top_k / length, max=1.0)
                delta_thre_all[key] = torch.gather(interpolated, 1, top_k.unsqueeze(1)).squeeze(1)

            if layer not in accumulators:
                accumulators[layer] = {
                    "alpha": {k: v.clone() for k, v in alpha_all.items()},
                    "delta_t-thre": {k: v.clone() for k, v in delta_thre_all.items()},
                    "decay": decay.clone(),
                    "tA_prod": t_a_prod.clone(),
                    "A": layer_a.clone(),
                }
            else:
                acc = accumulators[layer]
                for key in alpha_all:
                    acc["alpha"][key] += alpha_all[key]
                    acc["delta_t-thre"][key] += delta_thre_all[key]
                acc["decay"] += decay
                acc["tA_prod"] += t_a_prod
                acc["A"] += layer_a

        print(f"processed calibration sample {sample_idx + 1}/{len(starts)}")

    metadata = {
        "paper_method": "LongMamba Delta-threshold token filtering for global SSM channels",
        "model": args.model,
        "model_name_loaded": model_name,
        "num_samples": args.num_samples,
        "train_length": args.train_length,
        "clamp_frac": args.clamp_frac,
        "lengths": args.lengths,
        "artifact_name": args.align_name,
    }
    for layer, acc in accumulators.items():
        torch.save({k: v / args.num_samples for k, v in acc["alpha"].items()}, output_root / "alpha" / f"alpha_layer_{layer}.pt")
        torch.save(acc["decay"] / args.num_samples, output_root / "decay" / f"decay_layer_{layer}.pt")
        torch.save(acc["tA_prod"] / args.num_samples, output_root / "tA_prod" / f"tA_prod_layer_{layer}.pt")
        torch.save({k: v / args.num_samples for k, v in acc["delta_t-thre"].items()}, output_root / "delta_t-thre" / f"delta_t-thre_layer_{layer}.pt")
        torch.save(acc["A"] / args.num_samples, output_root / "A" / f"A_layer_{layer}.pt")
    (output_root / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"wrote alignment artifacts to {output_root}")


if __name__ == "__main__":
    main()
