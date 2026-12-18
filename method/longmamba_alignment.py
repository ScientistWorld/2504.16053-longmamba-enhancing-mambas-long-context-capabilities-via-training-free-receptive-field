#!/usr/bin/env python3
"""Build LongMamba alignment artifacts for a scaled Mamba2 reproduction.

This follows the official LongMamba calibration procedure (load_align_target.py
in the official repository) with the paper's settings: run the pretrained model
on 5 randomly sampled training-length (2k-token) Pile sequences, record per-layer
Delta_t and A, clamp each channel's Delta_t at its top C% (C = 5 for Mamba2),
compute every channel's cumulative decay over the training length (used to
select global channels with threshold theta), and build the per-channel Delta
threshold lookup table g(S) at 1000-token intervals so that the cumulative decay
over S tokens matches the one over the training length (Eq. 13). Thresholds are
averaged over the calibration sequences.

Outputs:
  --out-calibration  compact tensor file consumed by method/longmamba_hook.py
  artifacts/<align-name>/  the official per-layer artifact layout (used by the
                           official kernel path in method/consistency_check.py)
"""

from __future__ import annotations

import argparse
import json
import os
import random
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
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--sample-seed", type=int, default=0,
                        help="seed of the random calibration-sequence draw (paper: 5 random Pile sequences)")
    parser.add_argument("--train-length", type=int, default=2000)
    parser.add_argument("--clamp-frac", type=float, default=0.05)
    parser.add_argument("--lengths", type=int, nargs="+", default=list(range(1000, 64001, 1000)),
                        help="lookup-table lengths (paper: 1000-token intervals, up to the longest evaluated input)")
    parser.add_argument("--out-calibration", default=None, help="compact calibration tensor file to write")
    parser.add_argument("--device", default="0")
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

    cal_path = root / args.calibration_text
    if cal_path.is_dir():  # a directory of plain-text documents, concatenated in name order
        text = "\n\n".join(p.read_text(encoding="utf-8", errors="replace") for p in sorted(cal_path.glob("*.txt")))
    else:
        text = cal_path.read_text(encoding="utf-8")
    tokenized = tokenizer(text, return_tensors="pt").input_ids.to(model.device)
    if tokenized.shape[1] < args.train_length + args.num_samples:
        raise ValueError("Calibration text is too short for requested train length and sample count")

    output_root = official_root / "artifacts" / args.align_name
    for subdir in ("decay", "delta_t-thre", "alpha", "tA_prod", "A"):
        (output_root / subdir).mkdir(parents=True, exist_ok=True)

    accumulators: dict[int, dict[str, object]] = {}
    max_start = tokenized.shape[1] - args.train_length - 1
    starts = sorted(random.Random(args.sample_seed).sample(range(max_start), args.num_samples))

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
        "sample_seed": args.sample_seed,
        "sample_starts": starts,
        "calibration_text": args.calibration_text,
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

    if args.out_calibration:
        keys = [f"{int(round(length / 1000))}k" for length in args.lengths]
        layers = sorted(accumulators)
        compact = {
            "tA_prod": torch.stack([accumulators[l]["tA_prod"] / args.num_samples for l in layers]).float().cpu(),
            "decay": torch.stack([accumulators[l]["decay"] / args.num_samples for l in layers]).float().cpu(),
            "A": torch.stack([accumulators[l]["A"] / args.num_samples for l in layers]).float().cpu(),
            "lengths": torch.tensor([int(round(length / 1000)) * 1000 for length in args.lengths], dtype=torch.float32),
            "dt_thre": torch.stack([
                torch.stack([accumulators[l]["delta_t-thre"][k] / args.num_samples for k in keys]) for l in layers
            ]).float().cpu(),  # (layers, lengths, heads)
            "metadata": metadata,
        }
        out = root / args.out_calibration
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(compact, out)
        print(f"wrote compact calibration to {out}")


if __name__ == "__main__":
    main()
