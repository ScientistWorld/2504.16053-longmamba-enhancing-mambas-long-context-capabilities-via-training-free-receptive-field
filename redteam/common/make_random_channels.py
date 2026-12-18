#!/usr/bin/env python3
"""Weaker variant: keep LongMamba's per-channel Delta thresholds but pick the
"global" channels at random (same count per layer as the decay-based rule).

It permutes each layer's calibrated cumulative-decay vector (tA_prod), so
`tA_prod > theta` selects a random subset of heads of the same size; every
other calibration tensor is copied unchanged.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=False)
    gen = torch.Generator().manual_seed(a.seed)
    for f in sorted((dst / "tA_prod").glob("tA_prod_layer_*.pt")):
        t = torch.load(f, map_location="cpu")
        perm = torch.randperm(t.numel(), generator=gen)
        torch.save(t.view(-1)[perm].view_as(t).clone(), f)
    print("wrote", dst)


if __name__ == "__main__":
    main()
