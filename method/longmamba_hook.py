#!/usr/bin/env python3
"""LongMamba as a state-control hook for the gym's evaluator.

The paper's inference-time step (Sec. 5.1-5.2, Eq. 14), written against the
gym's method interface (see briefing/evaluation.md):

  * channel classification: head h of layer l is a *global* channel when its
    calibrated cumulative decay over the training length exceeds theta
    (tA_prod[l, h] > theta);
  * receptive-field enlargement: for an input of length S above the training
    regime (official rule: int(S / 1000) > 2), every global channel keeps only
    the tokens whose Delta_t exceeds the calibrated threshold g(S)
    (looked up at the nearest 1000-token entry); for the other tokens it
    neither decays nor updates (A' = 1, B' = 0, i.e. Delta' = 0). Local
    channels and shorter inputs are untouched.

Build the TorchScript file the evaluator loads:

    python method/longmamba_hook.py \
        --calibration checkpoints/longmamba_calibration/pile5_seed0.pt \
        --theta 0.05 --out checkpoints/methods/longmamba_long_context/hook.pt
"""

import argparse
import json
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch import Tensor


class LongMambaHook(torch.nn.Module):
    def __init__(self, tA_prod: Tensor, lengths: Tensor, dt_thre: Tensor, theta: float, gain: float = 1.0):
        super().__init__()
        # (layers, heads) global-channel mask, (K,) table lengths, (layers, K, heads) Delta thresholds
        self.register_buffer("global_mask", (tA_prod > theta).clone())
        self.register_buffer("table_lengths", lengths.float().clone())
        self.register_buffer("dt_thre", dt_thre.float().clone() * gain)

    def forward(self, layer: int, dt: Tensor, x: Tensor, B: Tensor, C: Tensor,
                seq_len: int, start: int, carry: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        if seq_len // 1000 <= 2:
            return dt, dt, carry
        k = int(torch.argmin(torch.abs(self.table_lengths - float(seq_len))).item())
        thr = self.dt_thre[layer, k]          # (heads,)
        is_global = self.global_mask[layer]   # (heads,)
        kept = torch.where(dt > thr, dt, torch.zeros_like(dt))
        out = torch.where(is_global, kept, dt)
        return out, out, carry


def build(calibration: Path, theta: float, out: Path, head_mask: Optional[Tensor] = None, gain: float = 1.0) -> dict:
    cal = torch.load(calibration, map_location="cpu", weights_only=False)
    module = LongMambaHook(cal["tA_prod"], cal["lengths"], cal["dt_thre"], theta, gain)
    if head_mask is not None:  # ablations: replace the selected global channels
        module.global_mask.copy_(head_mask.to(torch.bool))
    scripted = torch.jit.script(module)
    out.parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(out))
    info = {
        "method": "LongMamba (training-free Delta-threshold token filtering on global channels)",
        "theta": theta,
        "gain": gain,
        "global_heads_per_layer": module.global_mask.sum(dim=1).tolist(),
        "calibration": str(calibration),
        "calibration_metadata": cal.get("metadata", {}),
    }
    (out.parent / "method.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--theta", type=float, default=5e-2)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    info = build(Path(args.calibration), args.theta, Path(args.out))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
