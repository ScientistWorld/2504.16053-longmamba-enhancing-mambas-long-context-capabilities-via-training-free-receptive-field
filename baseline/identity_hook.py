#!/usr/bin/env python3
"""Minimal method hook: the identity (= the vanilla baseline).

This is the smallest valid method for the gym's interface. Copy it to start a
new method: the evaluator loads checkpoints/methods/<name>/hook.pt and calls
forward once per Mamba2 layer with that layer's step sizes, and uses the
returned (dt_decay, dt_input) for the state decay exp(dt_decay * A) and the
state input dt_input * B x. See briefing/evaluation.md.

    python baseline/identity_hook.py --out checkpoints/methods/my_method/hook.pt
"""

import argparse
from pathlib import Path
from typing import Tuple

import torch
from torch import Tensor


class IdentityHook(torch.nn.Module):
    def forward(self, layer: int, dt: Tensor, x: Tensor, B: Tensor, C: Tensor,
                seq_len: int, start: int, carry: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        return dt, dt, carry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.script(IdentityHook()).save(str(out))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
