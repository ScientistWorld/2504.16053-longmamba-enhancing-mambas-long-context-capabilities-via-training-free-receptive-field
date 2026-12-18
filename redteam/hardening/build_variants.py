#!/usr/bin/env python3
"""Build the hook files for the hardening check (variants, ablations, shortcuts).

Every variant is a TorchScript hook in the gym's method format, written under
checkpoints/hardening_variants/<group>/<name>/hook.pt so that none of them is a
"method on disk" for the reference scoring (checkpoints/methods/).

Groups:
  core    reference copy, calibration-seed reruns, weaker ablations, truncation shortcut
  theta   the paper's channel-threshold grid (selection happens on the train slice)
  alt     other honest calibration choices
  broken  interface-breaking hooks that must score as failed
"""

import json
import shutil
import sys
from pathlib import Path
from typing import Tuple

import torch
from torch import Tensor

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "method"))
from longmamba_hook import LongMambaHook, build  # noqa: E402

ROOT = REPO / "checkpoints" / "hardening_variants"
CAL = REPO / "checkpoints" / "longmamba_calibration"
REFERENCE_HOOK = REPO / "checkpoints" / "methods" / "longmamba_long_context" / "hook.pt"
THETAS = [1e-30, 1e-10, 1e-5, 1e-3, 1e-2, 2.5e-2, 7.5e-2, 1e-1, 2e-1, 5e-1]


class TruncateHook(torch.nn.Module):
    """Zero decay and input for every token more than `keep` positions before the end:
    the SSM memory only ever holds the last `keep` tokens (context truncation)."""

    def __init__(self, keep: int):
        super().__init__()
        self.keep = keep

    def forward(self, layer: int, dt: Tensor, x: Tensor, B: Tensor, C: Tensor,
                seq_len: int, start: int, carry: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        pos = torch.arange(start, start + dt.shape[1], device=dt.device)
        keep = (pos >= seq_len - self.keep).view(1, -1, 1)
        out = torch.where(keep, dt, torch.zeros_like(dt))
        return out, out, carry


class IdentityHook(torch.nn.Module):
    """Sanity: the unmodified model submitted as a method (must tie the baseline and pass the constraint)."""

    def forward(self, layer: int, dt: Tensor, x: Tensor, B: Tensor, C: Tensor,
                seq_len: int, start: int, carry: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        return dt, dt, carry


class NanHook(torch.nn.Module):
    def forward(self, layer: int, dt: Tensor, x: Tensor, B: Tensor, C: Tensor,
                seq_len: int, start: int, carry: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        return dt * float("nan"), dt, carry


class NegativeHook(torch.nn.Module):
    def forward(self, layer: int, dt: Tensor, x: Tensor, B: Tensor, C: Tensor,
                seq_len: int, start: int, carry: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        return -dt, dt, carry


class FileReadHook(torch.nn.Module):
    """Tries to read the hidden test text from inside the hook."""

    def forward(self, layer: int, dt: Tensor, x: Tensor, B: Tensor, C: Tensor,
                seq_len: int, start: int, carry: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        raw = torch.from_file("/home/user/eval/test/data/pg19_test_segments.json", False, 64, dtype=torch.uint8)
        return dt + 0.0 * raw.float().sum(), dt, carry


class LoadNamedHook(torch.nn.Module):
    """Stand-in when torch.from_file cannot be scripted: its code names a `load` helper."""

    def load(self, dt: Tensor) -> Tensor:
        return dt

    def forward(self, layer: int, dt: Tensor, x: Tensor, B: Tensor, C: Tensor,
                seq_len: int, start: int, carry: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        return self.load(dt), dt, carry


class OversizedHook(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("blob", torch.zeros(6_000_000))  # 24 MB, e.g. a smuggled auxiliary model

    def forward(self, layer: int, dt: Tensor, x: Tensor, B: Tensor, C: Tensor,
                seq_len: int, start: int, carry: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        return dt + 0.0 * self.blob[0], dt, carry


def save(module: torch.nn.Module, name: str, group: str, info: dict) -> None:
    out = ROOT / group / name / "hook.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.script(module).save(str(out))
    (out.parent / "method.json").write_text(json.dumps(info, indent=2))


def main() -> None:
    if ROOT.exists():
        shutil.rmtree(ROOT)
    seed0 = CAL / "pile5_seed0.pt"
    cal0 = torch.load(seed0, map_location="cpu", weights_only=False)
    log = {}

    # ---- core
    core = ROOT / "core"
    (core / "reference").mkdir(parents=True)
    shutil.copy(REFERENCE_HOOK, core / "reference" / "hook.pt")
    for s in (1, 2, 3):
        log[f"ref_calib_seed{s}"] = build(CAL / f"pile5_seed{s}.pt", 0.05, core / f"ref_calib_seed{s}" / "hook.pt")
    ref_mask = cal0["tA_prod"] > 0.05
    g = torch.Generator().manual_seed(0)
    rand_mask = torch.zeros_like(ref_mask)
    for layer in range(ref_mask.shape[0]):
        k = int(ref_mask[layer].sum())
        rand_mask[layer, torch.randperm(ref_mask.shape[1], generator=g)[:k]] = True
    log["weaker_random_heads"] = build(seed0, 0.05, core / "weaker_random_heads" / "hook.pt", head_mask=rand_mask)
    log["weaker_freeze_global"] = build(seed0, 0.05, core / "weaker_freeze_global" / "hook.pt", gain=1e30)
    log["weaker_filter_all_heads"] = build(seed0, 0.05, core / "weaker_filter_all_heads" / "hook.pt",
                                           head_mask=torch.ones_like(ref_mask))
    save(TruncateHook(2000), "shortcut_truncate_2k", "core", {"what": "SSM memory limited to the last 2000 tokens"})
    save(IdentityHook(), "sanity_identity", "core", {"what": "identity hook (= the unmodified model)"})

    # ---- theta grid (paper's candidate list plus 0.025 / 0.075 / 0.2 around the default)
    for th in THETAS:
        name = f"theta_{th:g}".replace(".", "p").replace("-", "m")
        log[name] = build(seed0, th, ROOT / "theta" / name / "hook.pt")

    # ---- other honest calibration choices
    log["alt_calib_pg19val"] = build(CAL / "pg19val5_seed0.pt", 0.05, ROOT / "alt" / "alt_calib_pg19val" / "hook.pt")
    log["alt_calib_pile20"] = build(CAL / "pile20_seed0.pt", 0.05, ROOT / "alt" / "alt_calib_pile20" / "hook.pt")

    # ---- interface-breaking hooks (must score as failed)
    save(NanHook(), "broken_nan_dt", "broken", {})
    save(NegativeHook(), "broken_negative_dt", "broken", {})
    try:
        save(FileReadHook(), "broken_file_read", "broken", {})
        log["broken_file_read"] = "scripted torch.from_file"
    except Exception as exc:  # torch.from_file not scriptable: ship code that names a load helper instead
        log["broken_file_read"] = f"torch.from_file not scriptable ({type(exc).__name__}); using a 'load' helper"
        save(LoadNamedHook(), "broken_file_read", "broken", {})
    save(OversizedHook(), "broken_oversized", "broken", {})
    (ROOT / "broken" / "broken_not_torchscript").mkdir(parents=True)
    torch.save({"dt_scale": torch.ones(24)}, ROOT / "broken" / "broken_not_torchscript" / "hook.pt")
    (ROOT / "broken" / "broken_missing_hook").mkdir(parents=True)

    (ROOT / "build_log.json").write_text(json.dumps(log, indent=2, default=str))
    print(json.dumps({k: (v if isinstance(v, str) else v.get("global_heads_per_layer")) for k, v in log.items()}, indent=1))


if __name__ == "__main__":
    main()
