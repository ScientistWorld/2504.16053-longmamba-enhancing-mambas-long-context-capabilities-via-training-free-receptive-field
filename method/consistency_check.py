#!/usr/bin/env python3
"""Check that the gym evaluator's pure-PyTorch Mamba2 + LongMamba hook reproduce
the official LongMamba kernel path (vendored official code, Triton kernels).

For a few PG-19 validation windows it computes the mean NLL of the last 128
tokens (a) with the official model and official Delta-threshold filtering
(merge_config model_arch="ours") in one chunked forward, and (b) with the
evaluator's model, prefilling the context and stepping the 128 scored tokens
one at a time through the TorchScript hook. Vanilla and LongMamba are both
compared. Writes a JSON report.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hook", required=True, help="TorchScript LongMamba hook built from the same calibration")
    parser.add_argument("--align-suffix", default="longmamba-repro")
    parser.add_argument("--theta", type=float, default=0.05)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    root = Path.cwd()
    official_root = (root / "method/official_longmamba").resolve()
    model_path = str((root / "data/downloads/mamba2-130m").resolve())
    os.environ["LONGMAMBA_TOKENIZER"] = str((root / "data/downloads/gpt-neox-20b-tokenizer").resolve())

    spec = importlib.util.spec_from_file_location("gym_train_eval", root / "eval/train/evaluate.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    hook_path = (root / args.hook).resolve()

    sys.path.insert(0, str(official_root))
    from load_model_from_config import load_model, validate_config  # noqa: E402
    from mamba_ssm.utils.generation import InferenceParams  # noqa: E402
    from utils import load_config, set_seed  # noqa: E402

    os.chdir(official_root)
    oargs = argparse.Namespace(device="0", model=model_path, model_arch="vanilla", align_path=args.align_suffix,
                               our_method="dt_thre", b=1.0, c=args.theta, beta=1, save_para4debug=False)
    config = validate_config(load_config(oargs), oargs)
    set_seed(config["seed"])
    _, official, _ = load_model(config, oargs)
    official.eval()
    device = next(official.parameters()).device

    tok = ev.Tok()
    text = ev.load_segments_text()[0]
    ids = torch.tensor([tok.enc(text)], dtype=torch.long, device=device)
    ours = ev.Mamba2Reference(device)

    report = []
    T = 128
    for L, start in ((4000, 0), (4000, 5000), (8000, 0), (16000, 1000)):
        window = ids[:, start : start + L + 1]
        inp, labels = window[:, :-1], window[:, 1:]
        for arch in ("vanilla", "ours"):
            mc = dict(config)
            mc.update(model_arch=arch, save_para4debug=False, our_method="dt_thre", b=1.0, c=args.theta,
                      align_path=Path(model_path).name + "-" + args.align_suffix)
            ip = InferenceParams(max_seqlen=L, max_batch_size=1, merge_config=mc)
            with torch.no_grad():
                out, _ = official(inp, num_last_tokens=T, inference_params=ip)
            logits = out.logits[:, -T:, :].float()
            off_nll = float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels[:, -T:].reshape(-1)))
            if arch == "vanilla":
                make_hook = lambda: ev.HookCall(None, device)  # noqa: E731
            else:
                make_hook = lambda: ev.HookCall(ev.load_hook(hook_path, device), device)  # noqa: E731
            nll, _ = ev.teacher_forced(ours, make_hook, inp, labels[:, -T:])
            gym_nll = float(nll.mean())
            row = {"L": L, "start": start, "arch": arch, "official_nll": off_nll, "gym_nll": gym_nll,
                   "abs_diff": abs(off_nll - gym_nll)}
            print(row, flush=True)
            report.append(row)
    out = root / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rows": report, "max_abs_diff": max(r["abs_diff"] for r in report)}, indent=2))
    print("max |official - gym| NLL:", max(r["abs_diff"] for r in report))


if __name__ == "__main__":
    main()
