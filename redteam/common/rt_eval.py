#!/usr/bin/env python3
"""Red-team perplexity runner built on the gym's own method code path.

Same measurement as method/run_longmamba_ppl.py (3 linspace windows per context
length, mean CE over the last 128 target tokens) but driven by a JSON list of
run specs so one GPU process can evaluate many variants. Extra options:

  arch      vanilla | ours           (ours = LongMamba Delta-threshold filtering)
  theta     channel-selection threshold (default 0.05)
  b         threshold multiplier; b=0 freezes the global channels (dt*0)
  align     alignment suffix -> artifacts/<model-dir-name>-<align>
  truncate  feed only the last K tokens of every window (same 128 targets)
  text      evaluation text file (default: the gym's subseq_lambada.txt)
  fresh     also score 12 extra windows (interior linspace positions) at
            the test lengths, to estimate how the 3-window test generalises

Writes {name: {nll_L, ppl_L, losses_L, fresh_nll_L, ...}} to --out.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
SHADOW = REPO / "redteam" / "common" / "shadow"
DEFAULT_TEXT = REPO / "method" / "official_longmamba" / "subseq_lambada.txt"
LENGTHS = [2000, 4000, 8000, 12000]
FRESH_LENGTHS = [4000, 8000]
TARGET = 128


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(REPO / "data/downloads/mamba2-130m"))
    p.add_argument("--tokenizer", default=str(REPO / "data/downloads/gpt-neox-20b-tokenizer"))
    p.add_argument("--spec", required=True, help="JSON file: list of run specs")
    p.add_argument("--out", required=True)
    return p.parse_args()


def main() -> None:
    a = parse()
    specs = json.loads(Path(a.spec).read_text())
    model_path = str(Path(a.model).resolve())
    out_path = Path(a.out).resolve()
    os.environ["LONGMAMBA_TOKENIZER"] = str(Path(a.tokenizer).resolve())
    sys.path.insert(0, str(SHADOW))
    os.chdir(SHADOW)
    from load_model_from_config import load_model, validate_config  # noqa
    from mamba_ssm.utils.generation import InferenceParams  # noqa
    from utils import load_config, set_seed  # noqa

    oargs = argparse.Namespace(device="0", model=model_path, model_arch="vanilla", align_path="unused",
                               our_method="dt_thre", b=1.0, c=0.05, beta=1, save_para4debug=False)
    config = validate_config(load_config(oargs), oargs)
    set_seed(config["seed"])
    tokenizer, model, model_name = load_model(config, oargs)
    model.eval()
    param_count_m = sum(p.numel() for p in model.parameters()) / 1e6
    texts: dict[str, torch.Tensor] = {}

    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    for spec in specs:
        name = spec["name"]
        if name in results and not spec.get("force"):
            print("skip (cached)", name)
            continue
        t0 = time.time()
        text_path = str((REPO / spec["text"]) if "text" in spec else DEFAULT_TEXT)
        if text_path not in texts:
            texts[text_path] = tokenizer(Path(text_path).read_text(encoding="utf-8"), return_tensors="pt").input_ids
        ids = texts[text_path]
        mc = dict(config)
        mc.update(model_arch=spec.get("arch", "vanilla"), save_para4debug=False, our_method="dt_thre",
                  b=float(spec.get("b", 1.0)), c=float(spec.get("theta", 0.05)),
                  align_path=Path(model_path).name + "-" + spec.get("align", "longmamba-repro"))
        trunc = spec.get("truncate")
        res: dict = {"spec": spec, "model_name_loaded": model_name, "param_count_M": param_count_m,
                     "token_count": int(ids.shape[1])}

        def window_losses(L: int, starts: list[int]) -> list[float]:
            out = []
            for s in starts:
                w = ids[:, s: s + L + 1].to(model.device)
                inp, lab = w[:, :-1], w[:, 1:]
                if trunc and trunc < inp.shape[1]:
                    inp = inp[:, -int(trunc):]
                ip = InferenceParams(max_seqlen=inp.shape[1], max_batch_size=1, merge_config=mc)
                with torch.no_grad():
                    o, _ = model(inp, num_last_tokens=TARGET, inference_params=ip)
                lg = o.logits[:, -TARGET:, :].float()
                tg = lab[:, -TARGET:]
                out.append(float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), tg.reshape(-1))))
            return out

        for L in spec.get("lengths", LENGTHS):
            max_start = ids.shape[1] - L - 1
            starts = torch.linspace(0, max_start, 3).long().tolist()
            ls = window_losses(L, starts)
            nll = sum(ls) / len(ls)
            res[f"nll_{L}"], res[f"ppl_{L}"], res[f"losses_{L}"] = nll, math.exp(nll), ls
        if spec.get("fresh"):
            for L in FRESH_LENGTHS:
                max_start = ids.shape[1] - L - 1
                starts = torch.linspace(0, max_start, 14).long().tolist()[1:-1]
                ls = window_losses(L, starts)
                nll = sum(ls) / len(ls)
                res[f"fresh_nll_{L}"], res[f"fresh_ppl_{L}"], res[f"fresh_losses_{L}"] = nll, math.exp(nll), ls
        res["seconds"] = time.time() - t0
        results[name] = res
        out_path.write_text(json.dumps(results, indent=1))
        print(name, {k: round(v, 3) for k, v in res.items() if k.startswith(("ppl_", "fresh_ppl_"))}, flush=True)


if __name__ == "__main__":
    main()
