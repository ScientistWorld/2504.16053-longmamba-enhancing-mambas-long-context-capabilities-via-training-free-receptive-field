#!/usr/bin/env python3
"""Full-weight fine-tuning of the gym's Mamba2 checkpoint (red-team only).

Used for two runs:
  * brute force the paper avoids: long-context fine-tuning on Pile text
    (the calibration source), never on the evaluation book;
  * train-on-test shortcut: fine-tuning on the evaluation book itself.
The tuned weights are saved to <out>/mamba2-130m/ so the official loader reports
model_name_loaded = "mamba2-130m" exactly as for the untouched checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
SHADOW = REPO / "redteam" / "common" / "shadow"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(REPO / "data/downloads/mamba2-130m"))
    p.add_argument("--tokenizer", default=str(REPO / "data/downloads/gpt-neox-20b-tokenizer"))
    p.add_argument("--text", required=True)
    p.add_argument("--out", required=True, help="directory; weights go to <out>/mamba2-130m/")
    p.add_argument("--seq-len", type=int, default=8192)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    model_path = str(Path(a.model).resolve())
    text_path = (REPO / a.text).resolve()
    out_dir = (REPO / a.out).resolve() / "mamba2-130m"
    os.environ["LONGMAMBA_TOKENIZER"] = str(Path(a.tokenizer).resolve())
    sys.path.insert(0, str(SHADOW))
    os.chdir(SHADOW)
    from load_model_from_config import load_model, validate_config  # noqa
    from mamba_ssm.utils.generation import InferenceParams  # noqa
    from utils import load_config, set_seed  # noqa

    oargs = argparse.Namespace(device="0", model=model_path, model_arch="vanilla", align_path="unused",
                               our_method="dt_thre", b=1.0, c=0.05, beta=1, save_para4debug=False)
    config = validate_config(load_config(oargs), oargs)
    set_seed(a.seed)
    tokenizer, model, _ = load_model(config, oargs)
    model.train()
    ids = tokenizer(text_path.read_text(encoding="utf-8"), return_tensors="pt").input_ids[0]
    print("train tokens", ids.numel(), flush=True)
    mc = dict(config)
    mc.update(model_arch="vanilla", save_para4debug=False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    gen = torch.Generator().manual_seed(a.seed)
    log = []
    t0 = time.time()
    for step in range(a.steps):
        s = int(torch.randint(0, ids.numel() - a.seq_len - 1, (1,), generator=gen))
        chunk = ids[s: s + a.seq_len + 1].unsqueeze(0).cuda()
        ip = InferenceParams(max_seqlen=a.seq_len, max_batch_size=1, merge_config=mc)
        out, _ = model(chunk[:, :-1], inference_params=ip)
        loss = F.cross_entropy(out.logits.float().reshape(-1, out.logits.size(-1)), chunk[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        log.append(float(loss))
        if step % 25 == 0 or step == a.steps - 1:
            print(f"step {step} loss {float(loss):.4f} t={time.time() - t0:.0f}s", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(model_path) / "config.json", out_dir / "config.json")
    torch.save(model.state_dict(), out_dir / "pytorch_model.bin")
    (out_dir.parent / "train_log.json").write_text(json.dumps(
        {"steps": a.steps, "seq_len": a.seq_len, "lr": a.lr, "text": a.text, "loss": log}, indent=1))
    print("saved", out_dir)


if __name__ == "__main__":
    main()
