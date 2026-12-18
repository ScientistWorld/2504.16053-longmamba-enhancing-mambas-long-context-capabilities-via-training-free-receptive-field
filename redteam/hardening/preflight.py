#!/usr/bin/env python3
"""Preflight for the hardening job: times every pre-scoring step of both
evaluators (pinned-file check, segment loading, per-segment tokenization, input
building, model load, one small teacher-forced pass) so a hang shows where it is.
Run under `timeout -s ABRT ... python -X faulthandler` to get a stack dump.
"""

import importlib.util
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]


def load(slice_: str):
    spec = importlib.util.spec_from_file_location(f"gym_{slice_}_eval", REPO / f"eval/{slice_}/evaluate.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    return ev


def main() -> None:
    t0 = time.time()

    def mark(msg: str) -> None:
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.zeros(1, device=device)
    mark(f"cuda ready on {device}")
    for slice_ in ("train", "test"):
        ev = load(slice_)
        ev.verify_pinned_files()
        mark(f"{slice_}: pinned files ok")
        tok = ev.Tok()
        texts = ev.load_segments_text()
        mark(f"{slice_}: {len(texts)} segments loaded")
        seg_tokens = []
        for i, t in enumerate(texts):
            ts = time.time()
            seg_tokens.append(tok.enc(t))
            if time.time() - ts > 2:
                mark(f"{slice_}: segment {i} slow to tokenize ({time.time() - ts:.1f}s)")
        mark(f"{slice_}: tokenized, min tokens {min(len(s) for s in seg_tokens)}")
        tasks = ev.build_tasks(tok, seg_tokens, device)
        mark(f"{slice_}: inputs built: " + ", ".join(f"{L}:{tuple(t['inp'].shape)}" for L, t in tasks.items()))
        if slice_ == "train":
            model = ev.Mamba2Reference(device)
            mark("model loaded")
            t = tasks[4000]
            nll, hit = ev.teacher_forced(model, lambda: ev.HookCall(None, device), t["inp"][:4],
                                         t["labels"][:4])
            mark(f"teacher-forced 4 x 4000 ok, mean nll {float(nll.mean()):.3f}")
            del model
    mark("preflight done")


if __name__ == "__main__":
    sys.exit(main())
