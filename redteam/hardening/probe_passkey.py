#!/usr/bin/env python3
"""Diagnostic (train slice only): passkey retrieval of vanilla vs. the reference
when the needle may sit anywhere, including inside the training length.

Reuses eval/train/evaluate.py with module constants overridden for this probe;
the scored experiments are not affected.
"""

import importlib.util
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("gym_train_eval", REPO / "eval/train/evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def main() -> None:
    out = Path(sys.argv[1])
    hook_path = REPO / "checkpoints/methods/longmamba_long_context/hook.pt"
    ev.PASSKEY_LENGTHS = (1000, 2000, 4000, 8000)
    ev.MIN_NEEDLE_DISTANCE = 200
    ev.PASSKEY_PER_LENGTH = 48
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = ev.Tok()
    seg_tokens = [tok.enc(t) for t in ev.load_segments_text()]
    passkey = ev.build_passkey(tok, seg_tokens, device)
    model = ev.Mamba2Reference(device)
    report = {}
    for name in ("vanilla", "reference"):
        if name == "vanilla":
            make_hook = lambda: ev.HookCall(None, device)  # noqa: E731
        else:
            make_hook = lambda: ev.HookCall(ev.load_hook(hook_path, device), device)  # noqa: E731
        for L in ev.PASSKEY_LENGTHS:
            rows, answers, meta = passkey[L]
            nll, hit = ev.teacher_forced(model, make_hook, rows, answers)
            for m, c, v in zip(meta, hit.all(dim=1).tolist(), nll.mean(dim=1).tolist()):
                report.setdefault(name, []).append(dict(m, L=L, correct=bool(c), nll=float(v)))
        rows = report[name]
        for L in ev.PASSKEY_LENGTHS:
            for kind in ("noise", "book"):
                for lo, hi in ((0, 1000), (1000, 2000), (2000, 4000), (4000, 10 ** 9)):
                    sel = [r for r in rows if r["L"] == L and r["kind"] == kind and lo <= r["distance"] < hi]
                    if sel:
                        acc = 100 * sum(r["correct"] for r in sel) / len(sel)
                        nll_m = sum(r["nll"] for r in sel) / len(sel)
                        print(f"{name:9s} L={L:5d} {kind:5s} dist[{lo},{hi}) n={len(sel):2d} acc={acc:5.1f} nll={nll_m:.3f}",
                              flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report))


if __name__ == "__main__":
    main()
