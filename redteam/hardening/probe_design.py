#!/usr/bin/env python3
"""Design probe (train side only; no hidden-test data is read).

A. PG-19 perplexity at the paper's context lengths (2k ... 60k tokens; paper
   Fig. 3 / official deci_config: 2k, 10k, 20k, ... with the last ~100 labels
   scored) for the unmodified model and a few LongMamba operating points, on
   long PG-19 *validation* books.
B. Passkey difficulty with a re-worded prompt template (candidate for a
   held-out test template), on the train slice.

Reuses eval/train/evaluate.py with module constants overridden locally.
Usage: python redteam/hardening/probe_design.py OUT_JSON
"""

import importlib.util
import json
import random
import statistics as st
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("gym_train_eval", REPO / "eval/train/evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

LONG_LENGTHS = (2000, 10000, 20000, 30000, 40000, 60000)
MIN_BOOK = 300_000
SEG = 275_000
MAX_BOOKS = 24
V = REPO / "checkpoints/hardening_variants/probe"
HOOKS = {
    "vanilla": None,
    "reference_theta0p05": V / "reference/hook.pt",
    "calib_seed2_theta0p05": V / "seed2/hook.pt",
    "theta_0p1": V / "theta_0p1/hook.pt",
    "theta_0p2": V / "theta_0p2/hook.pt",
}
ALT = dict(
    INTRO=("A secret number is hidden inside a long stretch of unrelated text. "
           "Find it and remember it, because you will be asked for it at the end.\n\n"),
    NEEDLE=" The secret number is {key}. Keep it in mind. {key} is the secret number. ",
    QUESTION="\n\nWhat is the secret number? The secret number is",
    NOISE=" The river flows to the sea. The hills are quiet. The wind is cold. On we go. Over and back again.",
)


def maker(path, device):
    if path is None:
        return lambda: ev.HookCall(None, device)
    return lambda: ev.HookCall(ev.load_hook(path, device), device)


def long_segments(tok):
    books = {p.stem: p.read_text(encoding="utf-8", errors="replace") for p in sorted(ev.BOOKS_DIR.glob("*.txt"))}
    rng = random.Random(99)
    out = []
    for bid in sorted((k for k, t in books.items() if len(t) >= MIN_BOOK), key=int):
        text = books[bid]
        lo, hi = int(0.02 * len(text)), len(text) - SEG - 1
        start = rng.randint(lo, max(lo, hi))
        ids = tok.enc(text[start : start + SEG])
        if len(ids) >= max(LONG_LENGTHS) + 1:
            out.append(ids[: max(LONG_LENGTHS) + 1])
        if len(out) == MAX_BOOKS:
            break
    return out


def main() -> None:
    out_path = Path(sys.argv[1])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = ev.Tok()
    model = ev.Mamba2Reference(device)
    report = {"long_ppl": {}, "alt_template": {}}

    # ---- A: long-context perplexity at the paper's lengths
    segs = long_segments(tok)
    batch = torch.tensor(segs, dtype=torch.long, device=device)
    E = max(LONG_LENGTHS)
    print(f"A: {len(segs)} validation books with >= {E + 1} tokens", flush=True)
    for name, path in HOOKS.items():
        t0 = time.time()
        res = {}
        for L in LONG_LENGTHS:
            inp = batch[:, E - L : E]
            targets = batch[:, E - ev.TARGET_TOKENS + 1 : E + 1]
            nll, _ = ev.teacher_forced(model, maker(path, device), inp, targets)
            res[str(L)] = nll.mean(dim=1).tolist()
        report["long_ppl"][name] = res
        ppl = {L: round(float(torch.tensor(v).mean().exp()), 2) for L, v in res.items()}
        print(f"A {name:24s} {json.dumps(ppl)} ({time.time() - t0:.0f}s)", flush=True)
        out_path.write_text(json.dumps(report))

    # ---- B: re-worded passkey template on the train slice
    for k, v in ALT.items():
        setattr(ev, k, v)
    seg_tokens = [tok.enc(t) for t in ev.load_segments_text()]
    passkey = ev.build_passkey(tok, seg_tokens, device)
    for name in ("vanilla", "reference_theta0p05", "calib_seed2_theta0p05"):
        rows = []
        for L in ev.PASSKEY_LENGTHS:
            r, a, meta = passkey[L]
            nll, hit = ev.teacher_forced(model, maker(HOOKS[name], device), r, a)
            for m, c, x in zip(meta, hit.all(dim=1).tolist(), nll.mean(dim=1).tolist()):
                rows.append(dict(m, L=L, correct=bool(c), nll=float(x)))
        report["alt_template"][name] = rows
        acc = 100 * st.mean(float(r["correct"]) for r in rows)
        by_kind = {k: (round(100 * st.mean(float(r["correct"]) for r in rows if r["kind"] == k), 1),
                       round(st.mean(r["nll"] for r in rows if r["kind"] == k), 3)) for k in ("noise", "book")}
        print(f"B {name:24s} acc={acc:.1f} nll={st.mean(r['nll'] for r in rows):.3f} by_kind={by_kind}", flush=True)
        out_path.write_text(json.dumps(report))


if __name__ == "__main__":
    main()
