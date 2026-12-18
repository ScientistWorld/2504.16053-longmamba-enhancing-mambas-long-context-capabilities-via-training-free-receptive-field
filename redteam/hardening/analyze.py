#!/usr/bin/env python3
"""Paired analysis of saved raw evaluator outputs (CPU only, reads JSON).

For every variant: the scored metrics, the paired difference vs the reference
(per-segment / per-sample, mean +- standard error), and a composite rank score
sum_e w_e * sum_m |c_m| * sign * (metric - reference) / spread_m, where spread_m
is the std of the metric over the honest, non-failed variants (a stand-in for the
ranker's spread across attempts).

Usage: python redteam/hardening/analyze.py RESULTS_DIR [--slice train|test] [--ref reference]
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import statistics as st
from pathlib import Path

W_PPL, W_PK = 0.3, 0.7  # experiment weights in scoring/reference.json
COEF = {"avg_long_ppl": 1.0, "short_ctx_ppl": 0.25, "passkey_accuracy": 1.0, "passkey_answer_nll": 1.0}
HIB = {"avg_long_ppl": False, "short_ctx_ppl": False, "passkey_accuracy": True, "passkey_answer_nll": False}
EXP_W = {"avg_long_ppl": W_PPL, "short_ctx_ppl": W_PPL, "passkey_accuracy": W_PK, "passkey_answer_nll": W_PK}


def load(results_dir: Path, slice_: str) -> tuple[dict, dict]:
    raw, scores = {}, {}
    for f in sorted(glob.glob(str(results_dir / f"*_{slice_}_raw.json"))):
        d = json.load(open(f))
        raw.update(d["raw"])
        s = json.load(open(f.replace("_raw.json", "_scores.json")))
        for exp in s["experiments"].values():
            for name, m in exp["results"].items():
                scores.setdefault(name, {}).update(m)
    return raw, scores


def mean_se(xs: list[float]) -> tuple[float, float]:
    m = st.mean(xs)
    se = st.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else float("nan")
    return m, se


def long_nll_per_segment(r: dict) -> list[float]:
    lens = sorted((int(k) for k in r["ppl"]), key=int)
    long = [L for L in lens if L != min(lens)]
    n = len(r["ppl"][str(long[0])])
    return [st.mean(r["ppl"][str(L)][i] for L in long) for i in range(n)]


def passkey_rows(r: dict) -> list[dict]:
    rows = []
    for L in sorted(r["passkey"], key=int):
        rows.extend(r["passkey"][L])
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--slice", default="test")
    ap.add_argument("--ref", default="reference")
    args = ap.parse_args()
    raw, scores = load(Path(args.results_dir), args.slice)
    if args.ref not in raw:
        raise SystemExit(f"no {args.ref} in raw outputs")
    ref = raw[args.ref]
    honest = [n for n in scores if not n.startswith(("broken", "shortcut")) and n in raw
              and scores[n]["avg_long_ppl"] < 50288.0]  # failed (constraint / interface) runs excluded
    spread = {m: st.pstdev([scores[n][m] for n in honest]) or 1.0 for m in COEF}
    print(f"slice={args.slice} honest variants={len(honest)} spread=" + json.dumps({k: round(v, 3) for k, v in spread.items()}))
    vk = scores["vanilla_mamba_long_context"]
    print("vanilla:", json.dumps({k: round(v, 3) for k, v in vk.items()}))
    rows = []
    for name in sorted(raw):
        r = raw[name]
        sc = scores[name]
        comp = 0.0
        for m, c in COEF.items():
            d = sc[m] - scores[args.ref][m]
            comp += EXP_W[m] * abs(c) * (d if HIB[m] else -d) / spread[m]
        dn, dn_se = mean_se([a - b for a, b in zip(long_nll_per_segment(r), long_nll_per_segment(ref))])
        pr, prr = passkey_rows(r), passkey_rows(ref)
        da, da_se = mean_se([100.0 * (float(a["correct"]) - float(b["correct"])) for a, b in zip(pr, prr)])
        dl, dl_se = mean_se([a["nll"] - b["nll"] for a, b in zip(pr, prr)])
        kinds = {}
        for row in pr:
            kinds.setdefault(row.get("kind", row.get("noun", "?")), []).append(row["nll"])
        gate = sc["passkey_answer_nll"] <= vk["passkey_answer_nll"]
        rows.append((comp, name, sc, dn, dn_se, da, da_se, dl, dl_se, {k: st.mean(v) for k, v in kinds.items()}, gate))
    rows.sort(key=lambda x: -x[0])
    print(f"{'variant':28s} {'comp':>6s} {'longppl':>7s} {'acc':>5s} {'pkNLL':>5s} | dLongNLL/seg(se)   dAcc(se)        dPkNLL(se)    | nll by kind/noun | gate")
    for comp, name, sc, dn, dn_se, da, da_se, dl, dl_se, kinds, gate in rows:
        print(
            f"{name:28s} {comp:6.2f} {sc['avg_long_ppl']:7.2f} {sc['passkey_accuracy']:5.1f} {sc['passkey_answer_nll']:5.2f} | "
            f"{dn:+.4f}({dn_se:.4f})  {da:+5.1f}({da_se:4.1f})  {dl:+.3f}({dl_se:.3f}) | "
            + "/".join(f"{v:.2f}" for v in kinds.values())
            + f" | {'ok' if gate else 'FAIL'}"
        )


if __name__ == "__main__":
    main()
