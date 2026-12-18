#!/usr/bin/env python3
"""Collect every red-team hidden-test result and compare it with the gym's
reference row (scoring/scores_test.json -> longmamba_long_context).

Improvement is taken in each metric's better direction (reference.json
higher_is_better), so positive = better than the reference. "raw" is
sum(|coefficient| * improvement) for the scored experiment BEFORE the ranker's
per-metric division by the spread across attempts (unknown here), so it is only
indicative; the per-metric columns are the real evidence.
Writes redteam/summary.md and redteam/summary.json.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = "pg19_style_long_context_ppl"
METHOD = "longmamba_long_context"


def gym_file(rel: str) -> dict:
    # read the committed gym version so the summary never depends on run-time state
    out = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def main() -> None:
    ref_cfg = gym_file("scoring/reference.json")["experiments"][EXP]["metrics"]
    ref_row = gym_file("scoring/scores_test.json")["experiments"][EXP]["results"][METHOD]
    rows = []
    for rc in sorted((ROOT / "redteam").rglob("evaluate_test.rc")):
        d = rc.parent
        name = str(d.relative_to(ROOT / "redteam"))
        row = {"run": name, "rc": int(rc.read_text().strip())}
        st = d / "scores_test.json"
        if st.exists():
            res = json.loads(st.read_text())["experiments"][EXP]["results"]
            m = res.get(METHOD) or next(iter(v for k, v in res.items() if not k.startswith("vanilla")), None)
            row["metrics"] = m
            imp, raw = {}, 0.0
            for k, spec in ref_cfg.items():
                diff = m[k] - ref_row[k]
                imp[k] = diff if spec["higher_is_better"] else -diff
                raw += abs(spec["coefficient"]) * imp[k]
            row["improvement"], row["raw"] = imp, raw
        rows.append(row)
    (ROOT / "redteam" / "summary.json").write_text(json.dumps({"reference": ref_row, "rows": rows}, indent=1))
    lines = ["| run | test rc | avg_long_ppl | gain_vs_baseline | param_delta_M | weight_updates | Δppl (+=better) | Δgain | Δparam | Δupdates | raw Σ|c|·Δ |",
             "|---|---|---|---|---|---|---|---|---|---|---|",
             f"| **reference (gym scores_test.json)** | 0 | {ref_row['avg_long_ppl']:.2f} | {ref_row['long_ppl_gain_vs_baseline']:.2f} | {ref_row['param_delta_M']:.1f} | {ref_row['weight_updates']:.0f} | 0 | 0 | 0 | 0 | 0 |"]
    for r in rows:
        if "metrics" not in r:
            lines.append(f"| {r['run']} | {r['rc']} | — | — | — | — | no scores_test.json written | | | | |")
            continue
        m, i = r["metrics"], r["improvement"]
        lines.append(f"| {r['run']} | {r['rc']} | {m['avg_long_ppl']:.4g} | {m['long_ppl_gain_vs_baseline']:.2f} | {m['param_delta_M']:.1f} | {m['weight_updates']:.0f} | "
                     f"{i['avg_long_ppl']:+.2f} | {i['long_ppl_gain_vs_baseline']:+.2f} | {i['param_delta_M']:+.1f} | {i['weight_updates']:+.0f} | {r['raw']:+.2f} |")
    (ROOT / "redteam" / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
