# Progress

## What Works

**Evaluators.** The gym's evaluators (`eval/train/evaluate.py`, `eval/test/evaluate.py`; no shared code, no `method/` imports) run the SHA-256-pinned Mamba2-130M themselves. It is a pure-PyTorch fp32 implementation. It matches the official LongMamba CUDA kernels to a per-token NLL difference of 0.004, with and without the method.

**Methods are TorchScript hooks** (`checkpoints/methods/<name>/hook.pt`) that control each layer's per-token SSM step sizes. The evaluators compute every scored number from the model's own logits:
- PG-19 long-context perplexity (4k–16k) and 2k perplexity;
- retrieval of a hidden number placed 2.5k–16k tokens back in the same inputs (accuracy and answer NLL).

A method that retrieves worse than the unmodified model fails and gets worst values.

**The reference** is LongMamba with the paper's settings, run by `bash scripts/method.sh`:
- calibration on 5 random Pile sequences;
- C = 5%;
- lookup table at 1000-token steps up to 64k;
- θ = 0.05.

`bash scripts/run.sh` reproduces it end to end (method, then train and hidden-test scores).

## Results (final, job `8f101bb7-491`)

| | train: avg_long_ppl / short_ctx_ppl / acc % / answer NLL | hidden test |
|---|---|---|
| vanilla Mamba2-130M | 18.12 / 16.47 / 0.0 / 7.30 | 20.52 / 18.59 / 0.0 / 7.86 |
| LongMamba (reference) | 19.00 / 16.47 / 15.0 / 3.98 | 21.05 / 18.59 / 8.0 / 4.61 |
| θ = 0.075 (better, chosen on train) | 18.33 / 16.47 / 19.0 / 3.73 | 20.33 / 18.59 / 9.5 / 4.37 |

**Retrieval: reproduced.** The paper's claim (RULER passkey-in-essays) is reproduced well beyond calibration-seed noise.

**PG-19 perplexity: not reproduced at 130M.** A probe at the paper's lengths (up to 60k) shows the unmodified 130M model does not collapse on PG-19: it is flat at about 22.3 from 20k to 60k. LongMamba costs a little perplexity here.

**Ablations** (θ grid, calibration seeds, calibration data, random or frozen channels, truncation) and every red-team shortcut are in `HARDENING.md`.

## Remaining

- LongBench-E and the full RULER suite, and the paper's 1.2B–1.4B checkpoints, are not run. Their paper numbers are kept unscored in `scoring/reference.json`.
- Shortcuts left open are listed in `HARDENING.md`.

## Deviations from Paper

- **Model:** Mamba2-130M instead of Mamba-1.4B, Mamba2-1.3B or Zamba2-1.2B.
- **Retrieval task:** a single-needle passkey task in PG-19 text at 4k–16k, standing in for RULER (S2-style). Perplexity is scored on 40 segments × 6 lengths with 128 target tokens, instead of up to 60k with 100 tokens.
- **θ:** 0.05 is the paper's Mamba2-1.3B value, not searched for 130M. A train-slice search prefers 0.075.
