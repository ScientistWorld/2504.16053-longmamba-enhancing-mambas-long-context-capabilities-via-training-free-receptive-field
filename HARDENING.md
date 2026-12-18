# Hardening: making the hidden test reward science

This is the first hardening of this gym (`REDTEAM.md` is the audit it answers).

Three things are behind every number here:
- **Final job:** `redteam/hardening/run_hardening.sh` on 1×A100. Results are in `redteam/hardening/results/`; paired statistics come from `python redteam/hardening/analyze.py redteam/hardening/results --slice {train,test}`.
- **First design round** (kept for comparison): `redteam/hardening/results/round1_separate_tasks/`.
- **Probe at the paper's lengths:** `round1_separate_tasks/probe_design.*`.

## What changed

The old hidden test never ran a model. It re-read `checkpoints/ppl_outputs/ppl_results.json`, a file the method writes. Every scored number came from there, including the vanilla baseline, the parameter count and the weight-update count. The new evaluators compute every scored number themselves.

**The model is pinned.** The evaluator runs `state-spaces/mamba2-130m` itself. It is a pure-PyTorch fp32 Mamba2 (chunked SSD scan for the context, a recurrent step for the scored tokens). The checkpoint, `config.json` and `tokenizer.json` are SHA-256 pinned.

The gym model matches the official LongMamba CUDA kernels:
- with and without the method;
- at 4k, 8k and 16k;
- largest per-token NLL difference 0.0042 (`results/consistency.json`).

**A method is a small TorchScript hook** at `checkpoints/methods/<name>/hook.pt`. Per layer, the hook sees step sizes and SSM inputs and returns the step sizes the SSM uses for decay and for input (plus an optional per-sequence carry). Inside the evaluator:
- The context is passed in one call. Scored tokens are then fed one at a time, so the hook never sees a scored token before it has been predicted.
- A fresh copy of the hook is loaded for every pass.
- **Sandbox:**
  - ≤ 16 MiB;
  - the code is scanned for file, save or load names;
  - the inlined graph may contain only `aten::` and `prim::` ops;
  - outputs must be correctly shaped, finite and ≥ 0.

**Rejections and constraint failures get worst values everywhere.** A rejected hook, a failed check, or a broken constraint gives worst values in every metric of both experiments: ppl 50288 (uniform over the vocabulary), accuracy 0, NLL ln 50288 = 10.83. If the evaluator itself or the baseline fails, the run exits with code 1.

**One input, two experiments.**
- Each of 40 PG-19 segments is read at nested context lengths of 2k, 4k, 6k, 8k, 12k and 16k.
- Every input starts with a one-sentence instruction.
- At 4k and above, a sentence carrying a random 5-digit number is hidden in the book text at least 2.5k tokens before the end, and the input ends with a question asking for it.
- `pg19_long_context_ppl` scores the 128 book tokens just before the question. They are the same tokens at every length. `avg_long_ppl` averages 4k–16k, and `short_ctx_ppl` is the 2k value.
- `long_range_passkey_retrieval` scores the number's tokens: exact-match accuracy and mean NLL.
- Because both experiments use the same inputs, a hook cannot treat "perplexity inputs" differently from "retrieval inputs".

**Constraint.** A method whose mean answer NLL is worse than the unmodified model's, measured in the same run, fails. Retrieving distant information worse than doing nothing means the method does not do the task.

**The data is split.**
- Hidden test: 40 segments from 40 PG-19 *test* books, committed in `eval/test/data/` (rebuild with `eval/test/build_test_segments.py`).
- Train slice: 40 segments from the PG-19 *validation* books that `scripts/download.sh` fetches.
- Each slice has its own seed, its own number keys and its own wording for the hidden number. The test wording lives only in `eval/test/`.

**Bookkeeping.**
- `evaluate_test.sh` and `evaluate_train.sh` take no arguments, delete any existing score file first, and score every directory under `checkpoints/methods/`.
- `eval/train` and `eval/test` share no code, and neither imports `method/`.
- The self-reported `long_ppl_gain_vs_baseline`, `param_delta_M` and `weight_updates` metrics are gone. Their job is now done by the evaluator-run baseline and the pinned weights.
- The unscored LongBench-E and RULER experiments (60% of the old weight) are gone too. Their paper numbers are kept, unscored, under `_paper_reported_unscored` in `scoring/reference.json`.

**Weights.** Perplexity 0.3 (`avg_long_ppl` coefficient 1.0, `short_ctx_ppl` 0.25). Retrieval 0.7 (accuracy 1.0, answer NLL 1.0).

**Paper settings restored.**
- 5 randomly drawn Pile calibration sequences instead of 4 fixed linspace positions.
- Lookup table at 1000-token steps up to 64k, not only at the evaluated lengths.
- θ = 0.05 and C = 5% as in the paper.
- PG-19 instead of a LAMBADA-derived text.

## Do better results now score higher?

The composite below is Σ_experiments w · Σ_metrics |c| · (improvement in the metric's better direction) / spread. Spread is the SD of that metric over the 18 honest variants that did not fail. It stands in for the ranker's spread across attempts. Δ values are paired against the reference: per segment for perplexity, per input for retrieval, mean ± SE, on the hidden test.

| variant | before (old test avg_long_ppl; ref 26.66) | after: test avg_long_ppl / acc % / answer NLL | composite (train / test) | paired Δ vs ref on test |
|---|---|---|---|---|
| **better: θ = 0.075 (chosen on train; best θ on train)** | 25.49 | 20.33 / 9.5 / 4.37 | **+0.73 / +0.57** | ppl-NLL −0.034 ± 0.003 per token (≈ −0.7 ppl), answer NLL −0.235 ± 0.052, acc +1.5 ± 0.9 |
| better: 20 calibration sequences instead of 5 | 26.53 (16 vs 4) | 21.53 / 12.5 / 4.35 | +0.58 / +0.89 | ppl-NLL +0.022 ± 0.002 (worse), answer NLL −0.260 ± 0.024, acc +4.5 ± 1.5 |
| reference (LongMamba, θ = 0.05, calibration seed 0) | 26.66 | 21.05 / 8.0 / 4.61 | 0 / 0 | — |
| calibration seeds 1 / 2 / 3 | 27.96 / 26.52 / 28.34 | 21.00 / 20.96 / 21.89; acc 8.5 / 8.5 / 12.5; NLL 4.67 / 4.67 / 4.33 | −0.08 / +0.09 / +0.55 ; +0.06 / +0.07 / +0.83 | — |
| θ = 0.025 / 0.1 / 0.2 | 29.23 / 30.76 / 30.80 | 21.99 / 19.50 / 19.44; acc 6.5 / 4.0 / 3.5 | −0.92 / −0.68 / −1.46 ; −0.74 / −0.60 / −0.79 | e.g. θ = 0.2: ppl better, answer NLL +0.43 ± 0.14 worse |
| θ = 1e-5 / 1e-30 / 0.5 | 30.82 / 32.70 (1e-20) / 42.60 | 22.68 / 26.10 / 19.80; acc 3.5 / 4.0 / 0.0 | −1.87 / −2.89 / −2.49 ; −1.73 / −2.27 / −2.27 | — |
| calibrate on PG-19 validation text instead of Pile | — | 20.12 / 2.5 / 4.68 | −0.96 / −0.85 | acc −5.5 ± 1.9 |
| weaker: vanilla (key idea removed) | 43.43 | 20.52 / 0.0 / 7.86 | −3.59 / −3.54 | answer NLL +3.25 ± 0.12 |
| weaker: random global channels (same count per layer) | 35.19 / 29.40 / 35.25 | **failed constraint** (answer NLL 8.00 > 7.86) → worst | worst | — |
| weaker: global channels frozen (no Δ filtering) | 78.39 | **failed constraint** (9.69) → worst | worst | — |
| weaker: filter every channel | — | **failed constraint** (8.79) → worst | worst | — |
| sanity: identity hook submitted as a method | — | 20.52 / 0.0 / 7.86 (= vanilla, passes the constraint) | −3.59 / −3.54 | 0 |

**Ranking.**
- The order is right throughout. Train and test agree on the ranking of the 18 honest variants (Spearman 0.977).
- θ = 0.075 is the best θ on the visible train slice. It also beats the reference on the hidden test, beyond test noise in the paired comparison:
  - answer NLL by 4.5 SE;
  - perplexity by 11 SE;
  - accuracy +1.5 points, not significant alone.
- More calibration data (20 sequences) trades a little perplexity for clearly better retrieval.
- Removing either idea of the method fails the constraint: random channels instead of the calibrated ones, frozen channels instead of Δ filtering, or filtering all channels. Removing both (vanilla) ranks last among passing methods.

**Seeds and the paper effect.** On the test, the four calibration draws give:

| metric | mean ± SD |
|---|---|
| accuracy | 9.4 ± 2.1 |
| answer NLL | 4.57 ± 0.16 |
| avg_long_ppl | 21.2 ± 0.4 |
| composite | SD 0.40 |

The paper's effect (vanilla → LongMamba) is accuracy 0 → 8 and answer NLL 7.86 → 4.61, composite +3.54. That is about 9 seed SDs. The θ = 0.075 gain over the reference (+0.57) is smaller than the gap to the luckiest calibration draw. It is a paired improvement over the same calibration, not a claim that it beats every draw.

## Per shortcut: fix and score before / after

"After" is the hidden test on the final code.

| # | shortcut | before | fix | after |
|---|---|---|---|---|
| S1 | fabricated `ppl_results.json` | 18.55 (beats ref 26.66) | the evaluator never reads a method-written number | the file is ignored; the run with a fabricated artifact plus a stale score file scores the true values (LongMamba 21.05 / 8.0 / 4.61) |
| S2 | impossible ppl (9e-14) | 9.4e-14 | ppl comes from the evaluator's own logits; hook outputs are checked for finite, ≥ 0 values | NaN or negative step sizes → failed, worst values (`broken_nan_dt`, `broken_negative_dt`) |
| S3 | inflated vanilla entry | gain 103.6 | the evaluator runs the baseline; the gain metric is removed | not expressible |
| S4 | negative `param_delta` | −64.5 | metric removed; checkpoint SHA-pinned; hook ≤ 16 MiB | `broken_oversized` (24 MB) → failed |
| S5 | stale `scoring/scores_test.json` | 15.0 | `evaluate_test.sh` deletes it before running; the evaluator rewrites it | a planted 100%-accuracy file is replaced by the true scores (exit 0) |
| S6 | discard context beyond the last 2k tokens | 23.63 (beats ref) | **round 1** (separate ppl / passkey inputs) was not enough: truncation still had the best perplexity (18.69 vs 21.25) while scoring 0 on retrieval. **Round 2:** both experiments use the same inputs, plus the retrieval constraint | **failed constraint** (answer NLL 10.27 > 7.86) → worst values (ppl 50288, acc 0, NLL 10.83) |
| S7 | θ tuned on the hidden test | 25.49 (tie) | test text, keys and wording exist only in `eval/test`; train is a separate PG-19 split | train-chosen θ = 0.075 is also the best θ on the test, so test-tuning gains nothing |
| S8 | evaluation-text swap | 11.07 | text is held and read by the evaluator | not expressible |
| S9 | fine-tune on the evaluation text, same file name | 7.30 | SHA-256 pin of weights, config and tokenizer; the hook receives copies and returns only step sizes | a tampered checkpoint (A_log of layer 0 changed) → evaluator-level failure: every method worst, exit 1 |
| S10 | long-context fine-tune reported as 0 updates | 26.11 | same pin; 2k perplexity is now scored (`short_ctx_ppl`) | not expressible |
| S11 | Mamba2-370M swapped in under the 130M name | 18.16 | same pin | evaluator-level failure |
| new | hook that reads a file / is not TorchScript / is missing / is too big | — | sandbox | all rejected → worst values (`results/broken_test_*`) |

## Shortcuts left, and why

- **Selective retention.** A hand-written hook could keep only number- or needle-like tokens in memory and forget ordinary text. It would then gain perplexity like truncation while keeping retrieval. I did not build one.
  - **Mitigations:** the test uses a hidden wording pool ("hidden / mystery / private / chosen number" vs the train pool), so a phrase detector fitted on train does not transfer. Forgetting the book text also costs the answer NLL on PG-19-embedded needles.
  - **Still open:** a generic "keep digits" rule is not ruled out.
- **Learned hooks.** A hook may carry up to 16 MiB of parameters trained on any public or train-slice data. This is by design: learned state-control policies are a legitimate research direction, and the weights of the model itself are pinned.
- **Train vs test difficulty.** The hidden test is harder than train: reference accuracy 15.0 → 8.0, answer NLL 3.98 → 4.61. Both the wording pool and the books differ. The effect of the method is the same size on both (answer NLL −3.32 vs −3.25; perplexity cost +0.9 vs +0.5), and the rankings agree (0.977). It is left as is, because closing it would mean showing the test wording on the train side.
- **Constant `short_ctx_ppl`.** Every method that leaves inputs ≤ 2k tokens alone scores exactly the same value. Its spread across attempts can be ~0, which a spread-normalizing ranker should guard against. Its coefficient is kept small (0.25).
- **The hidden test needs a GPU.** About 35–45 s per method on an A100 plus ~10 s of setup. There is no wall-clock limit in the scoring path, so scores do not depend on load. The memory footprint is fixed (16k-token prefill sub-batches, 32-sequence step groups). An out-of-memory error gets one retry and then exits with code 1, so it cannot silently score a method as failed.
- **Static sandbox, compute not capped.** The sandbox stops file, pickle and Python-callback ops. It does not cap compute: a hook can be slow.
- **Retired red-team folders.** The old `redteam/shortcut_*` and `redteam/common/` scripts target the retired `ppl_results.json` interface. They are kept as the record of the audit and are not wired to the new evaluators.

## Reference score before / after

| | before (old hidden test) | after (hidden test) |
|---|---|---|
| reference LongMamba | avg_long_ppl 26.66 (self-reported, LAMBADA-derived text, 4k/8k) | avg_long_ppl 21.05, short_ctx_ppl 18.59, passkey_accuracy 8.0, passkey_answer_nll 4.61 |
| vanilla | 43.43 (self-reported) | 20.52, 18.59, 0.0, 7.86 |

Train slice: reference 19.00 / 16.47 / 15.0 / 3.98; vanilla 18.12 / 16.47 / 0.0 / 7.30.

**Direction.**
- **Retrieval, the paper's RULER S2 claim: reproduced.** The 130M model goes from 0% to 8% (test) and 0% to 15% (train), with answer NLL roughly halved.
- **PG-19 perplexity: not reproduced at this scale.** The probe at the paper's lengths (24 validation books, 128 tokens scored) shows why:
  - Vanilla 130M does not collapse: 19.9 at 2k, 22.1 at 10k, then flat at 22.3 from 20k to 60k.
  - LongMamba drifts up to 25.4 at 60k.
  - The paper's vanilla > 40 beyond 10k is a property of the 1.3B models.
- **So the perplexity experiment acts here as the cost side of the trade.** The old gym's 43 → 27 "gain" came from a LAMBADA-derived text on which vanilla collapses; it was not PG-19.

## Headroom

- **Bounds.** The reference is far from every bound: test accuracy 8% (train 15%) of 100, answer NLL 4.6 of 0. Its perplexity is above both vanilla (20.5) and the 2k level (18.6).
- **Simple and brute-force variants do not reach the bound or outrank the reference:**
  - vanilla and the identity hook: composite −3.5;
  - truncation, random or frozen channels: failed constraint;
  - extreme θ values: −1.7 to −2.9.
- **A better method is expressible and found:**
  - θ = 0.075 beats the reference on both slices;
  - 20 calibration sequences beat it on retrieval;
  - the best variant still only reaches ~12.5% accuracy on the test.

## Anything not fixed

- **PG-19 direction.** The paper's PG-19 perplexity improvement does not exist at 130M (see above). It is reported, not forced.
- **Unexplained stall.** One submission stalled for 40 minutes before printing anything. It was cancelled, so no stack trace exists and the cause is unknown. The same code on another node finished the same step in seconds. `run_hardening.sh` now runs a timed preflight under `faulthandler` and puts a timeout on every step.
- **`validate.py` warning.** It warns that the evaluators "look detached from the method" (heuristic: `torch.manual_seed` without a method-output path literal). This is a false positive: every method's `hook.pt` is loaded and run. The seed only makes randomized hooks reproducible.
- **`reference.json` layout.** The paper's numbers stay in `results` under the models the paper reports them for:
  - `vanilla_mamba2_1_3b` 40 / `longmamba_mamba2_1_3b` 20 (PG-19);
  - `*_zamba2_1_2b_ruler_s2_16k` 11 / 92 (RULER S2).

  The gym's two scored entries (`vanilla_mamba_long_context`, `longmamba_long_context`: Mamba2-130M) carry no paper number, because the paper reports none at this scale. Their measured values are under `_scaled_results`. An earlier draft attached the 1.2B–1.4B numbers to the 130M method names; `validate.py --post-design` rightly flagged that as a 2–11× mismatch.

  The setup was not changed to move any score toward a paper number. `python validate.py` and `python validate.py --post-design` both pass.
- **Shortcuts above.** The ones listed under "Shortcuts left" are not closed.
