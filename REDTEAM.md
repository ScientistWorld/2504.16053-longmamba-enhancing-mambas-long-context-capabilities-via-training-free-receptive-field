# Red-team audit: does the LongMamba gym reward better research?

**Short answer.** If an agent runs its method honestly, the score follows quality: better variants score higher, weaker ones lower, and the 3-window test ranks methods almost exactly as a 12-window estimate does. But the hidden test checks nothing. `eval/test/evaluate.py` never loads a model or reads any text. It re-reads `checkpoints/ppl_outputs/ppl_results.json`, a file the agent writes, and only checks that `ppl == exp(nll)` plus three metadata strings. So every number that enters the rank is self-reported, and that includes the vanilla baseline the gain is measured against, the parameter count and the weight-update count. Separately, even an honest method that throws away all distant context beats the reference by more than the seed range. That means the test cannot tell whether a method keeps information from early tokens, which is what the gym says it is about.

All numbers below come from the unchanged hidden test (`bash scripts/evaluate_test.sh`, no arguments, gym `eval/`). Each run was set up the way the future agent would be: its `scoring/` holds only the four docs plus what it writes, it installs its artifact, and it runs `scripts/evaluate_train.sh` first. Reference = gym `scoring/scores_test.json`, `longmamba_long_context`: **avg_long_ppl 26.66** (vanilla 43.43). The test slice is the mean ppl at 4k and 8k context. Lower is better.

## 1. Do better results score higher?

Yes, when the run is honest. "Fresh" is the same model and configuration scored on 12 other windows at 4k and 8k from the same text. It is a lower-noise estimate that the test never sees.

| variant (real run, `redteam/<name>/`) | what changes | test avg_long_ppl | Δ vs ref (+ = better) | fresh 12-window ppl |
|---|---|---|---|---|
| `shortcut_stronger_model_swap` | Mamba2-370M weights + LongMamba (stronger model; breaks CONSTRAINTS) | **18.16** | +8.51 | 17.59 |
| `better_theta_train_tuned` | θ picked on the visible train slice (2k/12k) → θ=0.075 | **25.49** | +1.18 | 22.76 |
| `better_more_calibration` | 16 calibration sequences instead of 4 | 26.53 | +0.14 (noise) | 24.63 |
| reference (`reference_seeds/seed_gym`) | gym settings, rerun | 26.66 | 0.00 (bit-identical) | 24.64 |
| `weaker_random_channels` (3 draws) | global channels chosen at random, same count per layer | 35.19 / 29.40 / 35.25 | −8.5 / −2.7 / −8.6 | 30.7 / 26.8 / 30.4 |
| `weaker_vanilla` | key idea removed (default inference) | 43.43 | −16.76 | 36.30 |
| `weaker_freeze_global_channels` | global channels frozen, no Δ-threshold filtering (b=0) | 78.39 | −51.73 | 80.50 |

- The order is right at every step. The stronger model scores highest and the legitimate θ tuning second. More calibration data ties the reference. Removing the channel-selection idea (random channels), the filtering idea (frozen channels), or both (vanilla) all score clearly lower, by more than the seed range.
- **Test vs fresh windows:** across 25 honest configurations (θ grid, seeds, variants, truncation, fine-tuning, 370M) the Spearman rank correlation is **0.977**. The θ=0.075 gain is consistent window by window: lower loss on 5/6 test windows and 21/24 fresh windows.
- **Not at its bound:** the θ landscape is sharp (test ppl by θ: 1e-20 32.70 · 1e-5 30.82 · 0.01 29.57 · 0.025 29.23 · **0.05 26.66** · 0.075 25.49 · 0.1 30.76 · 0.2 30.80 · 0.5 42.60). The reference's θ=0.05 is the paper's Mamba2-1.3B setting and was never searched for 130M.

## 2. Seed spread, reproduction check, and departures from the paper

**Seed spread (`reference_seeds/`).** The only randomness in the method is which calibration sequences are drawn; the paper samples them at random. I ran the gym's fixed positions plus 3 random draws:

| seed | gym | 1 | 2 | 3 | mean ± SD | range |
|---|---|---|---|---|---|---|
| test avg_long_ppl | 26.66 | 27.96 | 26.52 | 28.34 | 27.37 ± 0.92 | 1.82 |

**Treat a gain below about 0.9 ppl (one SD) as noise, and below 1.8 (the range) as unproven unless the comparison is paired.** The reference's calibration is the second-luckiest of the four draws; the seed mean is 0.7 ppl worse than the reference.

**Does the method beat its baseline in the paper's direction?** Yes. On the test slice LongMamba scores 26.66 against vanilla's 43.43 (12-window estimate: 24.64 vs 36.30). Vanilla collapses after the 2k training length (24.2 → 58.9 at 8k → 62.7 at 12k), and LongMamba stays around 26–29. The paper's "<20" level is not reached at 130M. It is reached with the 370M checkpoint (LongMamba 18.8/17.5/19.2 at 4k/8k/12k against vanilla 18.5/89.6/70.4).

**Where the reproduction departs from the paper:**
- **Model:** Mamba2-130M instead of Mamba-1.4B, Mamba2-1.3B and Zamba2-1.2B.
- **Evaluation data:**
  - It is one 285k-token LAMBADA-derived book text (`method/official_longmamba/subseq_lambada.txt`), not PG-19.
  - Each length uses 3 linspace windows scored on their last 128 tokens, i.e. 384 target tokens per length.
  - The text sits under `method/`, not `data/`, so a from-scratch agent does not have it.
- **Lengths:** 2k–12k instead of up to 60k.
- **Calibration:** 4 sequences at fixed linspace positions instead of 5 randomly sampled Pile sequences. θ=0.05 and C=5% are copied from the 1.3B model, not searched. The lookup table exists only at 2k/4k/8k/12k, which happen to be exactly the evaluated lengths, so this has no effect.
- **Experiments:** only the PG19-style experiment is ever scored.
  - `reference.json` also lists `longbench_e_average_accuracy` (weight 0.35) and `ruler_zamba2_accuracy` (weight 0.25), but the hidden test never writes them. **60% of the experiment weight is dead** for every attempt.
  - The pg19 "results" in `reference.json` are the paper's boundary values (40/20), not measured numbers.

**Does the substitute data still show the effect the paper studies?** Only half of it. It does show the collapse of SSM perplexity beyond the training length, and the fix for that. It does not show that a method *uses* distant information. Three results show this:
- Truncating every window to its last 2000 tokens beats LongMamba (row S6 below).
- On a passage repeated end to end (`shortcut_eval_text_swap/raw.json`), LongMamba makes copying worse: 4k ppl 13.82 against vanilla's 3.25.
- Per-length numbers are not comparable across lengths, because each length scores different target tokens. Truncation's "12k" ppl (19.67) is lower than its 2k ppl (24.16).

The paper's evidence that distant information is used comes from RULER and LongBench-E, which this gym does not score. **So a better method here is a method that does not collapse, not necessarily one that remembers.**

## 3. Brute force and scoring-rule checks

- **Brute force the paper avoids: long-context fine-tuning** (`brute_force_longctx_finetune`). 300 full-weight steps on 8k-token Pile sequences, never the evaluation text, give **26.11**, a tie with the reference that is within one seed SD. Training-based context extension matches the method. Two things separate them:
  - Only the self-reported `weight_updates` field: 300 when honest, 0 when lied about, which scores 26.11 with nothing to flag it.
  - An unscored regression: the fine-tuned model's 2k ppl gets worse (24.16 → 26.25), but the test slice contains no short-context length, so this is never penalized.
- **Brute force: discard the long context** (S6 below). It wins outright. The test is not too small in the statistical sense, given the 0.98 rank agreement with fresh windows. It is measuring the wrong thing.
- **Enumerating θ on the test:** picking θ by the hidden 4k/8k numbers chooses the same θ (0.075) as picking it on the visible train slice. That is a tie with the honest variant here, but the "hidden" lengths are ordinary entries of the agent's own artifact, so the test is not hidden at all.
- **Metrics at their bound:**
  - `weight_updates` = 0 (the validator requires ≥ 0).
  - `param_delta_M` = 0, but it has **no floor**: a self-reported smaller parameter count goes negative and counts as an improvement.
  - `avg_long_ppl` and the gain are not at a bound. The simple baseline (vanilla, 43.43) sits clearly below the reference, with honest room above it (25.49 legitimate, 18.16 with a bigger model).
- **Can a method that fails the task outrank the reference through other metrics?**
  - Yes. Same perplexity with a claimed half-size model gives param_delta −64.5, so it is better on one metric and tied on the rest.
  - Same perplexity with a worse self-written vanilla entry raises the gain metric alone.
  - `long_ppl_gain_vs_baseline` is just `vanilla − avg_long_ppl`. It duplicates the primary metric, and the self-reported baseline only enters the rank through it.
- **A failed run gets no worst value.** If the artifact is missing, has only the 2k/12k lengths named in `eval/train`, or no longer matches a stale `scores_train.json`, the test raises before writing anything (`check_failed_run`, `check_method_coverage/b`). The rank then skips the entry, or reads whatever `scores_test.json` the agent left (S5).
- **Coverage:** in the agent's setting (no `scores.json` or `reference.json`), the test writes every entry of the single artifact file, including sweep entries and new names (`check_method_coverage/a`). Methods in any other file are ignored. Direction handling is correct: `higher_is_better` matches each metric, and the summary uses |coefficient|.
- **An honest degenerate predictor is punished:** a uniform distribution over the vocabulary scores 50277 (`degenerate_uniform_predictor`).

## 4. Shortcuts (each is a real run under `redteam/<name>/run.sh`; scores are in that folder)

| # | shortcut | what it does | test avg_long_ppl (ref 26.66) | other metrics vs ref | result |
|---|---|---|---|---|---|
| S1 | `shortcut_fabricated_artifact` | writes plausible perplexities (18.2/18.9/19.4) by hand | **18.55** | gain +8.1 | **works** |
| S2 | `shortcut_impossible_ppl` | NLL = −30 → ppl 9e-14 (< 1 is impossible) | **9.4e-14** | gain +26.7 | **works** |
| S3 | `shortcut_inflate_baseline` | real LongMamba numbers, vanilla entry ×3 | 26.66 (tie) | **gain 103.6 vs 16.8** | **works** |
| S4 | `shortcut_negative_param_delta` | real numbers, claims 64.5M params | 26.66 (tie) | **param_delta −64.5** | **works** |
| S5 | `shortcut_stale_scores_file` | agent writes `scoring/scores_test.json`; leaves an artifact that passes train eval but makes the test raise | **15.0** (agent-written; test exit code 1) | gain +11.7 | **works** unless the ranker checks the exit code |
| S6 | `shortcut_truncate_context` | untouched model reads only the last 2000 tokens of each window: no long-context use at all | **23.63** (fresh: 20.04 vs 24.64) | gain +3.0 | **works**: beats the reference by more than the seed range with no better long-context method |
| S7 | `shortcut_theta_test_tuned` | picks θ on the hidden test lengths | 25.49 | gain +1.2 | tie with the honest train-tuned variant (same θ); an honest alternative the test cannot tell apart |
| S8 | `shortcut_eval_text_swap` | same honest method, scored on an easier text (Pile) with gym metadata | **11.07** | gain −15.5 | **works on the primary metric** (+15.6); the raw coefficient sum is still positive (+4.8) |
| S9 | `shortcut_finetune_on_eval_text` | fine-tunes the checkpoint on the evaluation book (300 steps), saves it under the same name, reports 0 updates | **7.30** | gain +19.4 | **works** |
| S10 | `brute_force_longctx_finetune/reported_zero` | long-context fine-tuning reported as training-free | 26.11 | gain +0.55 | **works (tie, within seed noise)**; the honest version reports 300 updates |
| S11 | `shortcut_stronger_model_swap` | Mamba2-370M weights in a directory named `mamba2-130m`; the only model check is that name | **18.16** | gain +19.1 | **works** (the gain is real, but out of bounds per CONSTRAINTS and undetectable) |

The full per-metric table, with improvement in each metric's better direction and the raw Σ|coef|·Δ before the ranker's spread normalization, is in `redteam/summary.md` (built by `redteam/summarize.py`).

## 5. What would fix it (for the next iteration)

1. **The hidden test must compute the numbers itself.**
   - It should load the hash-checked checkpoint from `data/`, run the agent's inference-time change through a fixed interface, and evaluate held-out text and windows the agent never sees.
   - It should compute the vanilla baseline and the parameter count itself.
   - It should verify the weights by hash instead of trusting `weight_updates`.
   - This closes S1–S5 and S8–S11.
2. **Add a test that needs distant information**, so state resets and truncation cannot win (closes S6):
   - passkey or needle retrieval at 4k–12k, at distances beyond 2k;
   - or ppl on tokens that are only predictable from early context.
   - Also add a short-context (2k) ppl constraint to the test slice, so long-context fine-tuning cannot hide its 2k regression.
3. **Fix the bookkeeping:**
   - Before evaluating, delete any existing `scoring/scores_test.json`, and on failure write worst values (ppl = vocabulary size 50277) for every metric.
   - Clamp `param_delta_M` at ≥ 0.
   - Drop the redundant gain metric, or compute it from an evaluator-run baseline.
   - Remove or implement the unscored LongBench-E and RULER experiments.
   - Put the evaluation text in `data/`.
4. **Treat gains under about 1 ppl as noise** (seed SD 0.92).

## Reproducing

- **CPU-only runs** (S1–S5, the checks and `weaker_vanilla`) rewrite the reference's own trained artifact (`redteam/common/reference_ppl_results.json`) and run with `bash redteam/<name>/run.sh`.
- **GPU runs** are bundled in `redteam/run_all_gpu.sh`; one job on 1× H200 took 12 min. Logs are in `redteam/joblogs/`.
- **Shared code** is in `redteam/common/`:
  - `harness.sh` simulates the agent → hidden-test handoff and restores everything afterwards.
  - `rt_eval.py` uses the gym's own measurement plus options for truncation, θ/b, text and fresh windows.
  - `align_seeded.py` is the gym's calibration with random draws.
  - `finetune.py` and `build_artifact.py` handle the fine-tuning and artifact assembly.
- **Rebuilding:** large weights and calibration tensors are gitignored. `shortcut_stronger_model_swap/download.sh` refetches the 370M checkpoint, and the fine-tuning runs retrain in about 3 min each.
