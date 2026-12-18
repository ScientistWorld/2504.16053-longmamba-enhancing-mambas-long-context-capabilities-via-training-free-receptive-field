# Design Notes

> **Superseded (2026-12-18 hardening).** This records an earlier iteration whose evaluators read a method-written `checkpoints/ppl_outputs/ppl_results.json`. That interface is retired; the current evaluators, experiments and checks are described in `briefing/evaluation.md` and `HARDENING.md`.

## What I Checked

- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`; both invoke their own slice directories and write `scores_train.json` / `scores_test.json`.
- Checked for hardcoded method defaults; neither script uses a fixed `METHOD_NAME`.
- Checked train/test leakage by grep; neither evaluator imports the other slice or imports `method/`.
- Confirmed the evaluators read the method artifact at `checkpoints/ppl_outputs/ppl_results.json` rather than regenerating the method inline.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs exist.
- Ran `bash -n` on both train/test shell scripts.

## What I Changed

- Added metric triangulation to both `eval/train/evaluate.py` and `eval/test/evaluate.py`:
  - `worst_long_ppl` catches methods that only improve one context length.
  - `long_ppl_gain_vs_baseline` measures slice-local improvement over the vanilla Mamba artifact.
  - `ppl_degradation_ratio` measures stability across context lengths in the slice.
- Added `_slice: train` and `_slice: test` markers in the score payloads so train and test outputs are not byte-identical in structure.
- Changed `weight_updates` validation from a hard failure on nonzero updates to a finite nonnegative check, so the constraint metric can penalize violations instead of hiding them behind evaluator failure.
- Added positive/finite perplexity checks to prevent degenerate zero, negative, NaN, or infinite PPL artifacts from scoring.
- Updated `scoring/reference.json` so every emitted metric is declared and has `higher_is_better`, `coefficient`, and `description`.
- Updated `scoring/EXPERIMENTS.md` to summarize the added train/test scoring angles at a high level.

## Runtime Concerns For Next Iteration

- The hidden test slice is necessarily limited to context lengths already present in the method artifact. The current artifact has 2k, 4k, 8k, and 12k contexts; train scores 2k/12k and test scores 4k/8k. This is lightweight, but future method runners must keep writing all required context lengths or test evaluation will fail.
- The visible artifact includes all four context lengths, so a future agent with access to produced artifacts may infer that additional lengths exist even if it cannot see `eval/test/`. The added worst-case, baseline-gain, and degradation metrics reduce single-length gaming, but they do not fully eliminate context-enumeration pressure.
- The current evaluator accepts any method entry in the artifact. If the central validator is later run against train/test score files with strict reference method names, extra future variants may need benchmark-side handling rather than method-side filtering.
- I did not run the evaluators or produce numbers, per this iteration's instructions.
