# Progress

## What Works

The workspace now contains the official LongMamba code plus wrapper scripts for a scaled reproduction. The method path generates calibration alignment artifacts, runs vanilla Mamba2-130M and LongMamba on identical long-context PPL windows, and writes a JSON artifact for evaluation.

The evaluator is method-agnostic: `scripts/evaluate.sh` calls only `eval/evaluate_ppl.py` and reads `checkpoints/ppl_outputs/ppl_results.json`. The continuation audit tightened this evaluator so it validates the expected model, context lengths, target-token count, window count, theta, per-context NLL/PPL consistency, parameter counts, and weight-update flag before writing `scoring/scores.json`.

GPU job `ecb6a837-5c4` completed the scaled smoke pipeline end-to-end, including calibration artifact generation, vanilla inference, LongMamba inference, and score validation.

GPU job `4c81060f-bb5` completed the expanded scaled experiment across 2k, 4k, 8k, and 12k contexts. This is the packaged reproduction result.

GPU job `9b0a1b96-449` completed a threshold robustness sweep across `0.075`, `0.05`, and `0.025`, using the same calibration, model, context lengths, windows, and target-token count as the core experiment.

## Results

Final scaled result from `4c81060f-bb5`:

- Vanilla Mamba2-130M at 4k/8k/12k context: PPL 27.966 / 58.885 / 62.687
- LongMamba Mamba2-130M at 4k/8k/12k context: PPL 25.868 / 27.460 / 28.677
- Average long-context PPL: 49.846 vanilla vs. 27.335 LongMamba
- Worst long-context PPL: 62.687 vanilla vs. 28.677 LongMamba
- Long-context PPL gain over baseline: 22.511 for LongMamba
- Long-context degradation ratio: 2.242 vanilla vs. 1.109 LongMamba
- Parameter increase: 0.0M
- Weight updates: 0.0

This supports the paper's core claim in a scaled setting: LongMamba extends usable context length through calibration-time channel selection and inference-time Delta-threshold filtering, without adding parameters or updating weights. Because the result holds beyond the minimum context setting, the current milestone is `core_claim_plus`.

Threshold sweep result from `9b0a1b96-449`:

- Theta 0.075 average long-context PPL: 26.188
- Theta 0.050 average long-context PPL: 27.335
- Theta 0.025 average long-context PPL: 30.817
- Relative spread across the sweep: 17.673%

All three threshold settings remain better than the vanilla average long-context PPL of 49.846 with no parameter increase and no weight updates. The spread is larger than the paper's LongBench-E threshold-ablation spread, so this is useful partial secondary evidence but not enough to claim `secondary_claims`.

## Remaining

- Reproducing higher milestones would require adding paper benchmark families beyond this packaged core gym, especially LongBench-E, RULER, or a larger PG19 run with the paper-scale checkpoints.
- The existing environment is ready for future scientist agents to optimize the same fixed scaled benchmark.

## Issues

`shared/models` is read-only in this environment, so the checkpoint and tokenizer were downloaded directly into `data/downloads/`. `scripts/download.sh` contains the corresponding idempotent Hugging Face fetches for a fresh clone.

Continuation audit fix: `scripts/download.sh` previously required an `hf` CLI that is not available in the current environment. It now uses the Hugging Face Python API installed by `environment/setup.sh` and passes the existing-assets idempotency path.

Job `46274860-9c4` reached model execution and recorded Mamba2 debug parameters, but failed in `method/longmamba_alignment.py` because the wrapper assumed the nested debug-record shape used by the official generation path. Direct forward returns a flat per-layer list, so the wrapper now handles both forms. The smoke job was also reduced to 2k/4k contexts to keep kernel compilation and runtime within the test queue limit.

Final audit fix: `eval/evaluate_ppl.py` now writes every metric declared in the scaled PG19-style target, including gain over the vanilla artifact and the parameter/weight-update constraints. `python validate.py --compare` passes after regenerating `scoring/scores.json`, `scores_train.json`, and `scores_test.json`.

Final packaging audit fix: `scoring/reference.json` separates exact paper-reported LongBench-E/RULER numbers from the scaled PG19-style replacement experiment and no longer uses invented worst-PPL or degradation-ratio proxy targets. The evaluator still scores the same saved method artifact, but only against metrics declared for the scaled PG19-style target.

## Deviations from Paper

- The paper reports main results for Mamba-1.4B, Mamba2-1.3B, and Zamba2-1.2B. This reproduction starts with Mamba2-130M to keep the first validation within a single-GPU smoke job while preserving the same Mamba2 architecture family and LongMamba computation.
- The paper evaluates PG19, RULER, and LongBench-E at larger context lengths. This reproduction uses official text excerpts and contexts up to 12k tokens as a scaled PG19-style PPL experiment. The evaluation procedure remains next-token PPL on long contexts.
- The algorithm itself is not replaced: calibration records Delta/A values, identifies global channels through cumulative decay artifacts, and applies per-channel Delta-threshold token filtering at inference.
