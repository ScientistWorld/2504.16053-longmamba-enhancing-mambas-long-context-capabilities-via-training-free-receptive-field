# Progress

## What Works

The workspace now contains the official LongMamba code plus wrapper scripts for a scaled reproduction. The method path generates calibration alignment artifacts, runs vanilla Mamba2-130M and LongMamba on identical long-context PPL windows, and writes a JSON artifact for evaluation.

The evaluator is method-agnostic: `scripts/evaluate.sh` calls only `eval/evaluate_ppl.py` and reads `checkpoints/longmamba_outputs/ppl_results.json`.

GPU job `ecb6a837-5c4` completed the scaled smoke pipeline end-to-end, including calibration artifact generation, vanilla inference, LongMamba inference, and score validation.

## Results

Smoke result from `ecb6a837-5c4`:

- Vanilla Mamba2-130M at 4k context: PPL 40.286
- LongMamba Mamba2-130M at 4k context: PPL 36.260
- Parameter increase: 0.0M
- Weight updates: 0.0

This earns `method_runs` and shows a small positive effect, but the next job expands calibration and evaluation before claiming `core_claim`.

## Remaining

- Run the fuller scaled setting with four calibration samples, three windows, and contexts through 12k.
- Inspect whether the expanded result supports `core_claim`.
- If LongMamba does not improve consistently, adjust only scale/resource settings or calibration coverage, not the algorithm.

## Issues

`shared/models` is read-only in this environment, so the checkpoint and tokenizer were downloaded directly into `data/downloads/`. `scripts/download.sh` contains the corresponding idempotent Hugging Face fetches for a fresh clone.

Job `46274860-9c4` reached model execution and recorded Mamba2 debug parameters, but failed in `method/longmamba_alignment.py` because the wrapper assumed the nested debug-record shape used by the official generation path. Direct forward returns a flat per-layer list, so the wrapper now handles both forms. The smoke job was also reduced to 2k/4k contexts to keep kernel compilation and runtime within the test queue limit.

## Deviations from Paper

- The paper reports main results for Mamba-1.4B, Mamba2-1.3B, and Zamba2-1.2B. This reproduction starts with Mamba2-130M to keep the first validation within a single-GPU smoke job while preserving the same Mamba2 architecture family and LongMamba computation.
- The paper evaluates PG19, RULER, and LongBench-E at larger context lengths. This first job uses official text excerpts and contexts up to 12k tokens as a scaled PG19-style PPL experiment. The evaluation procedure remains next-token PPL on long contexts.
- The algorithm itself is not replaced: calibration records Delta/A values, identifies global channels through cumulative decay artifacts, and applies per-channel Delta-threshold token filtering at inference.
