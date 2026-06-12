# Progress

## What Works

The workspace now contains the official LongMamba code plus wrapper scripts for a scaled reproduction. The method path generates calibration alignment artifacts, runs vanilla Mamba2-130M and LongMamba on identical long-context PPL windows, and writes a JSON artifact for evaluation.

The evaluator is method-agnostic: `scripts/evaluate.sh` calls only `eval/evaluate_ppl.py` and reads `checkpoints/longmamba_outputs/ppl_results.json`.

## Results

No reproduced scores are available yet. The first GPU job will validate the container, build the CUDA extensions, generate alignment artifacts, run the scaled PPL experiment, and write `scoring/scores.json`.

## Remaining

- Run the first GPU smoke job.
- Inspect `scoring/scores.json` and job logs after completion.
- If the method runs but LongMamba does not improve over vanilla, adjust only scale/resource settings or calibration coverage, not the algorithm.
- After a successful result, update milestone to `method_runs` or `core_claim` as justified.

## Issues

`shared/models` is read-only in this environment, so the checkpoint and tokenizer were downloaded directly into `data/downloads/`. `scripts/download.sh` contains the corresponding idempotent Hugging Face fetches for a fresh clone.

Job `46274860-9c4` reached model execution and recorded Mamba2 debug parameters, but failed in `method/longmamba_alignment.py` because the wrapper assumed the nested debug-record shape used by the official generation path. Direct forward returns a flat per-layer list, so the wrapper now handles both forms. The smoke job was also reduced to 2k/4k contexts to keep kernel compilation and runtime within the test queue limit.

## Deviations from Paper

- The paper reports main results for Mamba-1.4B, Mamba2-1.3B, and Zamba2-1.2B. This reproduction starts with Mamba2-130M to keep the first validation within a single-GPU smoke job while preserving the same Mamba2 architecture family and LongMamba computation.
- The paper evaluates PG19, RULER, and LongBench-E at larger context lengths. This first job uses official text excerpts and contexts up to 12k tokens as a scaled PG19-style PPL experiment. The evaluation procedure remains next-token PPL on long contexts.
- The algorithm itself is not replaced: calibration records Delta/A values, identifies global channels through cumulative decay artifacts, and applies per-channel Delta-threshold token filtering at inference.
