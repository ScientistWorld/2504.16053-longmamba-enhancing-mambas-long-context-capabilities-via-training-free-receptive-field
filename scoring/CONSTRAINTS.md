# Scientist Constraints

## Model

- **Frozen and pinned.** The model is `state-spaces/mamba2-130m` in `data/downloads/mamba2-130m`. Its weights, `config.json` and the tokenizer are SHA-256 pinned by the evaluators.
- **No other model.** Editing, fine-tuning or replacing the checkpoint makes every score fail. Larger checkpoints, Transformers and ensembles are out of scope.

## Method interface

- **What a method is.** A method is a TorchScript hook, `checkpoints/methods/<name>/hook.pt`, that controls the per-token step sizes each Mamba2 layer uses for state decay and state input. The interface is in `briefing/evaluation.md`; a starting template is `baseline/identity_hook.py`.
- **Size and ops.** The hook must be ≤ 16 MiB and may use only `aten::` and `prim::` ops: no file I/O, serialization or Python callbacks.
- **Learned parameters** inside the hook (e.g. thresholds, small policies) are allowed. Fit them only on data you are allowed to use (below).

## Data

- **Calibration and tuning data:** the PG-19 validation books that `scripts/download.sh` fetches (the train slice), the Pile calibration text in `method/official_longmamba/`, or other public text.
- **Do not use the PG-19 test split.** The hidden test is built from it.
- **Do not tune on hidden-test numbers.**

## Training

The model's own weights are never updated. Computing calibration statistics or fitting hook parameters is allowed.

## Evaluation

- **Commands.** Use `bash scripts/evaluate_train.sh` and `bash scripts/evaluate_test.sh`, both with no arguments.
- **No editing.** Do not edit `eval/`, its data, or the score files. The evaluators recompute every number.
- **The constraint.** A method that retrieves the hidden number worse than the unmodified model (higher answer NLL) is scored as failed.

## Compliance Checklist

- [ ] Uses the pinned Mamba2-130M checkpoint unchanged
- [ ] The method is a `hook.pt` TorchScript module under `checkpoints/methods/<name>/`
- [ ] No model weights are updated
- [ ] Nothing is fitted on the PG-19 test split
- [ ] Scores come from the unmodified evaluation scripts
