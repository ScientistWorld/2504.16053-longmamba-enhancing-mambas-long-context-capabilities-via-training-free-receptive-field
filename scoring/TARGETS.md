# Evaluation Targets

## Primary: pg19_style_long_context_ppl

Tests whether a Mamba-family language model maintains usable next-token prediction quality when evaluated on contexts beyond the short training-length regime.

- **Metric:** `avg_long_ppl` (lower is better)
- **How to run:** `bash scripts/method.sh`, or evaluate an existing artifact with `bash scripts/evaluate.sh`

## Constraint: no_parameter_growth

Checks that the result does not come from increasing model capacity.

- **Metric:** `param_delta_M` (lower is better)
- **How to run:** included in `bash scripts/evaluate.sh`

## Constraint: no_weight_updates

Checks that the result is achieved without fine-tuning or otherwise updating pretrained model weights.

- **Metric:** `weight_updates` (lower is better)
- **How to run:** included in `bash scripts/evaluate.sh`

## Secondary: threshold_robustness

Tests whether LongMamba remains stable across nearby channel-selection thresholds, matching the paper's threshold-ablation claim.

- **Metric:** `relative_metric_spread_pct` (lower is better)
- **How to run:** set `LONGMAMBA_THETA_VALUES`, then run `bash scripts/method.sh`
