# Experiment Overview

## pg19_style_long_context_ppl

Tests whether the evaluated system preserves language-modeling quality when context length is extended beyond the short-context regime. The experiment compares the same base checkpoint under the same text windows and target-token positions, so changes in perplexity reflect the long-context handling strategy rather than a different model or dataset.

The train/test slices score different context lengths from the same artifact and report average perplexity. They also compare each method to the vanilla fixed-checkpoint artifact and report parameter growth and weight updates. This combination is intended to separate long-context improvement from simply using a larger or fine-tuned model.

`reference.json` additionally includes paper-reported LongBench-E and RULER accuracy groups. Those groups are not part of the current scaled score artifact; they document paper-scale targets for future extensions.
