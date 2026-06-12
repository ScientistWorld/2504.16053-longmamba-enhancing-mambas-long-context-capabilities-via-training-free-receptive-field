# Experiment Overview

## pg19_style_long_context_ppl

Tests whether the evaluated system preserves language-modeling quality when context length is extended beyond the short-context regime. The experiment compares the same base checkpoint under the same text windows and target-token positions, so changes in perplexity reflect the long-context handling strategy rather than a different model or dataset.

The train/test slices score different context lengths from the same artifact and report both average and worst-case perplexity. They also compare each method to the vanilla fixed-checkpoint artifact and penalize unstable behavior across lengths, parameter growth, and reported weight updates. This combination is intended to separate broad long-context improvement from tuning to one visible context length.
