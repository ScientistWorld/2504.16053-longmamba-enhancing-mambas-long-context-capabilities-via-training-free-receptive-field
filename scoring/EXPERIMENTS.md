# Experiment Overview

## pg19_style_long_context_ppl

Tests whether the evaluated system preserves language-modeling quality when context length is extended beyond the short-context regime. The experiment compares the same base checkpoint under the same text windows and target-token positions, so changes in perplexity reflect the long-context handling strategy rather than a different model or dataset.

## threshold_robustness

Tests whether performance is stable when the long-context control threshold is varied over nearby values. A useful method should not depend on a single brittle threshold choice; the scored value is the relative spread between the best and worst long-context result in the sweep.
