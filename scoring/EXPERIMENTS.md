# Experiment Overview

Both experiments read the same long inputs: PG-19 book passages at context lengths from 2k (the model's pretraining length) up to 16k tokens. Each long input carries one hidden fact far from its end and finishes with a question about it. Scoring both experiments on identical inputs means a method cannot behave one way for language modeling and another way for retrieval.

## long_range_passkey_retrieval

Establishes whether the frozen model can actually *use* information from far back in its context.

- **What is asked:** a random number is stated once, 2.5k–16k tokens before the question. The model must reproduce it when asked.
- **How it is scored:** accuracy is exact match of the whole number. The answer log-likelihood gives a finer-grained signal.
- **Minimum bar:** a method must not be worse at this than the unmodified model, or the run is treated as failed. This is the task the paper's long-context retrieval results (RULER passkey-in-essays) are about.

## pg19_long_context_ppl

Establishes whether ordinary next-token prediction on long book text stays good when the model reads long contexts.

- **Long-context score:** the same 128 book tokens are scored at every context length; the long-context score averages 4k–16k.
- **Short-context score:** the 2k score checks that behaviour at normal lengths is preserved.

This is the cost side of the comparison. At this model size, extending memory tends to cost a little perplexity. A good method keeps that cost small or removes it while improving retrieval.
