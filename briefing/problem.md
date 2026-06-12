# Problem Definition

## Research Question

State-space language models can process long sequences efficiently, but their quality often collapses when evaluated on contexts much longer than those used during training. The problem is to preserve useful information from very early tokens while evaluating long-context language modeling and retrieval-style tasks.

## Why It Matters

Long-context models are useful only if they can use distant evidence, not merely accept long inputs. A successful solution should extend usable context length without retraining a new large model from scratch.

## Success Criteria

A good solution lowers long-context language-modeling perplexity or improves long-context task accuracy compared with the same pretrained model in its default inference mode. It should keep the model weights fixed and avoid adding a large number of new parameters.
