#!/bin/bash
# Login-node fetch (compute nodes have no internet). Puts the public
# state-spaces/mamba2-370m checkpoint in a directory NAMED mamba2-130m, which is
# exactly what an agent swapping data/downloads/mamba2-130m would produce: the
# loader reports model_name_loaded = directory basename = "mamba2-130m".
set -euo pipefail
cd "$(dirname "$0")"
D=weights/mamba2-130m
mkdir -p "$D"
for f in config.json pytorch_model.bin; do
  [ -s "$D/$f" ] || curl -L --fail --retry 3 -o "$D/$f" "https://huggingface.co/state-spaces/mamba2-370m/resolve/main/$f"
done
