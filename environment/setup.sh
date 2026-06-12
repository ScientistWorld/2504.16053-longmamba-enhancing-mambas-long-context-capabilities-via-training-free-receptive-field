#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# The overlay may be recreated on container rebuilds — a venv inside
# it will be lost and all subsequent jobs will fail.
# Use: uv pip install --system <packages>
# Do NOT create a venv (python -m venv, virtualenv, etc.).

set -e

if ! command -v uv >/dev/null 2>&1; then
  python -m pip install --break-system-packages uv
fi

export CUDA_HOME=/usr/local/cuda
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-7.0;7.5;8.0;8.6;8.9;9.0}"

uv pip install --system \
  torch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 \
  --index-url https://download.pytorch.org/whl/cu124

uv pip install --system \
  setuptools wheel packaging ninja \
  transformers huggingface_hub tokenizers safetensors \
  einops tqdm numpy scipy pandas \
  nltk tiktoken sentencepiece protobuf tabulate jieba fuzzywuzzy rouge triton

uv pip install --system causal-conv1d==1.5.0.post8 --no-build-isolation
uv pip install --system -e /home/user/method/official_longmamba --no-build-isolation
