#!/usr/bin/env bash
# One-time environment for the DGX (DGX Spark = GB10, aarch64, CUDA 13; also works on x86 DGX / any >= 80 GB bf16 GPU).
# Option A (recommended): NVIDIA's vLLM container, which ships torch + vLLM built for the GPU:
#   docker run --gpus all -it --rm --ipc=host -v $HOME/k12:/work -w /work -v $HOME/.cache/huggingface:/root/.cache/huggingface \
#       nvcr.io/nvidia/vllm:<latest tag from ngc.nvidia.com> bash
#   then inside:  bash dgx/setup.sh
# Option B: a venv on the host with torch cu130 wheels (vLLM optional; without it the reader uses HF generate).
set -euo pipefail
python -m pip install -U "transformers>=5.5" peft accelerate pandas scikit-learn scipy pillow huggingface_hub kaggle anthropic nbformat
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA device visible'; print(torch.cuda.get_device_name(0))"
# Triton on sm_121 (GB10) needs the CUDA toolkit's ptxas
if [ -x /usr/local/cuda/bin/ptxas ]; then echo 'export TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas' >> ~/.bashrc; fi
python dgx/env_check.py
echo "Credentials (never commit them): export KAGGLE_API_TOKEN=...  export ANTHROPIC_API_KEY=... (teacher stage only)  hf auth login (HF mirror)"
