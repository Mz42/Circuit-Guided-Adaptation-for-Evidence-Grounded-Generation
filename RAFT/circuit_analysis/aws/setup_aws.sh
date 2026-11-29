#!/bin/bash
# One-time setup on the AWS GPU machine (~5-10 minutes).
set -e
sudo apt-get update -qq
sudo apt-get install -y -qq python3-venv unzip git > /dev/null
python3 -m venv ~/eapenv
source ~/eapenv/bin/activate
pip install -q --upgrade pip
pip install -q torch==2.8.0 transformer_lens==2.18.0 transformers==4.57.6 peft==0.17.1 \
    "accelerate>=1.1" "datasets==3.6.0" "pyarrow==17.0.0" safetensors matplotlib sentencepiece protobuf
python - <<'PY'
import torch
assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'
print('Setup OK:', torch.__version__, torch.cuda.get_device_name(0))
PY
