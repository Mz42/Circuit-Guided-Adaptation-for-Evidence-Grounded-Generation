#!/bin/bash
# One-time setup on a non-Colab GPU machine (RunPod, Vast, Lambda, ...). Run ON THE MACHINE, after
# `./sync.sh push-remote` from the Mac copied the code there:
#     bash <ROOT>/code/remote_setup.sh <ROOT> ['<stop command>']
#   <ROOT>          persistent folder for code/ and outputs/ (RunPod: /workspace/ContrastLoRA, the network volume)
#   <stop command>  optional; run by each notebook's last cell to stop billing, e.g. 'runpodctl stop pod $RUNPOD_POD_ID'
# Creates a Python 3.13 venv with the pinned requirements and a Jupyter kernel "contrastlora" that sets
# CONTRASTLORA_ROOT (= full runs). API keys are NOT written anywhere: set HF_TOKEN / WANDB_API_KEY as the
# host's environment variables (or the notebook asks for them once per kernel start).
set -e
ROOT="${1:?usage: bash remote_setup.sh <ROOT> ['<stop command>']}"
STOP_CMD="$2"
VENV="$HOME/contrastlora-venv"                      # machine-local disk: fast; rebuilt on a new machine (~3-5 min)
nvidia-smi --query-gpu=name,memory.total --format=csv || echo "WARNING: nvidia-smi failed (no GPU?)"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.13 "$VENV"
uv pip install --python "$VENV/bin/python" pip ipykernel torch -r "$ROOT/code/lib/requirements.txt"
ENVS=(--env CONTRASTLORA_ROOT "$ROOT" --env HF_HOME "$HOME/hf_cache")
[ -n "$STOP_CMD" ] && ENVS+=(--env CONTRASTLORA_STOP_CMD "$STOP_CMD")
"$VENV/bin/python" -m ipykernel install --user --name contrastlora --display-name "contrastlora (py3.13)" "${ENVS[@]}"
mkdir -p "$ROOT/outputs"
if ! command -v jupyter >/dev/null; then
  uv pip install --python "$VENV/bin/python" jupyterlab
  echo "No Jupyter on this machine. Start one with:  $VENV/bin/jupyter lab --ip 0.0.0.0 --no-browser"
  echo "and reach it through an SSH tunnel:  ssh -L 8888:localhost:8888 <user@host> [-p <port>]"
fi
"$VENV/bin/python" -c "import torch, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'numpy', numpy.__version__)"
echo "Done. Open $ROOT/code/notebooks/NB1_screen.ipynb in Jupyter and pick the kernel 'contrastlora (py3.13)'."
